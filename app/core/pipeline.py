"""End-to-end complaint understanding pipeline.

    text ─► language ID ─► normalise (typos, slang, romanized gloss)
         ─► multilingual embedding (clean ⊕ gloss views)
         ─► ensemble  = w1·LogReg + w2·kNN-prototypes + w3·lexical
         ─► clause segmentation  ─► multi-label detection
         ─► confidence gate ─► [LLM escalation] ─► manual review queue
         ─► sentiment · sub-issue · entities · summary · priority · routing
"""
from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .categories import Category, CategoryRegistry
from .classifiers.embedding import EmbeddingClassifier
from .classifiers.lexical import KeywordClassifier
from .config import Settings
from .encoder import Encoder
from .insights import assess_priority, build_summary, extract_entities
from .language import detect_language
from .normalizer import normalize
from .sentiment import SentimentAnalyzer

log = logging.getLogger(__name__)

MANUAL_REVIEW = "Manual Review"

_SEGMENT_SPLIT = re.compile(
    r"[.!?।॥;\n]+|,\s+(?=\w{3,})"
    r"|\s+(?:but|however|and also|as well as|and then|and now|and|aur|lekin|magar|pan|ani|aani|tasech)\s+"
    r"|\s+(?:और|लेकिन|मगर|पर|तथा|साथ ही|आणि|पण|तसेच|शिवाय)\s+",
    re.IGNORECASE,
)


@dataclass
class _Models:
    embedding: EmbeddingClassifier
    lexical: KeywordClassifier
    sentiment: SentimentAnalyzer
    categories: list[Category]
    version: int


class ComplaintClassifier:
    def __init__(
        self,
        settings: Settings,
        registry: CategoryRegistry,
        feedback_provider: Callable[[], list[tuple[str, str]]] | None = None,
    ):
        self.settings = settings
        self.registry = registry
        self.feedback_provider = feedback_provider or (lambda: [])
        self.encoder = Encoder(settings.embedding_model, settings.cache_dir)
        self._models: _Models | None = None
        self._train_lock = threading.Lock()
        self._llm = None
        self.last_trained_at: float | None = None
        self.last_training_size = 0

    # ---------------------------------------------------------------- train
    def train(self) -> dict:
        """(Re)build all heads from the current category config + feedback.
        New models are swapped in atomically, so serving never blocks."""
        with self._train_lock:
            t0 = time.perf_counter()
            cats = self.registry.all()
            feedback = self.feedback_provider()
            emb = EmbeddingClassifier(self.encoder)
            emb.fit(cats, extra=feedback)
            lex = KeywordClassifier(cats)
            sent = self._models.sentiment if self._models else SentimentAnalyzer(self.encoder, self.settings.sentiment_file)
            self._models = _Models(emb, lex, sent, cats, self.registry.version)
            self.last_trained_at = time.time()
            self.last_training_size = len(emb.texts)
            took = time.perf_counter() - t0
            log.info("Model trained in %.2fs", took)
            return {"categories": len(cats), "training_examples": len(emb.texts), "feedback_examples": len(feedback), "seconds": round(took, 2)}

    @property
    def models(self) -> _Models:
        if self._models is None or self._models.version != self.registry.version:
            self.train()
        assert self._models is not None
        return self._models

    @property
    def llm(self):
        if self._llm is None and self.settings.llm_available and self.settings.classifier_mode in ("hybrid", "llm"):
            try:
                from .classifiers.llm import LLMClassifier

                self._llm = LLMClassifier(self.settings.llm_model)
            except Exception as exc:  # pragma: no cover - optional dependency
                log.warning("LLM tier unavailable: %s", exc)
                self._llm = False
        return self._llm or None

    # ------------------------------------------------------------- helpers
    def _embed(self, clean: str, gloss: str) -> np.ndarray:
        if self.settings.use_gloss and gloss and gloss != clean.lower():
            v = self.encoder.encode([clean, gloss]).mean(axis=0)
        else:
            v = self.encoder.encode([clean])[0]
        return v / np.linalg.norm(v)

    def _ensemble(self, m: _Models, vec: np.ndarray, lex_text: str) -> tuple[dict[str, float], dict]:
        s = self.settings
        p_lr, p_knn, neighbors, max_sim = m.embedding.predict(vec)
        p_lex, kw_hits = m.lexical.score(lex_text)
        w_lex = s.w_lexical if kw_hits else 0.0  # no keyword evidence -> no vote
        total_w = s.w_logreg + s.w_knn + w_lex
        probs = {
            cid: (s.w_logreg * p_lr.get(cid, 0) + s.w_knn * p_knn.get(cid, 0) + w_lex * p_lex.get(cid, 0)) / total_w
            for cid in m.embedding.ids
        }
        detail = {"p_lr": p_lr, "p_knn": p_knn, "p_lex": p_lex, "kw_hits": kw_hits, "neighbors": neighbors, "max_sim": max_sim}
        return probs, detail

    @staticmethod
    def _segments(text: str) -> list[str]:
        parts = [p.strip(" ,-") for p in _SEGMENT_SPLIT.split(text) if p and p.strip(" ,-")]
        return [p for p in parts if len(p.split()) >= 2 and len(p) >= 8]

    @staticmethod
    def _level(conf: float) -> str:
        return "High" if conf >= 0.75 else "Medium" if conf >= 0.5 else "Low"

    # ------------------------------------------------------------- predict
    def classify(self, text: str, use_llm: bool | None = None) -> dict:
        t0 = time.perf_counter()
        m = self.models
        s = self.settings
        cat_by_id = {c.id: c for c in m.categories}

        lang = detect_language(text)
        norm = normalize(text)
        vec = self._embed(norm.clean, norm.gloss)
        lex_text = f"{norm.clean} {norm.gloss}"
        probs, detail = self._ensemble(m, vec, lex_text)

        # --- out-of-distribution dampening: nothing in the training data looks like this
        ood = detail["max_sim"] < s.ood_similarity
        if ood:
            factor = max(0.0, 1 - (s.ood_similarity - detail["max_sim"]) * 4)
            probs = {k: v * factor for k, v in probs.items()}

        ranked = sorted(probs.items(), key=lambda kv: -kv[1])
        top_id, top_p = ranked[0]
        second_id, second_p = ranked[1] if len(ranked) > 1 else (None, 0.0)

        # --- clause-level analysis for multi-label complaints
        segments_out = []
        seg_votes: dict[str, float] = {}
        seg_vecs: dict[str, np.ndarray] = {}
        segments = self._segments(norm.clean)
        if len(segments) > 1:
            for seg in segments[:6]:
                seg_norm = normalize(seg)
                seg_vec = self._embed(seg_norm.clean, seg_norm.gloss)
                seg_probs, _ = self._ensemble(m, seg_vec, f"{seg_norm.clean} {seg_norm.gloss}")
                sid, sp = max(seg_probs.items(), key=lambda kv: kv[1])
                segments_out.append({"text": seg, "category": cat_by_id[sid].name, "confidence": round(sp, 3)})
                if sp >= 0.6:
                    if sp > seg_votes.get(sid, 0.0):
                        seg_vecs[sid] = seg_vec  # best clause for this category -> used for its sub-issue
                    seg_votes[sid] = max(seg_votes.get(sid, 0.0), sp)

        secondary: dict[str, float] = {}
        for cid, p in ranked[1:]:
            if cid == "other":
                continue
            # either the whole text is genuinely split between two categories, or one
            # clause on its own is clearly about this category
            if p >= s.secondary_threshold or (cid in seg_votes and p >= 0.05):
                secondary[cid] = max(p, seg_votes.get(cid, 0.0) * 0.8)

        # --- near-tie: prefer the category that a clause clearly supports as primary
        if seg_votes and top_id not in seg_votes:
            cand = max(seg_votes, key=lambda c: probs[c])
            if probs[cand] >= top_p - s.min_margin:
                old_id = top_id
                top_id, top_p = cand, probs[cand]
                secondary.pop(cand, None)
                if probs[old_id] >= s.secondary_threshold:
                    secondary[old_id] = probs[old_id]
                second_id, second_p = next((c, p) for c, p in ranked if c != top_id)

        # --- confidence gate
        # for a multi-issue complaint the relevant confidence is that of the whole label set
        effective = top_p + sum(probs[c] for c in secondary)
        reasons = []
        if top_p < s.confidence_threshold and effective < s.confidence_threshold + 0.1:
            reasons.append(f"confidence {top_p:.2f} below threshold {s.confidence_threshold:.2f}")
        if (top_p - second_p) < s.min_margin and second_id not in secondary:
            reasons.append(f"ambiguous between {cat_by_id[top_id].name} and {cat_by_id[second_id].name} (margin {top_p - second_p:.2f})")
        lr_top = max(detail["p_lr"], key=detail["p_lr"].get)
        knn_top = max(detail["p_knn"], key=detail["p_knn"].get)
        label_set = {top_id, *secondary}
        if lr_top != knn_top and not {lr_top, knn_top} <= label_set and top_p < 0.65:
            # the two semantic heads see different classes -> genuine uncertainty
            reasons.append(f"model components disagree ({cat_by_id[lr_top].name} vs {cat_by_id[knn_top].name})")
        if ood and top_p < 0.7:
            reasons.append("complaint is unlike anything in the training data")
        needs_review = bool(reasons)
        decided_by = "embedding-ensemble"
        llm_note = None

        # --- LLM escalation (hybrid) or LLM-first (llm mode)
        want_llm = use_llm if use_llm is not None else (s.classifier_mode == "llm" or (s.classifier_mode == "hybrid" and needs_review))
        if want_llm and self.llm:
            j = self.llm.classify(text, m.categories)
            if j is not None:
                llm_note = {"category": cat_by_id[j.primary_category_id].name, "confidence": j.confidence, "summary": j.issue_summary}
                if j.confidence >= s.confidence_threshold:
                    top_id, top_p = j.primary_category_id, j.confidence
                    secondary = {cid: probs.get(cid, 0.5) for cid in j.secondary_category_ids}
                    needs_review, reasons, decided_by = False, [], "llm"

        primary = cat_by_id[top_id]
        sentiment = m.sentiment.analyze(vec, norm.clean)
        entities = extract_entities(text)
        # in a multi-issue complaint, describe the primary issue from the clause that is about it
        sub_issue, _ = m.embedding.sub_issue(top_id, seg_vecs.get(top_id, vec))
        secondary_names = [cat_by_id[c].name for c in secondary]
        summary = (
            llm_note["summary"] if decided_by == "llm" and llm_note
            else build_summary(primary.name, sub_issue, entities, secondary_names)
        )
        priority = assess_priority(text, sentiment, entities, primary.sla_hours)

        ordered = [(top_id, probs.get(top_id, top_p))] + [(c, p) for c, p in ranked if c != top_id]
        suggestions = [{"id": cid, "name": cat_by_id[cid].name, "score": round(p, 3)} for cid, p in ordered[:3]]

        result = {
            "original_text": text,
            "detected_language": lang.as_dict(),
            "predicted_category": MANUAL_REVIEW if needs_review else primary.name,
            "category_id": None if needs_review else primary.id,
            "secondary_categories": [] if needs_review else [
                {"id": cid, "name": cat_by_id[cid].name, "confidence": round(p, 3)} for cid, p in secondary.items()
            ],
            "issue_summary": ("Needs manual review - most likely: " + summary) if needs_review else summary,
            "sub_issue": None if needs_review else sub_issue,
            "confidence": round(float(top_p), 3),
            "confidence_level": self._level(top_p),
            "sentiment": sentiment,
            "status": "needs_review" if needs_review else "auto_classified",
            "review_reasons": reasons,
            "suggested_categories": suggestions,
            "priority": priority,
            "routing": None if needs_review else {"team": primary.team, "sla_hours": primary.sla_hours},
            "entities": entities,
            "decided_by": decided_by,
            "explanation": {
                "normalized_text": norm.clean,
                "romanized_gloss": norm.gloss if norm.gloss != norm.clean.lower() else None,
                "corrections": norm.corrections,
                "keyword_hits": detail["kw_hits"],
                "component_scores": {
                    "semantic_logreg": round(detail["p_lr"].get(top_id, 0), 3),
                    "semantic_knn": round(detail["p_knn"].get(top_id, 0), 3),
                    "lexical": round(detail["p_lex"].get(top_id, 0), 3) if detail["kw_hits"] else None,
                },
                "nearest_examples": [
                    {"text": n.text, "category": cat_by_id[n.category_id].name, "similarity": round(n.similarity, 3)}
                    for n in detail["neighbors"][:3]
                ],
                "max_similarity": round(detail["max_sim"], 3),
                "segments": segments_out,
                "llm": llm_note,
            },
            "processing_ms": round((time.perf_counter() - t0) * 1000, 1),
        }
        return result

    def classify_many(self, texts: list[str], use_llm: bool | None = None) -> list[dict]:
        # warm the embedding cache with one batched forward pass
        views = []
        for t in texts:
            n = normalize(t)
            views.append(n.clean)
            if n.gloss != n.clean.lower():
                views.append(n.gloss)
        if views:
            self.encoder.encode(views)
        return [self.classify(t, use_llm=use_llm) for t in texts]
