"""Semantic few-shot classifier on top of multilingual sentence embeddings.

Two complementary heads share the same embedding space:

* **Logistic-regression head** - a discriminative, calibrated linear model
  trained on the category exemplars (+ human-reviewed feedback). Learns which
  directions in embedding space separate e.g. *Product* from *Device*.
* **k-NN prototype head** - cosine similarity to the closest exemplars of each
  category. Robust when a category has very few examples (e.g. just created
  via the API) and gives human-readable evidence ("closest training example").

Because the encoder is cross-lingual, an exemplar written in English also
pulls Hindi / Marathi complaints with the same meaning towards its class -
that is what makes the system language-agnostic rather than keyword-based.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..categories import Category
from ..encoder import Encoder

log = logging.getLogger(__name__)


@dataclass
class Neighbor:
    text: str
    category_id: str
    similarity: float


class EmbeddingClassifier:
    def __init__(self, encoder: Encoder, knn_k: int = 3, knn_temperature: float = 0.01):
        self.encoder = encoder
        self.knn_k = knn_k
        self.knn_temperature = knn_temperature
        self.ids: list[str] = []
        self.texts: list[str] = []
        self.labels: np.ndarray | None = None
        self.X: np.ndarray | None = None
        self.clf: LogisticRegression | None = None
        self.sub_centroids: dict[str, list[tuple[str, np.ndarray]]] = {}

    # ------------------------------------------------------------------ fit
    def fit(self, categories: list[Category], extra: list[tuple[str, str]] | None = None) -> None:
        """extra: additional (text, category_id) pairs, e.g. reviewed feedback."""
        self.ids = [c.id for c in categories]
        idx = {cid: i for i, cid in enumerate(self.ids)}
        texts, labels = [], []
        for c in categories:
            # the category description itself is a useful (English) exemplar
            for t in [*c.examples, c.description] if c.description else c.examples:
                texts.append(t)
                labels.append(idx[c.id])
        for t, cid in extra or []:
            if cid in idx:
                texts.append(t)
                labels.append(idx[cid])

        self.texts = texts
        self.labels = np.array(labels)
        self.X = self.encoder.encode_cached(texts)

        self.clf = LogisticRegression(C=100.0, max_iter=5000, class_weight="balanced")
        self.clf.fit(self.X, self.labels)

        # sub-issue centroids for the issue summary
        self.sub_centroids = {}
        for c in categories:
            entries = []
            for s in c.sub_issues:
                if s.examples:
                    v = self.encoder.encode_cached([s.name, *s.examples]).mean(axis=0)
                    entries.append((s.name, v / np.linalg.norm(v)))
            self.sub_centroids[c.id] = entries
        log.info("Embedding classifier trained on %d exemplars / %d categories", len(texts), len(self.ids))

    # -------------------------------------------------------------- predict
    def predict(self, vec: np.ndarray) -> tuple[dict[str, float], dict[str, float], list[Neighbor], float]:
        """vec: (dim,) normalised embedding.

        Returns (p_logreg, p_knn, top neighbours, max cosine similarity).
        """
        assert self.clf is not None and self.X is not None
        p_lr = self.clf.predict_proba(vec[None, :])[0]
        p_lr_d = {self.ids[int(c)]: float(p) for c, p in zip(self.clf.classes_, p_lr)}

        sims = self.X @ vec
        knn_scores = np.full(len(self.ids), -1.0)
        for i in range(len(self.ids)):
            s = np.sort(sims[self.labels == i])[::-1][: self.knn_k]
            if s.size:
                knn_scores[i] = float(s.mean())
        z = (knn_scores - knn_scores.max()) / self.knn_temperature
        p_knn = np.exp(z) / np.exp(z).sum()
        p_knn_d = {cid: float(p) for cid, p in zip(self.ids, p_knn)}

        top = np.argsort(-sims)[:5]
        neighbors = [Neighbor(self.texts[j], self.ids[self.labels[j]], float(sims[j])) for j in top]
        return p_lr_d, p_knn_d, neighbors, float(sims.max())

    def sub_issue(self, category_id: str, vec: np.ndarray) -> tuple[str | None, float]:
        entries = self.sub_centroids.get(category_id) or []
        if not entries:
            return None, 0.0
        scores = [(name, float(c @ vec)) for name, c in entries]
        name, score = max(scores, key=lambda x: x[1])
        return name, score
