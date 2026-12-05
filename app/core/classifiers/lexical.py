"""Multilingual keyword scorer.

Used two ways:
  * as a *small-weight* signal inside the ensemble (helps rare romanized words
    the encoder has never seen), and
  * as the "keyword-only" baseline in the evaluation, which demonstrates why a
    semantic model is needed (see docs/EVALUATION.md).
"""
from __future__ import annotations

import re

from ..categories import Category


class KeywordClassifier:
    def __init__(self, categories: list[Category]):
        self.fit(categories)

    def fit(self, categories: list[Category]) -> None:
        self.ids = [c.id for c in categories]
        self.patterns: dict[str, list[tuple[str, re.Pattern]]] = {}
        for c in categories:
            pats = []
            for kw in {k.strip().lower() for k in c.keywords if k.strip()}:
                if kw.isascii():
                    pats.append((kw, re.compile(r"\b" + re.escape(kw) + r"\w{0,3}\b")))
                else:  # Indic scripts: substring match (agglutinative suffixes)
                    pats.append((kw, re.compile(re.escape(kw))))
            self.patterns[c.id] = pats

    def score(self, text: str) -> tuple[dict[str, float], dict[str, list[str]]]:
        """Returns (probabilities, matched keywords per category)."""
        low = text.lower()
        raw: dict[str, float] = {}
        hits: dict[str, list[str]] = {}
        for cid, pats in self.patterns.items():
            matched = [kw for kw, p in pats if p.search(low)]
            # longer / multi-word cues are more specific -> weigh them higher
            raw[cid] = sum(1.0 + 0.5 * (" " in kw) for kw in matched)
            if matched:
                hits[cid] = sorted(matched)
        total = sum(raw.values())
        if total == 0:
            n = len(self.ids)
            return {cid: 1.0 / n for cid in self.ids}, {}
        smooth = 0.25
        denom = total + smooth * len(self.ids)
        return {cid: (raw[cid] + smooth) / denom for cid in self.ids}, hits
