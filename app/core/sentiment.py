"""Multilingual sentiment: embedding few-shot head + negation-aware lexicon.

Re-uses the classification encoder, so it adds no extra model download.
The lexicon contributes explicit polarity cues (with negation handling,
e.g. "not happy" / "खुश नहीं" / "समाधानी नाही") the few-shot head may miss.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression

from .encoder import Encoder

LABELS = ["Negative", "Neutral", "Positive"]

POSITIVE = {
    "good", "great", "excellent", "happy", "satisfied", "thanks", "thank", "awesome", "perfect",
    "polite", "helpful", "love", "nice", "amazing", "resolved", "smooth", "best",
    "अच्छा", "अच्छी", "बढ़िया", "धन्यवाद", "खुश", "शानदार", "संतुष्ट", "छान", "उत्तम", "समाधानी", "आनंदी", "आभार",
    "badhiya", "accha", "achha", "khush", "dhanyavad", "chhan", "mast", "shukriya",
}
NEGATIVE = {
    "worst", "bad", "poor", "pathetic", "terrible", "horrible", "useless", "disappointed", "frustrated", "angry",
    "fraud", "cheat", "cheated", "scam", "rude", "broken", "damaged", "defective", "never", "waste", "pathetic",
    "unacceptable", "annoyed", "harassment", "irritated", "disgusting", "faulty", "failed", "stuck",
    "खराब", "घटिया", "बेकार", "बकवास", "निराश", "परेशान", "धोखा", "बदतमीजी", "गुस्सा", "वाईट", "त्रास", "फसवणूक",
    "बेकार", "संताप", "निराशा", "उद्धट",
    "bekaar", "bekar", "ghatiya", "bakwas", "pareshan", "dhokha", "vait", "tras", "faltu",
}
NEGATORS = {"not", "no", "never", "nahi", "nahin", "nhi", "नहीं", "नही", "नाही", "न", "don't", "didn't", "isn't", "wasn't"}
_TOK = re.compile(r"[\wऀ-ॿ']+")


class SentimentAnalyzer:
    def __init__(self, encoder: Encoder, exemplar_file: Path):
        self.encoder = encoder
        data = yaml.safe_load(Path(exemplar_file).read_text(encoding="utf-8"))
        texts, y = [], []
        for label in LABELS:
            for t in data.get(label, []):
                texts.append(t)
                y.append(LABELS.index(label))
        X = encoder.encode_cached(texts)
        self.clf = LogisticRegression(C=4.0, max_iter=2000, class_weight="balanced").fit(X, y)

    @staticmethod
    def lexicon_score(text: str) -> float:
        """Returns polarity in [-1, 1] (0 when no cue words)."""
        toks = _TOK.findall(text.lower())
        score, hits = 0.0, 0
        for i, t in enumerate(toks):
            pol = 1 if t in POSITIVE else -1 if t in NEGATIVE else 0
            if not pol:
                continue
            window = toks[max(0, i - 3): i + 3]  # Hindi/Marathi negators follow the word
            if any(w in NEGATORS for w in window if w != t):
                pol = -pol if pol > 0 else pol  # "not good" -> negative; "not bad" stays mildly negative
            score += pol
            hits += 1
        return 0.0 if hits == 0 else max(-1.0, min(1.0, score / hits))

    def analyze(self, vec: np.ndarray, text: str) -> dict:
        p = self.clf.predict_proba(vec[None, :])[0]  # Negative, Neutral, Positive
        lex = self.lexicon_score(text)
        if lex:
            lex_p = np.array([max(0.0, -lex), 1 - abs(lex), max(0.0, lex)])
            p = 0.7 * p + 0.3 * lex_p
        label = LABELS[int(np.argmax(p))]
        polarity = float(p[2] - p[0])  # -1 (very negative) .. +1 (very positive)
        return {
            "label": label,
            "score": round(float(np.max(p)), 3),
            "polarity": round(polarity, 3),
            "distribution": {LABELS[i]: round(float(v), 3) for i, v in enumerate(p)},
        }
