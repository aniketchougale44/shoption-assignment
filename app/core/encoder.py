"""Thin wrapper around a multilingual sentence-embedding model.

* Lazily loads the model once per process.
* Handles model-specific prompt prefixes (E5 models expect "query: ").
* Caches embeddings of training exemplars on disk so restarts are instant.
"""
from __future__ import annotations

import hashlib
import logging
import threading
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


class Encoder:
    def __init__(self, model_name: str, cache_dir: Path):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._model = None
        self._lock = threading.Lock()
        self._prefix = "query: " if "e5" in model_name.lower() else ""
        self._mem_cache: dict[str, np.ndarray] = {}

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import SentenceTransformer

                    log.info("Loading embedding model %s ...", self.model_name)
                    self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    @property
    def dim(self) -> int:
        return int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """L2-normalised embeddings, shape (n, dim)."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        missing = [t for t in dict.fromkeys(texts) if t not in self._mem_cache]
        if missing:
            vecs = self.model.encode(
                [self._prefix + t for t in missing],
                batch_size=batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
            for t, v in zip(missing, vecs):
                self._mem_cache[t] = v
            if len(self._mem_cache) > 50_000:  # crude bound on memory
                self._mem_cache.clear()
                for t, v in zip(missing, vecs):
                    self._mem_cache[t] = v
        return np.stack([self._mem_cache[t] for t in texts])

    def encode_cached(self, texts: list[str]) -> np.ndarray:
        """Encode a (training) corpus using an on-disk cache keyed by content."""
        key = hashlib.sha1(("\x1f".join([self.model_name, *texts])).encode("utf-8")).hexdigest()[:16]
        path = self.cache_dir / f"emb_{key}.npy"
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] == len(texts):
                for t, v in zip(texts, arr):
                    self._mem_cache.setdefault(t, v)
                return arr
        arr = self.encode(texts)
        np.save(path, arr)
        return arr
