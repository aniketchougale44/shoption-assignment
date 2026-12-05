"""Runtime settings. Every value can be overridden with an environment variable
(or a `.env` file) so the same image runs in dev, test and production."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]


def _load_dotenv() -> None:
    """Minimal .env loader (avoids an extra dependency)."""
    env_file = ROOT_DIR / ".env"
    if not env_file.exists():
        return
    for line in env_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class Settings:
    # --- model ---------------------------------------------------------
    embedding_model: str = _env("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
    # "embedding" = local model only, "hybrid" = local model + LLM escalation for
    # low-confidence cases, "llm" = LLM for every complaint (local model as fallback)
    classifier_mode: str = _env("CLASSIFIER_MODE", "hybrid")
    llm_model: str = _env("LLM_MODEL", "claude-opus-5-5")

    # --- decision thresholds ---------------------------------------------
    confidence_threshold: float = float(_env("CONFIDENCE_THRESHOLD", "0.50"))
    min_margin: float = float(_env("MIN_MARGIN", "0.10"))
    secondary_threshold: float = float(_env("SECONDARY_THRESHOLD", "0.45"))
    ood_similarity: float = float(_env("OOD_SIMILARITY", "0.83"))

    # --- ensemble weights ---------------------------------------------------
    w_logreg: float = float(_env("W_LOGREG", "0.55"))
    w_knn: float = float(_env("W_KNN", "0.30"))
    w_lexical: float = float(_env("W_LEXICAL", "0.15"))
    use_gloss: bool = _env("USE_GLOSS", "true").lower() == "true"  # romanized-Indic gloss view

    # --- paths ----------------------------------------------------------------
    categories_file: Path = field(default_factory=lambda: Path(_env("CATEGORIES_FILE", str(ROOT_DIR / "config" / "categories.yaml"))))
    sentiment_file: Path = field(default_factory=lambda: ROOT_DIR / "config" / "sentiment.yaml")
    db_path: Path = field(default_factory=lambda: Path(_env("DB_PATH", str(ROOT_DIR / "data" / "complaints.db"))))
    cache_dir: Path = field(default_factory=lambda: Path(_env("CACHE_DIR", str(ROOT_DIR / ".cache"))))

    # --- API --------------------------------------------------------------------
    api_key: str = _env("API_KEY", "")  # if set, X-API-Key header is required
    max_batch_size: int = int(_env("MAX_BATCH_SIZE", "500"))

    @property
    def llm_available(self) -> bool:
        return bool(os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"))


settings = Settings()
