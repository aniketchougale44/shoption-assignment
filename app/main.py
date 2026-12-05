"""FastAPI application entry point.

    uvicorn app.main:app --reload
    -> dashboard  http://127.0.0.1:8000/
    -> API docs   http://127.0.0.1:8000/docs
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .api.routes import router
from .core.categories import CategoryRegistry
from .core.config import settings
from .core.pipeline import ComplaintClassifier
from .core.store import ComplaintStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    registry = CategoryRegistry(settings.categories_file)
    store = ComplaintStore(settings.db_path)
    classifier = ComplaintClassifier(settings, registry, feedback_provider=store.training_feedback)
    classifier.train()  # load model + fit heads before accepting traffic
    classifier.classify("warm-up: order not delivered and refund pending")  # first-request latency
    app.state.registry, app.state.store, app.state.classifier = registry, store, classifier
    yield


app = FastAPI(
    title="Multilingual Complaint Classification API",
    version="1.0.0",
    description=(
        "Classifies customer complaints written in English, Hindi, Marathi, other Indian languages and "
        "code-mixed text (Hinglish / Marathi-English) into configurable categories, with language detection, "
        "issue summary, confidence, sentiment, priority, multi-label support and a human-review loop."
    ),
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router)


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(STATIC / "index.html")


@app.get("/health", tags=["Health"])
def health():
    clf = getattr(app.state, "classifier", None)
    return {"status": "ok" if clf and clf.last_trained_at else "starting", "model": settings.embedding_model,
            "mode": settings.classifier_mode, "llm_enabled": bool(clf and clf.llm)}
