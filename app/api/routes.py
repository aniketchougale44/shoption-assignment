from __future__ import annotations

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request

from ..core.categories import Category, SubIssue, slugify
from ..core.config import settings
from .schemas import (
    BatchIn, BatchOut, CategoryIn, ClassificationOut, ComplaintIn, ExamplesIn, ReviewIn,
)


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header")


router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])


def _svc(request: Request):
    return request.app.state.classifier, request.app.state.store, request.app.state.registry


# ------------------------------------------------------------- classification
@router.post("/classify", response_model=ClassificationOut, tags=["Classification"],
             summary="Classify a single complaint (any language)")
def classify(body: ComplaintIn, request: Request):
    clf, store, _ = _svc(request)
    result = clf.classify(body.text, use_llm=body.use_llm)
    if body.store:
        store.add(result, body.customer_id, body.channel)
    return result


@router.post("/classify/batch", response_model=BatchOut, tags=["Classification"],
             summary="Classify up to MAX_BATCH_SIZE complaints in one call")
def classify_batch(body: BatchIn, request: Request):
    clf, store, _ = _svc(request)
    if len(body.complaints) > settings.max_batch_size:
        raise HTTPException(413, f"Batch too large (max {settings.max_batch_size})")
    results = clf.classify_many([c.text for c in body.complaints])
    for c, r in zip(body.complaints, results):
        if c.store:
            store.add(r, c.customer_id, c.channel)
    review = sum(r["status"] == "needs_review" for r in results)
    return {"count": len(results), "auto_classified": len(results) - review, "needs_review": review, "results": results}


# ------------------------------------------------------------ complaints & review
@router.get("/complaints", response_model=list[ClassificationOut], tags=["Complaints"])
def list_complaints(request: Request, status: str | None = None, category: str | None = None,
                    limit: int = Query(50, le=500), offset: int = 0):
    return request.app.state.store.list(status, category, limit, offset)


@router.get("/complaints/{complaint_id}", response_model=ClassificationOut, tags=["Complaints"])
def get_complaint(complaint_id: str, request: Request):
    item = request.app.state.store.get(complaint_id)
    if not item:
        raise HTTPException(404, "Complaint not found")
    return item


@router.get("/review-queue", response_model=list[ClassificationOut], tags=["Manual review"],
            summary="Complaints the model was not confident about")
def review_queue(request: Request, limit: int = Query(100, le=500)):
    return request.app.state.store.list("needs_review", None, limit, 0)


@router.post("/complaints/{complaint_id}/review", response_model=ClassificationOut, tags=["Manual review"],
             summary="Human decision; optionally fed back into the model (active learning)")
def review_complaint(complaint_id: str, body: ReviewIn, request: Request):
    clf, store, registry = _svc(request)
    cats = [registry.get(c) for c in body.category_ids]
    if any(c is None for c in cats):
        raise HTTPException(422, f"Unknown category id(s). Valid: {[c.id for c in registry.all()]}")
    item = store.review(complaint_id, body.category_ids, cats[0].name, body.reviewer, body.notes, body.add_to_training)
    if not item:
        raise HTTPException(404, "Complaint not found")
    if body.add_to_training:
        clf.train()
    return item


# ------------------------------------------------------------------ categories
@router.get("/categories", tags=["Categories"], summary="List configured categories")
def list_categories(request: Request, include_examples: bool = False):
    out = []
    for c in request.app.state.registry.all():
        d = c.to_dict()
        d["example_count"] = len(c.examples)
        if not include_examples:
            d.pop("examples")
        out.append(d)
    return out


@router.post("/categories", tags=["Categories"], status_code=201,
             summary="Create or replace a category - the model retrains immediately")
def upsert_category(body: CategoryIn, request: Request):
    clf, _, registry = _svc(request)
    cat = Category(
        id=body.id or slugify(body.name), name=body.name, description=body.description, team=body.team,
        sla_hours=body.sla_hours, keywords=body.keywords,
        sub_issues=[SubIssue(s.name, s.examples) for s in body.sub_issues], examples=body.examples,
    )
    try:
        registry.upsert(cat)
    except ValueError as e:
        raise HTTPException(422, str(e))
    stats = clf.train()
    return {"category": cat.to_dict(), "retrained": stats}


@router.post("/categories/{category_id}/examples", tags=["Categories"], summary="Add training examples to a category")
def add_examples(category_id: str, body: ExamplesIn, request: Request):
    clf, _, registry = _svc(request)
    if not registry.get(category_id):
        raise HTTPException(404, "Category not found")
    cat = registry.add_examples(category_id, body.examples)
    return {"category_id": cat.id, "example_count": len(cat.examples), "retrained": clf.train()}


@router.delete("/categories/{category_id}", tags=["Categories"])
def delete_category(category_id: str, request: Request):
    clf, _, registry = _svc(request)
    try:
        if not registry.delete(category_id):
            raise HTTPException(404, "Category not found")
    except ValueError as e:
        raise HTTPException(422, str(e))
    return {"deleted": category_id, "retrained": clf.train()}


# ----------------------------------------------------------------------- model
@router.post("/model/retrain", tags=["Model"], summary="Retrain from config + reviewed feedback")
def retrain(request: Request):
    return request.app.state.classifier.train()


@router.get("/model/info", tags=["Model"])
def model_info(request: Request):
    clf = request.app.state.classifier
    return {
        "embedding_model": settings.embedding_model,
        "mode": settings.classifier_mode,
        "llm_model": settings.llm_model if settings.llm_available else None,
        "llm_enabled": bool(clf.llm),
        "confidence_threshold": settings.confidence_threshold,
        "ensemble_weights": {"logreg": settings.w_logreg, "knn": settings.w_knn, "lexical": settings.w_lexical},
        "training_examples": clf.last_training_size,
        "categories": [c.name for c in request.app.state.registry.all()],
    }


@router.get("/stats", tags=["Analytics"], summary="Aggregate analytics for the dashboard")
def stats(request: Request):
    return request.app.state.store.stats()
