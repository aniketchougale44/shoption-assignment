"""Request / response contracts (rendered in the OpenAPI docs at /docs)."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class ComplaintIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000, examples=["Payment deducted but order not confirmed."])
    customer_id: str | None = Field(None, examples=["CUST-1029"])
    channel: str | None = Field(None, examples=["whatsapp"], description="email / whatsapp / app / call-transcript ...")
    use_llm: bool | None = Field(None, description="Force (true) or disable (false) LLM escalation for this request")
    store: bool = Field(True, description="Persist the result (and enqueue it for review if needed)")


class BatchIn(BaseModel):
    complaints: list[ComplaintIn] = Field(..., min_length=1)


class LanguageOut(BaseModel):
    code: str
    name: str
    primary_language: str
    script: str
    is_code_mixed: bool
    confidence: float
    composition: dict[str, float]


class SentimentOut(BaseModel):
    label: Literal["Positive", "Negative", "Neutral"]
    score: float
    polarity: float
    distribution: dict[str, float]


class CategoryScore(BaseModel):
    id: str
    name: str
    confidence: float


class Suggestion(BaseModel):
    id: str
    name: str
    score: float


class PriorityOut(BaseModel):
    level: Literal["Critical", "High", "Medium", "Low"]
    score: int
    reasons: list[str]
    target_resolution_hours: int


class ClassificationOut(BaseModel):
    id: str | None = None
    created_at: float | None = None
    customer_id: str | None = None
    channel: str | None = None
    original_text: str
    detected_language: LanguageOut
    predicted_category: str
    category_id: str | None
    secondary_categories: list[CategoryScore]
    issue_summary: str
    sub_issue: str | None
    confidence: float
    confidence_level: Literal["High", "Medium", "Low"]
    sentiment: SentimentOut
    status: Literal["auto_classified", "needs_review", "reviewed"]
    review_reasons: list[str]
    suggested_categories: list[Suggestion]
    priority: PriorityOut
    routing: dict[str, Any] | None
    entities: dict[str, Any]
    decided_by: str
    explanation: dict[str, Any]
    processing_ms: float
    review: dict[str, Any] | None = None


class BatchOut(BaseModel):
    count: int
    auto_classified: int
    needs_review: int
    results: list[ClassificationOut]


class ReviewIn(BaseModel):
    category_ids: list[str] = Field(..., min_length=1, description="Correct category id(s); first one is primary")
    reviewer: str | None = None
    notes: str | None = None
    add_to_training: bool = Field(True, description="Feed this decision back into the model (active learning)")


class SubIssueIn(BaseModel):
    name: str
    examples: list[str] = []


class CategoryIn(BaseModel):
    id: str | None = Field(None, description="Defaults to a slug of the name")
    name: str
    description: str = ""
    team: str = "General Support"
    sla_hours: int = 48
    keywords: list[str] = []
    sub_issues: list[SubIssueIn] = []
    examples: list[str] = Field(..., min_length=3, description="At least 3 distinct example complaints (any language)")

    @field_validator("examples")
    @classmethod
    def _meaningful_examples(cls, v: list[str]) -> list[str]:
        cleaned = list(dict.fromkeys(e.strip() for e in v if e and e.strip()))
        too_short = [e for e in cleaned if len(e) < 8 or not any(ch.isalpha() for ch in e)]
        if too_short:
            raise ValueError(f"examples must be real complaint sentences (>= 8 characters, containing words); got {too_short[:3]}")
        if len(cleaned) < 3:
            raise ValueError("at least 3 *distinct* examples are required")
        return cleaned

    @field_validator("name")
    @classmethod
    def _name_not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("name must not be empty")
        return v.strip()


class ExamplesIn(BaseModel):
    examples: list[str] = Field(..., min_length=1)
