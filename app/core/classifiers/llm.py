"""Optional LLM tier (Claude) - used as an *escalation* path.

In ``hybrid`` mode the fast local model handles every complaint; only the ones
it is unsure about (low confidence / small margin / out-of-distribution) are
sent to Claude, which reads the category definitions and returns a structured
judgement. That keeps cost and latency low (typically <15 % of traffic) while
lifting accuracy on the hardest, most ambiguous complaints.

The tier is entirely optional: without ANTHROPIC_API_KEY the system runs
fully offline and low-confidence complaints go to the human review queue.
"""
from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel, Field

from ..categories import Category

log = logging.getLogger(__name__)


class LLMJudgement(BaseModel):
    primary_category_id: str = Field(description="id of the best matching category, or 'other'")
    secondary_category_ids: list[str] = Field(default_factory=list, description="other categories that clearly also apply")
    confidence: float = Field(description="0-1 probability that primary_category_id is correct")
    issue_summary: str = Field(description="one short English sentence describing the actual problem")
    sentiment: Literal["Positive", "Negative", "Neutral"]
    detected_language: str = Field(description="language name(s), e.g. 'Marathi', 'Hindi-English (code-mixed)'")


SYSTEM_PROMPT = """You are a senior customer-support triage analyst for an Indian consumer-electronics and e-commerce company.
Customers write in English, Hindi, Marathi, other Indian languages, romanized Hindi/Marathi, or a mix, often informally and with typos.

Classify the complaint into the categories defined below. Judge by the customer's actual problem, not by surface keywords:
- a broken item that *arrived* broken is a Product Issue; the wrong item arriving is a Delivery Issue;
- an electronic gadget that will not power on / connect / charge, or has a hardware fault, is a Device Issue, while general "product does not work / poor quality" for appliances and goods is a Product Issue;
- complaints about the support staff or unresolved tickets are a Service Issue.
List secondary categories only when the complaint clearly describes more than one distinct problem.
Give a calibrated confidence: below 0.5 if the text is too vague to decide."""


class LLMClassifier:
    def __init__(self, model: str):
        import anthropic  # imported lazily so the package is optional

        self.model = model
        self.client = anthropic.Anthropic(max_retries=2, timeout=30.0)

    @staticmethod
    def _category_block(categories: list[Category]) -> str:
        lines = []
        for c in categories:
            subs = "; ".join(s.name for s in c.sub_issues)
            lines.append(f"- id: {c.id} | name: {c.name}\n  definition: {c.description}\n  typical issues: {subs}")
        return "\n".join(lines)

    def classify(self, text: str, categories: list[Category]) -> LLMJudgement | None:
        user = (
            f"Categories:\n{self._category_block(categories)}\n\n"
            f"Complaint (verbatim, between the markers):\n<<<\n{text}\n>>>"
        )
        try:
            # Classification is a short, well-specified task -> low effort keeps
            # latency/cost down. Server-side fallbacks re-run the request on a
            # fallback model if the primary one declines (policy refusal).
            response = self.client.beta.messages.parse(
                model=self.model,
                max_tokens=2048,
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                output_config={"effort": "low"},
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user}],
                output_format=LLMJudgement,
            )
        except Exception as exc:  # network / auth / rate-limit: degrade gracefully
            log.warning("LLM escalation failed (%s): %s", type(exc).__name__, exc)
            return None
        if response.stop_reason == "refusal" or response.parsed_output is None:
            log.warning("LLM returned no usable output (stop_reason=%s)", response.stop_reason)
            return None
        judgement: LLMJudgement = response.parsed_output
        valid = {c.id for c in categories}
        if judgement.primary_category_id not in valid:
            log.warning("LLM returned unknown category %s", json.dumps(judgement.primary_category_id))
            return None
        judgement.secondary_category_ids = [c for c in judgement.secondary_category_ids if c in valid and c != judgement.primary_category_id]
        judgement.confidence = max(0.0, min(1.0, judgement.confidence))
        return judgement
