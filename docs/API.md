# API Reference

Base URL `http://<host>:8000`. All business endpoints are under `/api/v1`. Interactive docs with try-it-out:
`/docs` (Swagger) and `/redoc`. JSON in, JSON out, UTF-8 (Devanagari and other scripts are returned as-is).

**Authentication.** Off by default. If the server is started with `API_KEY=<secret>`, every `/api/v1` request must
send `X-API-Key: <secret>`; otherwise it gets `401`.

**Errors.**

| Code | Meaning |
|---|---|
| `422` | Validation errors, e.g. empty text or an unknown category id. The body has a `detail` field. |
| `404` | Unknown complaint or category id |
| `413` | Batch larger than `MAX_BATCH_SIZE` (500) |

---

## POST `/api/v1/classify`

Classify one complaint.

| Field | Type | Required | Notes |
|---|---|---|---|
| `text` | string (1–5000) | yes | Any language / script / code-mix |
| `customer_id` | string | no | Stored with the complaint |
| `channel` | string | no | e.g. `email`, `whatsapp`, `app`, `call-transcript` |
| `use_llm` | bool | no | `true` forces and `false` disables LLM escalation for this call (default: follow `CLASSIFIER_MODE`) |
| `store` | bool | no | Default `true`. Persist the complaint and enqueue it for review if needed |

```bash
curl -X POST localhost:8000/api/v1/classify -H "Content-Type: application/json"      -d '{"text":"Returned the item, refund of Rs 2,499 for order OD1234567 still not credited after 3 weeks", "customer_id":"C-7", "channel":"email"}'
```

Response `200` (real output; `nearest_examples` trimmed to one):

```json
{
  "id": "CMP-DD673558C8",
  "created_at": 1796454746.51,
  "customer_id": "C-7",
  "channel": "email",
  "original_text": "Returned the item, refund of Rs 2,499 for order OD1234567 still not credited after 3 weeks",
  "detected_language": {"code": "en", "name": "English", "primary_language": "en", "script": "Latin",
                        "is_code_mixed": false, "confidence": 0.99, "composition": {"en": 1.0}},
  "predicted_category": "Payment Issue",
  "category_id": "payment_issue",
  "secondary_categories": [],
  "issue_summary": "Refund pending - order OD1234567, amount ₹2,499, pending ~21 days",
  "sub_issue": "Refund pending",
  "confidence": 0.667,
  "confidence_level": "Medium",
  "sentiment": {"label": "Negative", "score": 0.47, "polarity": -0.276,
                "distribution": {"Negative": 0.47, "Neutral": 0.336, "Positive": 0.194}},
  "status": "auto_classified",
  "review_reasons": [],
  "suggested_categories": [{"id": "payment_issue", "name": "Payment Issue", "score": 0.667},
                           {"id": "delivery_issue", "name": "Delivery Issue", "score": 0.182},
                           {"id": "product_issue", "name": "Product Issue", "score": 0.06}],
  "priority": {"level": "High", "score": 3, "reasons": ["repeat contact / long-pending issue", "waiting for ~21 days"],
               "target_resolution_hours": 24},
  "routing": {"team": "Payments & Refunds", "sla_hours": 48},
  "entities": {"order_id": "OD1234567", "amount_inr": 2499, "elapsed_days": 21},
  "decided_by": "embedding-ensemble",
  "explanation": {
    "normalized_text": "Returned the item, refund of Rs 2,499 for order OD1234567 still not credited after 3 weeks",
    "romanized_gloss": null,
    "corrections": [],
    "keyword_hits": {"payment_issue": ["refund"]},
    "component_scores": {"semantic_logreg": 0.761, "semantic_knn": 0.6, "lexical": 0.455},
    "nearest_examples": [{"text": "delivry not done yet, order is late since 2 weeks", "category": "Delivery Issue", "similarity": 0.894}],
    "max_similarity": 0.894,
    "segments": [{"text": "Returned the item", "category": "Product Issue", "confidence": 0.295},
                 {"text": "refund of Rs 2,499 for order OD1234567 still not credited after 3 weeks", "category": "Payment Issue", "confidence": 0.664}],
    "llm": null
  },
  "processing_ms": 289.0
}
```

A near-identical complaint, *"I returned the mixer but my refund … is still not received, its been 3 weeks"*, is held
back instead: the cue "not received" pulls towards Delivery, the two semantic heads disagree, and the margin is zero.
It comes back with `"predicted_category": "Manual Review"`, the reasons `["confidence 0.36 below threshold 0.50",
"ambiguous between Payment Issue and Delivery Issue (margin -0.00)", "model components disagree (…)"]`, and the
summary *"Needs manual review - most likely: Refund pending (mixer grinder) - order OD1234567, amount ₹2,499,
pending ~21 days"*. This is the low-confidence handling in action.

### Field reference

| Field | Description |
|---|---|
| `original_text` | Exactly what was submitted |
| `detected_language` | `code` (`en`, `hi`, `mr`, `hi-en`, `mr-en`, `bn`, `ta`, …), `name`, `script`, `is_code_mixed`, `composition` (share of tokens per language) |
| `predicted_category` | Category name, or **`"Manual Review"`** when the system is not confident |
| `category_id` | Machine id; `null` when in review |
| `secondary_categories` | Other categories the complaint also clearly belongs to (multi-label) |
| `issue_summary` | One-line English description of the actual problem |
| `sub_issue` | Finer issue type within the category (from `categories.yaml`) |
| `confidence` / `confidence_level` | Probability of the top category (0–1) / High ≥0.75, Medium ≥0.5, Low |
| `sentiment` | `Positive` / `Negative` / `Neutral` + score, polarity (-1…1) and full distribution |
| `status` | `auto_classified`, `needs_review`, or `reviewed` (after a human decision) |
| `review_reasons` | Why it was held back (low confidence, ambiguity, disagreement, out-of-distribution) |
| `suggested_categories` | Top-3 candidates with scores; always present, useful to reviewers |
| `priority` | `Critical` / `High` / `Medium` / `Low`, reasons, target resolution hours |
| `routing` | Responsible team and category SLA |
| `entities` | `order_id`, `amount_inr`, `elapsed_days`, `product`, when present |
| `decided_by` | `embedding-ensemble`, `llm`, or (via review) a human |
| `explanation` | Evidence: normalised text, corrections, cue words, per-head scores, nearest examples, clause breakdown |

---

## POST `/api/v1/classify/batch`

```json
{"complaints": [{"text": "Product is not working properly."}, {"text": "माझं डिव्हाइस चालू होत नाहीये."}]}
```

→ `{"count": 2, "auto_classified": 2, "needs_review": 0, "results": [ <classification>, … ]}`. Results come back in
input order. The encoder runs one batched pass, so this is much faster than N single calls.

---

## Complaints and manual review

| Endpoint | Description |
|---|---|
| `GET /api/v1/complaints?status=needs_review&category=Payment%20Issue&limit=50&offset=0` | History, newest first |
| `GET /api/v1/complaints/{id}` | One complaint (includes a `review` block once reviewed) |
| `GET /api/v1/review-queue?limit=100` | All complaints with `status = needs_review` |
| `POST /api/v1/complaints/{id}/review` | Record the human decision |

Review body:

```json
{"category_ids": ["payment_issue", "service_issue"], "reviewer": "asha", "notes": "refund + no callback", "add_to_training": true}
```

The first id is the primary category. With `add_to_training: true` (the default), the complaint becomes a training
example and the model retrains immediately: **active learning**.

---

## Categories (runtime configuration)

| Endpoint | Description |
|---|---|
| `GET /api/v1/categories?include_examples=false` | List categories with description, team, SLA, sub-issues, keywords, example count |
| `POST /api/v1/categories` | Create or replace a category. Saved to `config/categories.yaml`; the model retrains (~1 s) |
| `POST /api/v1/categories/{id}/examples` | `{"examples": ["…", "…"]}`. Add few-shot examples, then retrain |
| `DELETE /api/v1/categories/{id}` | Remove a category (the `other` fallback is protected → `422`) |

Create body (`examples` needs ≥3 items, in any language):

```json
{
  "id": "warranty_issue",
  "name": "Warranty Issue",
  "description": "Warranty claim rejected, warranty card missing, extended warranty not registered",
  "team": "Warranty Desk",
  "sla_hours": 72,
  "keywords": ["warranty", "वारंटी", "वॉरंटी"],
  "sub_issues": [{"name": "Claim rejected", "examples": ["warranty claim rejected"]}],
  "examples": ["My warranty claim was rejected", "वारंटी कार्ड बॉक्स में नहीं था", "वॉरंटी क्लेम नाकारला"]
}
```

Response `201`: `{"category": {…}, "retrained": {"categories": 8, "training_examples": 204, "feedback_examples": 0, "seconds": 0.9}}`

---

## Model and analytics

| Endpoint | Description |
|---|---|
| `POST /api/v1/model/retrain` | Rebuild heads from config + reviewed feedback |
| `GET /api/v1/model/info` | Encoder, mode, LLM status, thresholds, ensemble weights, training size, categories |
| `GET /api/v1/stats` | Totals by status / category / language / sentiment / priority, average confidence, pending review, feedback count |
| `GET /health` | `{"status": "ok", "model": "…", "mode": "hybrid", "llm_enabled": false}` |

---

## Python client example

```python
import httpx

r = httpx.post("http://127.0.0.1:8000/api/v1/classify",
               json={"text": "Installation अजून झालेलं नाही.", "channel": "app"})
res = r.json()
if res["status"] == "needs_review":
    print("→ human triage:", res["review_reasons"], res["suggested_categories"])
else:
    print(res["predicted_category"], res["confidence"], res["routing"]["team"])
```
