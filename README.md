# Multilingual Customer Complaint Classification System

An AI system that reads a customer complaint in **English, Hindi, Marathi, 8 more Indian languages, or a code-mixed
blend** (Hinglish, Marathi-English, romanized or Devanagari) and returns:

- the **category** (configurable), plus secondary categories for multi-issue complaints
- the **detected language** and code-mix composition
- a one-line English **issue summary**
- a **confidence** score
- the **sentiment**

When the system is not sure, it **sends the complaint to manual review** instead of guessing. It also adds priority,
routing, extracted entities and an explanation of the decision.

```text
"bhai paise kat gaye lekin order confirm nahi hua, refund kab milega? 10 din ho gaye"
→ Payment Issue (0.88) · Hindi-English (code-mixed, romanized) · Negative · Priority: Medium
  Summary: "Payment deducted but order not confirmed - pending ~10 days" → route to Payments & Refunds (48 h SLA)
```

| | |
|---|---|
| **Held-out accuracy** | 93.9% top-1 · **98.2% precision on auto-classified complaints** · macro-F1 0.94 ([full report](docs/EVALUATION.md)) |
| **vs. keyword matching** | 68.2% top-1 for the keyword baseline (same keyword lists), and 0% on unseen languages vs 100% for the semantic model |
| **Multi-label** | 100% of two-issue complaints get both categories; 0.8% false extra labels |
| **Languages** | en, hi, mr, code-mixed hi-en / mr-en (Devanagari or romanized), plus bn, ta, te, kn, gu, pa, ml, or, ur by cross-lingual transfer |
| **Speed / footprint** | ~25 ms per complaint on CPU, 470 MB model, runs fully offline; optional Claude escalation tier |

---

## 1. Quick start

```bash
python -m venv .venv && .venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

uvicorn app.main:app                     # first start downloads the model (~470 MB) once
```

| URL | What |
|---|---|
| http://127.0.0.1:8000/ | **Web dashboard**: classify, batch / CSV, review queue, analytics, category editor |
| http://127.0.0.1:8000/docs | Interactive OpenAPI (Swagger) docs, where every endpoint can be tried |

```bash
python -m scripts.demo                   # assignment examples + harder cases against the running API
python -m pytest -q                      # 46 tests: language ID, pipeline behaviour, API contract
python -m scripts.evaluate               # regenerates docs/EVALUATION.md
python -m scripts.compare_models         # regenerates docs/MODEL_COMPARISON.md
```

Docker: `docker build -t complaints . && docker run -p 8000:8000 complaints`. The model is baked into the image, so the
container starts offline.

Optional LLM tier: put `ANTHROPIC_API_KEY=...` in `.env` (see `.env.example`). Without it the system runs 100% locally
and uncertain complaints go to the review queue.

---

## 2. The assignment examples

None of these sentences are in the training data. The tests (`tests/test_classifier.py::test_assignment_examples`)
check that all five are auto-classified correctly.

| Customer complaint | Detected language | Predicted category | Conf. | Issue summary |
|---|---|---|---|---|
| Product is not working properly. | English | **Product Issue** | 0.87 | Product not working |
| मेरा प्रोडक्ट अभी तक डिलीवर नहीं हुआ। | Hindi | **Delivery Issue** | 0.58 | Order not delivered |
| माझं डिव्हाइस चालू होत नाहीये. | Marathi | **Device Issue** | 0.88 | Device not turning on |
| Payment deducted but order not confirmed. | English | **Payment Issue** | 0.89 | Payment deducted but order not confirmed |
| Installation अजून झालेलं नाही. | Marathi-English (code-mixed) | **Installation Issue** | 0.80 | Installation pending |

Harder cases the system also handles:

| Complaint | Result |
|---|---|
| `phne not chargng and the battry drains realy fast` | Device Issue, after typo repair (`phne→phone`, `chargng→charging`, …) |
| `order late aaya aur product bhi damaged nikla` | **Delivery Issue + Product Issue** (multi-label from clause analysis) |
| `The heater caught fire … I will go to consumer court. Order OD98234512` | Priority **Critical** (safety + legal), order id extracted, sent to a human |
| `আমার অর্ডার এখনও ডেলিভারি হয়নি।` (Bengali, no Bengali training data) | Delivery Issue (cross-lingual transfer) |
| `hello?? anyone there` | **Manual Review**, with the model's top guesses attached for the reviewer |

---

## 3. How it works

```mermaid
flowchart LR
    A[Complaint text] --> B[Language ID<br/>script + Hi/Mr markers<br/>+ code-mix ratio]
    A --> C[Normaliser<br/>typos · slang · elongation<br/>romanized → English gloss]
    C --> D[Multilingual encoder<br/>multilingual-e5-small]
    D --> E1[LogReg head]
    D --> E2[kNN prototype head]
    C --> E3[Lexical cues]
    E1 & E2 & E3 --> F[Weighted ensemble]
    C --> G[Clause segmentation] --> D
    F --> H{Confidence gate<br/>threshold · margin ·<br/>head agreement · OOD}
    H -- confident --> I[Category + secondaries]
    H -- unsure --> J{LLM tier<br/>available?}
    J -- yes --> K[Claude, structured output] --> I
    J -- no / still unsure --> L[Manual review queue]
    I --> M[Sentiment · sub-issue · entities ·<br/>summary · priority · routing]
    L -. human decision .-> N[Feedback → retrain]
    N -.-> E1
```

**Why this design.** It is semantic, multilingual, cheap and explainable:

1. **Meaning, not keywords.** A cross-lingual sentence encoder (`intfloat/multilingual-e5-small`, 100+ languages) maps
   *"Payment deducted but order not confirmed"*, *"पैसे कट गए लेकिन ऑर्डर कन्फर्म नहीं हुआ"* and *"paise kaple pan order
   confirm zali nahi"* to nearby vectors. A few-shot classifier trained on ~200 multilingual exemplars therefore
   generalises across languages and phrasings, including languages it never saw (Bengali, Tamil, Punjabi …).
2. **Two complementary heads.** A logistic-regression head learns the decision boundaries between close classes
   (Product vs Device, Delivery vs Installation). A k-NN prototype head measures similarity to concrete examples, which
   makes newly added categories work with only 3–5 examples and gives human-readable evidence ("closest training
   example: …"). A small lexical signal helps with rare romanized words. Weights are configurable.
3. **Romanized-Indic gloss.** Encoders understand Devanagari Hindi well but romanized Hinglish poorly. The normaliser
   builds a second view (*"paise kat gaye"* → *"money deducted"*) and the two embeddings are averaged. Together with
   the lexical signal this adds +1.5 pp top-1 and +0.8 pp precision in the ablation.
4. **Multi-label by clause analysis.** The text is split at clause boundaries in all three languages (*and, but, aur,
   lekin, और, लेकिन, आणि, पण …*). Each clause is classified separately, and a secondary category is reported only when
   a clause is clearly about it (≥0.6) or the whole text is genuinely split.
5. **A gate that refuses to guess.** A complaint goes to review when confidence is below threshold, the top-2 margin is
   small, the two heads disagree, or the text is unlike anything seen before (low max-similarity). Out of 8 wrong top-1
   guesses on the test set, 6 were caught by this gate rather than mis-filed.
6. **Optional LLM escalation (hybrid mode).** Only the uncertain ~15% are sent to Claude (`claude-opus-5-5`, structured
   JSON output via Pydantic, low effort, server-side refusal fallback). Cost and latency stay close to the local
   model's, and accuracy goes up on the hardest cases. Tests verify that confident cases never call the LLM.

Details and design trade-offs are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 4. Structured output (abridged)

```json
{
  "id": "CMP-A590B10877",
  "original_text": "bhai paise kat gaye lekin order confirm nahi hua, refund kab milega? 10 din ho gaye",
  "detected_language": { "code": "hi-en", "name": "Hindi-English (code-mixed), romanized", "script": "Latin",
                         "is_code_mixed": true, "composition": { "hi": 0.8, "en": 0.2 } },
  "predicted_category": "Payment Issue",
  "category_id": "payment_issue",
  "secondary_categories": [],
  "issue_summary": "Payment deducted but order not confirmed - pending ~10 days",
  "sub_issue": "Payment deducted but order not confirmed",
  "confidence": 0.875,
  "confidence_level": "High",
  "sentiment": { "label": "Negative", "polarity": -0.22, "distribution": { "Negative": 0.44, "Neutral": 0.35, "Positive": 0.21 } },
  "status": "auto_classified",
  "review_reasons": [],
  "suggested_categories": [ { "id": "payment_issue", "name": "Payment Issue", "score": 0.875 }, "…" ],
  "priority": { "level": "Medium", "reasons": ["waiting for ~10 days"], "target_resolution_hours": 48 },
  "routing": { "team": "Payments & Refunds", "sla_hours": 48 },
  "entities": { "elapsed_days": 10 },
  "decided_by": "embedding-ensemble",
  "explanation": { "romanized_gloss": "bhai money deducted but order confirm not happened, …",
                   "corrections": [], "nearest_examples": ["…"], "segments": ["…"], "component_scores": {"…": 0} }
}
```

All six required fields (**original text, detected language, predicted category, issue summary, confidence,
sentiment**) are always present. When `status` is `needs_review`, `predicted_category` is `"Manual Review"`,
`category_id` is `null`, and `suggested_categories` + `review_reasons` tell the reviewer what the model thought and why
it held back.

---

## 5. API

Base path `/api/v1`. Full reference with request/response examples: [docs/API.md](docs/API.md), plus live Swagger at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/classify` | Classify one complaint (`text`, optional `customer_id`, `channel`, `use_llm`, `store`) |
| POST | `/classify/batch` | Classify up to 500 complaints in one call |
| GET | `/complaints`, `/complaints/{id}` | History, filterable by `status` / `category` |
| GET | `/review-queue` | Complaints waiting for a human |
| POST | `/complaints/{id}/review` | Human decision; `add_to_training=true` retrains the model immediately (active learning) |
| GET / POST / DELETE | `/categories`, `/categories/{id}/examples` | **Configure categories at runtime**; the model retrains in ~1 s |
| POST | `/model/retrain` · GET `/model/info` | Retrain from config + feedback; model/threshold info |
| GET | `/stats` | Analytics: by category, language, sentiment, priority, review rate |
| GET | `/health` | Liveness / readiness |

```bash
curl -X POST http://127.0.0.1:8000/api/v1/classify \
     -H "Content-Type: application/json" \
     -d '{"text": "माझं डिव्हाइस चालू होत नाहीये.", "customer_id": "C-1029", "channel": "whatsapp"}'
```

Set `API_KEY` in the environment to require an `X-API-Key` header on all `/api/v1` calls.

---

## 6. Configuring categories

Categories live in [`config/categories.yaml`](config/categories.yaml). Each one has a description, routing team, SLA,
sub-issues (used for the summary), multilingual cue words and few-shot examples in any language. To add a category,
**edit the file or call the API**. No code changes or retraining scripts are needed:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/categories -H "Content-Type: application/json" -d '{
  "name": "Warranty Issue",
  "description": "Warranty claim rejected, warranty card missing, extended warranty not registered",
  "team": "Warranty Desk", "sla_hours": 72,
  "examples": ["My warranty claim was rejected", "वारंटी कार्ड बॉक्स में नहीं था", "वॉरंटी क्लेम नाकारला"]
}'
```

The Categories tab in the dashboard does the same thing. All runtime settings (model, mode, thresholds, ensemble
weights) are environment variables; see [`.env.example`](.env.example).

---

## 7. Evaluation summary

The held-out test set ([`data/test_set.jsonl`](data/test_set.jsonl)) has 132 complaints written separately from the
training exemplars:

- 48 English, 26 Hindi, 22 Marathi, 16 Hinglish, 12 Marathi-English
- 8 complaints in 7 other Indian languages
- typos, slang and romanized text, plus 6 multi-issue complaints

| System | Top-1 | Macro-F1 | Auto-classified | Precision when auto |
|---|---|---|---|---|
| Keyword baseline | 68.2% | 0.688 | 80.3% | 81.1% |
| Semantic only (no lexical, no gloss) | 92.4% | 0.921 | 86.4% | 97.4% |
| **Full ensemble (production)** | **93.9%** | **0.938** | 84.8% | **98.2%** |

| Language group | Keyword baseline | Full system |
|---|---|---|
| English | 70.8% | 93.8% |
| Hindi | 65.4% | 96.2% |
| Marathi | 63.6% | 86.4% |
| Hinglish | 87.5% | 93.8% |
| Marathi-English | 91.7% | 100% |
| Other Indian languages (zero training data) | 0% | 100% |

The full report covers the confusion matrix, per-category P/R/F1, the threshold/coverage trade-off curve, language-ID
accuracy, every remaining error, and caveats about tuning on this set: [docs/EVALUATION.md](docs/EVALUATION.md).
Encoder benchmark: [docs/MODEL_COMPARISON.md](docs/MODEL_COMPARISON.md).

---

## 8. Project layout

```text
app/
  main.py                   FastAPI app, startup training, dashboard route
  api/routes.py, schemas.py REST endpoints and Pydantic contracts
  core/
    pipeline.py             orchestration: ensemble, clauses, gate, LLM escalation, output
    language.py             language & code-mix detection (12 scripts, Hindi/Marathi markers)
    normalizer.py           typo/slang repair, romanized-Indic gloss
    encoder.py              sentence-transformer wrapper with embedding cache
    classifiers/            embedding.py (LogReg + kNN), lexical.py, llm.py (Claude)
    sentiment.py            few-shot embedding head + negation-aware multilingual lexicon
    insights.py             entities, issue summary, priority & SLA
    categories.py, store.py category registry (YAML) and SQLite history / review / feedback
  static/index.html         dashboard (vanilla JS, no build step)
config/                     categories.yaml, sentiment.yaml
data/test_set.jsonl         held-out evaluation set
scripts/                    evaluate.py, compare_models.py, demo.py
tests/                      pytest suite (isolated temp DB + config, LLM mocked)
docs/                       ARCHITECTURE.md, API.md, EVALUATION.md, MODEL_COMPARISON.md
```

## 9. Limitations and next steps

- **Data.** About 200 hand-written exemplars bootstrap the system. With real tickets, fine-tuning the encoder
  (SetFit / contrastive) on a few thousand reviewed complaints would be the next step. The review queue already
  collects those labels.
- **Marathi** is the weakest language (86% top-1). Most of its errors go to review rather than being mis-filed.
  More Marathi exemplars and a larger encoder (`EMBEDDING_MODEL=intfloat/multilingual-e5-base`) both help.
- **Product vs Device** is a fuzzy business boundary (is a TV that won't turn on a product or a device fault?). The
  definitions in `categories.yaml` encode one convention, and the multi-label output surfaces the overlap.
- **Language ID** for very short or ambiguous Devanagari text defaults to Hindi. Audio and transcripts, images of
  damaged goods, and per-customer history are natural extensions.
- **Production hardening.** Postgres instead of SQLite, authentication beyond an API key, async workers for very large
  batches, and drift monitoring on review rate and confidence.
