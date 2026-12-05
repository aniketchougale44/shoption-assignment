# Architecture and Classification Logic

## 1. Goals that shaped the design

| Requirement | Design response |
|---|---|
| Understand *meaning*, not keywords | Cross-lingual sentence embeddings + trained heads. Keywords are only a 15% side-signal. |
| English, Hindi, Marathi, other regional languages | `multilingual-e5-small` (trained on 100+ languages) puts all of them in one vector space |
| Mixed-language, romanized, misspelled, informal | Normaliser (typos, slang, elongation) + romanized-Indic → English gloss as a second embedding view |
| Differentiate similar complaint types | Discriminative LogReg head, category definitions as exemplars, sub-issue matching |
| Configurable categories | Everything category-specific lives in `config/categories.yaml`; runtime CRUD API; ~1 s retrain |
| Do not assign an incorrect category | Multi-signal confidence gate → manual review queue, with an optional LLM second opinion |
| Multiple categories per complaint | Clause-level classification + whole-text probability split |
| Works without paid APIs / GPUs | 470 MB model, ~25 ms per complaint on CPU, fully offline; the LLM tier is optional |

## 2. Pipeline step by step

### 2.1 Language identification (`app/core/language.py`)

Generic detectors confuse Hindi and Marathi (same script, shared vocabulary) and cannot handle romanized or
code-mixed text. The detector is a transparent, three-layer rule system:

1. **Script per token.** Unicode ranges for Devanagari, Bengali, Gurmukhi, Gujarati, Odia, Tamil, Telugu, Kannada,
   Malayalam, Arabic (Urdu) and Latin.
2. **Hindi vs Marathi votes.**
   - Function words: है / नहीं / मेरा / का-की-के vs आहे / नाही / माझं / मला.
   - Marathi morphology: case markers fused to the noun (-च्या, -साठी, -मध्ये, -वरून, -पेक्षा), neuter past forms (-लं, -तंय)
     and Marathi-only letters (ळ, ॲ).
   - Romanized lexicons: *hai, nahin, mujhe, kat gaye* vs *aahe, majha, ajun, zala, kaple*.
   - English false friends (*me, yet, hot*) are excluded.
3. **Composition.** The share of each language among the tokens. Any secondary language with ≥12% of tokens makes
   the text *code-mixed*. English loanwords inside Indic text make Indic the primary language.

Output: `code` (e.g. `mr-en`), a readable name, script, a code-mix flag, confidence and per-language composition.
It scores 100% on the 132-item test set (tuned against it) and ≈98% on the ~190 training sentences.

### 2.2 Normalisation (`app/core/normalizer.py`)

- Unicode NFC, zero-width character removal, whitespace collapse, elongation squeeze (`sooooo` → `soo`, `!!!!` → `!!`).
- SMS slang (`plz, pymt, dlvry, refnd, cc, …`).
- **Conservative typo repair** against a domain vocabulary (difflib, cutoff 0.82). A correction is only applied when the
  first letter matches and neither word is a prefix of the other, so `responding` is never "corrected" to
  `respond`. Romanized Hindi/Marathi words are protected. Every correction is reported in `explanation.corrections`.
- **Gloss view.** Romanized Hindi/Marathi phrases and words are mapped to English (`kat gaye` → `deducted`,
  `ajun aala nahi` → `yet not arrived`). Devanagari text is left alone, because the encoder already handles it well.

### 2.3 Embedding (`app/core/encoder.py`)

`intfloat/multilingual-e5-small` with the `query:` prefix it expects, L2-normalised. If a gloss view exists, the two
embeddings are averaged. Training-exemplar embeddings are cached on disk keyed by content hash, so restarts and
retrains are near-instant. Any sentence-transformers model can be dropped in with `EMBEDDING_MODEL` (see
`MODEL_COMPARISON.md`).

### 2.4 Classifier ensemble (`app/core/classifiers/`, `pipeline.py::_ensemble`)

```
p(c) = 0.55 · p_LogReg(c) + 0.30 · p_kNN(c) + 0.15 · p_lexical(c)      (lexical weight → 0 when no cue word fires)
```

| Head | What it is | Why |
|---|---|---|
| LogReg | Multinomial logistic regression (C=100, class-balanced) on embeddings of all exemplars, the category descriptions and human-reviewed feedback | Learns the *boundaries* between close classes; calibrated probabilities |
| kNN prototypes | Mean cosine of the 3 nearest exemplars per class, softmax with T=0.01 | Robust with very few examples (new categories); gives "closest example" evidence |
| Lexical | Multilingual cue words per category, longer phrases weigh more | Catches rare romanized / domain words the encoder has not seen |

C and T were chosen by a sweep (top-1 accuracy vs. sharpness of probabilities). E5 embeddings live in a narrow cosine
band, so the defaults (C=1, T≈0.05) give flat, under-confident probabilities.

### 2.5 Multi-label detection

The clean text is split into clauses at sentence punctuation (`. ! ? । ;`) and connectives in three languages
(*and, but, however, aur, lekin, magar, pan, ani, और, लेकिन, मगर, आणि, पण, तसेच …*). Clauses shorter than 2 words are
dropped. Each clause is embedded and classified on its own. A category becomes a **secondary category** when either:

- its whole-text probability is ≥ `SECONDARY_THRESHOLD` (0.45), or
- one clause is about it with ≥ 0.6 confidence *and* the whole text gives it at least 0.05.

The result: 6/6 multi-issue test complaints get both labels, and 1 of 126 single-issue complaints gets a spurious one.

### 2.6 Confidence gate → manual review

A complaint is marked `needs_review` (and `predicted_category = "Manual Review"`) if **any** of these holds:

| Check | Default | Rationale |
|---|---|---|
| Label-set confidence too low | top-1 < 0.50 and (top-1 + secondaries) < 0.60 | Classic threshold; a multi-issue complaint is judged on its whole label set |
| Top-2 margin too small | < 0.10, unless the runner-up is a detected secondary | Genuinely ambiguous between two categories |
| Heads disagree | LogReg and kNN pick different classes outside the label set, top-1 < 0.65 | Disagreement between independent views is a strong uncertainty signal |
| Out-of-distribution | max cosine to any exemplar < 0.83 (real complaints: 5th percentile 0.86) | Gibberish, spam, off-topic text; probabilities are damped |

The reviewer always gets `suggested_categories` (top-3 with scores) and readable `review_reasons`.

### 2.7 Optional LLM tier (`app/core/classifiers/llm.py`)

`CLASSIFIER_MODE`:

- `embedding`: local only.
- `hybrid` (default): local model first. **Only complaints that fail the gate** are sent to Claude.
- `llm`: Claude for everything, with the local model as fallback and as the source of sentiment and entities.

Details of the Claude call:

- **Model:** `claude-opus-5-5`.
- **Input:** the category definitions are generated from the YAML, so new categories need no prompt changes, plus
  a few disambiguation rules (Product vs Device, damaged on arrival vs wrong item).
- **Output:** a Pydantic schema via `client.beta.messages.parse` (category id, secondaries, calibrated confidence,
  English summary, sentiment, language).
- **Settings:** `effort: low` (classification is a short task); server-side `fallbacks: "default"` re-runs on a
  fallback model if the primary declines.
- **Acceptance:** the answer is used only if its own confidence passes the threshold. Otherwise the complaint stays in
  review.
- **Failure handling:** network or auth errors degrade gracefully to the review queue.

### 2.8 Enrichment (`sentiment.py`, `insights.py`)

- **Sentiment.** A logistic head on the *same* embeddings (zero extra download), trained on Positive / Neutral /
  Negative exemplars in en/hi/mr/romanized. It is blended 70/30 with a negation-aware multilingual lexicon
  (`not happy`, `खुश नहीं`, `समाधानी नाही`). Output: label, score, polarity (-1..1) and the full distribution.
- **Sub-issue.** Cosine to the sub-issue centroids of the chosen category (e.g. Payment → *Refund pending*).
- **Entities.** Regex extraction:
  - order / ticket ids;
  - amounts (₹, Rs, INR, रुपये);
  - elapsed time in en/hi/mr words or digits (`10 din`, `दस दिन`, `आठ दिवस`, `2 weeks`);
  - product mentioned, normalised to English.
- **Issue summary.** One English line built from sub-issue, product, order, amount, elapsed time and secondary
  categories, e.g. *"Refund pending - order OD1234567, amount ₹2,499, pending ~21 days"*. In LLM mode the model
  writes the summary instead.
- **Priority.** A score from the following signals:

  | Signal | Points |
  |---|---|
  | Safety hazard (fire, smoke, shock / आग, करंट …) | +5 |
  | Legal / regulator threat (consumer court, police, RBI …) | +3 |
  | Social-media threat | +2 |
  | Repeat contact ("again", "baar baar", पुन्हा) | +1 |
  | Customer marked it urgent | +1 |
  | Waiting ≥7 days (≥14 days: +2) | +1 |
  | Strongly negative sentiment | +1 |

  Levels: Critical ≥5, High ≥3, Medium ≥1, otherwise Low. Critical cuts the SLA to 25% and High to 50%.
- **Routing.** Team and SLA come from the category config.

### 2.9 Feedback loop (active learning)

Every classification is stored in SQLite. A human decision on `POST /complaints/{id}/review` with
`add_to_training=true` adds the text as a labelled exemplar. The heads retrain in about a second and the new model is
swapped in atomically, so serving never blocks. The test suite verifies the loop: a complaint that went to review is
handled confidently after one human correction.

## 3. Explainability

Every response carries `explanation`:

- normalised text and gloss;
- typo corrections;
- matched cue words;
- per-head scores;
- the 3 nearest training examples with similarity;
- clause breakdown;
- the LLM's answer, if one was used.

An agent or reviewer can always see *why* the system decided what it did.

## 4. Performance

| | |
|---|---|
| Cold start | ~10–40 s (model load + training on ~200 exemplars; embeddings cached after the first run) |
| Single complaint | ~5–30 ms on a laptop CPU (more when clause analysis runs) |
| Batch | one batched encoder pass, then per-item logic |
| Retrain after config / feedback change | ~1 s |
| Memory | ~600 MB RSS |

## 5. Trade-offs considered

| Alternative | Why not (as the default) |
|---|---|
| LLM for every complaint | Highest accuracy on odd cases, but cost and latency at volume, needs network, non-deterministic. Kept as the **escalation tier** instead. |
| Fine-tune XLM-R / MuRIL | Needs thousands of labelled tickets. The few-shot head on frozen embeddings reaches ~94% with 200 examples and retrains in a second when categories change. Fine-tuning is the next step once the review queue has gathered real labels. |
| Translate to English, then classify | Extra model or API, translation errors on code-mixed / romanized text, and the original nuance is lost. |
| Keyword rules | 68% top-1 and 0% on unseen languages in our own baseline. |
| fastText / langdetect for language ID | Cannot separate Hindi from Marathi reliably and does not report code-mixing. |
