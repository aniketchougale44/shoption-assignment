"""Behavioural tests of the classification pipeline."""
import pytest

from app.core.insights import assess_priority, extract_entities

# The five examples from the assignment brief - none of them is in the training data.
SPEC_EXAMPLES = [
    ("Product is not working properly.", "Product Issue"),
    ("मेरा प्रोडक्ट अभी तक डिलीवर नहीं हुआ।", "Delivery Issue"),
    ("माझं डिव्हाइस चालू होत नाहीये.", "Device Issue"),
    ("Payment deducted but order not confirmed.", "Payment Issue"),
    ("Installation अजून झालेलं नाही.", "Installation Issue"),
]


@pytest.mark.parametrize("text, expected", SPEC_EXAMPLES)
def test_assignment_examples(classifier, text, expected):
    r = classifier.classify(text)
    assert r["suggested_categories"][0]["name"] == expected
    assert r["predicted_category"] == expected  # confident enough to auto-assign


@pytest.mark.parametrize("text, expected", [
    ("bhai refund kab milega, 2 hafte ho gaye", "payment_issue"),          # Hinglish
    ("customer care la call kela tar koni uchalat nahi", "service_issue"),  # romanized Marathi
    ("my laptp wont turn on aftr update", "device_issue"),                  # typos
    ("टीवी लगाने वाला अभी तक नहीं आया", "installation_issue"),              # Hindi, no keyword "installation"
    ("ਗਾਹਕ ਸੇਵਾ ਵਾਲੇ ਫ਼ੋਨ ਨਹੀਂ ਚੁੱਕਦੇ।", "service_issue"),                # Punjabi: zero training examples
])
def test_meaning_not_keywords(classifier, text, expected):
    assert classifier.classify(text)["suggested_categories"][0]["id"] == expected


def test_output_schema(classifier):
    r = classifier.classify("Refund of Rs 2,499 pending for order OD1234567 since 3 weeks")
    for key in ["original_text", "detected_language", "predicted_category", "issue_summary", "confidence", "sentiment"]:
        assert key in r
    assert 0 <= r["confidence"] <= 1
    assert r["sentiment"]["label"] in {"Positive", "Negative", "Neutral"}
    assert r["entities"]["amount_inr"] == 2499
    assert r["entities"]["order_id"] == "OD1234567"
    assert r["entities"]["elapsed_days"] == 21
    assert "Refund" in r["issue_summary"]


def test_multi_label(classifier):
    r = classifier.classify("order late aaya aur product bhi damaged nikla")
    found = {r["category_id"], *[s["id"] for s in r["secondary_categories"]]}
    assert {"delivery_issue", "product_issue"} <= found


def test_single_issue_has_no_spurious_secondary(classifier):
    r = classifier.classify("Payment deducted but order not confirmed.")
    assert r["secondary_categories"] == []


def test_low_confidence_goes_to_review(classifier):
    r = classifier.classify("my cat is sleeping")
    assert r["status"] == "needs_review"
    assert r["predicted_category"] == "Manual Review"
    assert r["category_id"] is None and r["review_reasons"]
    assert r["suggested_categories"]  # reviewer still gets the model's guesses


@pytest.mark.parametrize("text, label", [
    ("Thank you so much, the technician was very polite and quick!", "Positive"),
    ("Worst experience ever, totally pathetic service", "Negative"),
    ("माझ्या ऑर्डरची स्थिती काय आहे?", "Neutral"),
])
def test_sentiment(classifier, text, label):
    assert classifier.classify(text)["sentiment"]["label"] == label


def test_priority_escalation():
    sentiment = {"polarity": -0.8}
    crit = assess_priority("the heater caught fire, I will go to consumer court", sentiment, {}, 48)
    assert crit["level"] == "Critical" and crit["target_resolution_hours"] == 12
    low = assess_priority("when is the sale", {"polarity": 0.0}, {}, 72)
    assert low["level"] == "Low"


def test_entity_extraction_hindi_duration():
    assert extract_entities("दस दिन हो गए, रिफंड नहीं आया")["elapsed_days"] == 10


def test_llm_escalation_used_only_when_unsure(classifier, monkeypatch):
    """Hybrid mode: a confident local prediction must not call the LLM; an
    uncertain one must, and a confident LLM answer replaces the review status."""
    from app.core.classifiers.llm import LLMJudgement

    calls = []

    class FakeLLM:
        def classify(self, text, categories):
            calls.append(text)
            return LLMJudgement(primary_category_id="other", secondary_category_ids=[], confidence=0.9,
                                issue_summary="Customer greeting with no concrete issue", sentiment="Neutral",
                                detected_language="English")

    monkeypatch.setattr(classifier.settings, "classifier_mode", "hybrid")
    monkeypatch.setattr(type(classifier), "llm", property(lambda self: FakeLLM()))

    sure = classifier.classify("Payment deducted but order not confirmed.")
    assert sure["decided_by"] == "embedding-ensemble" and not calls

    unsure = classifier.classify("The weather is nice today")
    assert calls and unsure["decided_by"] == "llm"
    assert unsure["status"] == "auto_classified" and unsure["predicted_category"] == "Other"


def test_near_tie_primary_follows_clause_evidence(classifier):
    # "not received" is a delivery cue, but the clause that carries the problem is about the refund
    r = classifier.classify("I returned the mixer but my refund of Rs 2,499 for order OD1234567 is still not received, its been 3 weeks")
    assert r["suggested_categories"][0]["id"] in {"payment_issue", "delivery_issue"}
    assert r["category_id"] in {None, "payment_issue"}  # either Payment or held for review - never a wrong auto-label
