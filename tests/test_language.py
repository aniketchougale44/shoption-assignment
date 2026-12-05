import pytest

from app.core.language import detect_language
from app.core.normalizer import normalize


@pytest.mark.parametrize("text, code, mixed", [
    ("Product is not working properly.", "en", False),
    ("मेरा प्रोडक्ट अभी तक डिलीवर नहीं हुआ।", "hi", False),
    ("माझं डिव्हाइस चालू होत नाहीये.", "mr", False),
    ("Payment deducted but order not confirmed.", "en", False),
    ("Installation अजून झालेलं नाही.", "mr", True),
    ("paise kat gaye lekin order confirm nahi hua", "hi", True),
    ("majha parcel ajun aala nahi", "mr", True),   # "parcel" is an English loanword
    ("Order deliver होने में बहुत late हो रहा है।", "hi", True),
    ("আমার অর্ডার এখনও ডেলিভারি হয়নি।", "bn", False),
    ("என் போன் சார்ஜ் ஆகவில்லை.", "ta", False),
    ("મારું રિફંડ હજુ સુધી મળ્યું નથી.", "gu", False),
])
def test_language_detection(text, code, mixed):
    info = detect_language(text)
    assert info.primary_language == code
    assert info.is_code_mixed == mixed


def test_english_with_stray_words_stays_english():
    # "me", "yet", "hot" are English words that also look like romanized Indic
    for t in ["send me the bill please", "not delivered yet", "phone gets very hot"]:
        assert detect_language(t).code == "en"


def test_empty_text():
    assert detect_language("   ").code == "und"


def test_normalizer_fixes_typos_and_slang():
    n = normalize("plz help, phne not chargng and battry drains")
    assert "please" in n.clean and "charging" in n.clean and "battery" in n.clean
    assert {c["type"] for c in n.corrections} == {"slang", "spelling"}


def test_normalizer_keeps_inflections_and_hinglish():
    n = normalize("customer care is not responding, paise kat gaye")
    assert "responding" in n.clean and "paise" in n.clean
    assert "deducted" in n.gloss  # romanized gloss view


def test_elongation_squeezed():
    assert normalize("worst serviceeeee!!!!").clean == "worst servicee!!"
