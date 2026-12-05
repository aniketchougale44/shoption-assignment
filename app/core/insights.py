"""Turns a classified complaint into actionable, structured information:

* entity extraction  - order id, amount, elapsed time, product mentioned
* issue summary      - one English line an agent can read at a glance,
                       whatever language the customer wrote in
* priority / urgency - safety hazards, legal threats, repeat contacts,
                       long waits and strong negative sentiment raise priority
"""
from __future__ import annotations

import re

# ----------------------------------------------------------------- entities
_ORDER = re.compile(
    r"(?:order|ord|booking|ticket|complaint|ऑर्डर|आर्डर)\s*(?:id|no\.?|number|नंबर|क्रमांक)?\s*[:#-]?\s*([A-Z]{0,4}\d{5,}|[A-Z]{2,}[-_]?\d{3,}[A-Z0-9]*)"
    r"|#\s?([A-Z0-9]{6,})|\b([A-Z]{2,4}\d{6,})\b",
    re.IGNORECASE,
)
_AMOUNT = re.compile(
    r"(?:₹|rs\.?|inr|rupees?)\s*([\d,]+(?:\.\d+)?)|([\d,]+(?:\.\d+)?)\s*(?:₹|rs\.?|inr|rupees?|रुपये|रुपए|रुपया|रु\.?)",
    re.IGNORECASE,
)
_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "fifteen": 15, "twenty": 20, "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5, "das": 10,
    "एक": 1, "दो": 2, "तीन": 3, "चार": 4, "पांच": 5, "पाँच": 5, "दस": 10, "दोन": 2, "पाच": 5, "आठ": 8, "सात": 7,
}
_UNITS = {
    "day": 1, "days": 1, "din": 1, "dino": 1, "दिन": 1, "दिनों": 1, "दिवस": 1, "divas": 1,
    "week": 7, "weeks": 7, "hafte": 7, "hafta": 7, "हफ्ते": 7, "हफ्ता": 7, "हफ़्ते": 7, "आठवडा": 7, "आठवडे": 7, "आठवड्यांपासून": 7,
    "month": 30, "months": 30, "mahine": 30, "mahina": 30, "महीने": 30, "महीना": 30, "महिने": 30, "महिना": 30,
}
_DURATION = re.compile(r"(?<!\w)(\d+|" + "|".join(map(re.escape, _NUM_WORDS)) + r")\s*(" + "|".join(map(re.escape, sorted(_UNITS, key=len, reverse=True))) + r")", re.IGNORECASE)

PRODUCTS = {
    "air conditioner": ["air conditioner", " ac ", "एसी", "ए.सी."],
    "refrigerator": ["refrigerator", "fridge", "फ्रिज", "फ्रीज"],
    "washing machine": ["washing machine", "वॉशिंग मशीन", "वाशिंग मशीन"],
    "television": ["television", "smart tv", " tv", "टीवी", "टीव्ही"],
    "mobile phone": ["mobile", "phone", "smartphone", "मोबाइल", "मोबाईल", "फोन", "फ़ोन"],
    "laptop": ["laptop", "लैपटॉप", "लॅपटॉप"],
    "tablet": ["tablet", "ipad", "टैबलेट"],
    "router": ["router", "राउटर", "wifi", "वाईफाई", "वायफाय"],
    "earphones": ["earbuds", "earphones", "headphones", "ईयरफोन"],
    "smartwatch": ["smartwatch", "smart watch"],
    "water purifier": ["water purifier", "purifier", "ro ", "प्यूरीफायर"],
    "geyser": ["geyser", "water heater", "गीजर", "गीझर"],
    "mixer grinder": ["mixer", "grinder", "मिक्सर"],
    "cooler": ["cooler", "कूलर"],
    "chimney": ["chimney", "चिमनी"],
    "microwave": ["microwave", "oven", "माइक्रोवेव"],
    "inverter": ["inverter", "इन्वर्टर"],
}

# ----------------------------------------------------------------- urgency
SAFETY = ["fire", "smoke", "spark", "shock", "burn", "burnt", "explode", "blast", "short circuit", "electric current",
          "आग", "धुआं", "धुआँ", "करंट", "शॉर्ट सर्किट", "जल गया", "धूर", "जळला", "aag", "current lag", "dhuan"]
LEGAL = ["consumer court", "consumer forum", "legal action", "lawyer", "police", "fir", "rbi", "ombudsman", "sue",
         "उपभोक्ता", "कोर्ट", "वकील", "पुलिस", "ग्राहक मंच", "न्यायालय", "court", "case karunga", "case karenge"]
SOCIAL = ["twitter", "social media", "facebook", "instagram", "linkedin", "youtube", "review everywhere", "trustpilot"]
REPEAT = ["again", "third time", "3rd time", "multiple times", "many times", "every time", "still", "repeatedly", "since",
          "baar baar", "fir se", "phir se", "kitni baar", "बार-बार", "बार बार", "फिर से", "कई बार", "पुन्हा", "परत परत",
          "अनेक वेळा", "kitne din", "abhi tak", "अभी तक", "अजून", "ajun"]
URGENT = ["urgent", "asap", "immediately", "emergency", "jaldi", "turant", "तुरंत", "जल्दी", "लवकर", "ताबडतोब",
          "medical", "baby", "patient", "old parents"]


def _contains(text: str, cues: list[str]) -> list[str]:
    low = f" {text.lower()} "
    out = []
    for c in cues:
        if c.isascii():
            if re.search(r"(?<![a-z])" + re.escape(c.strip()) + r"(?![a-z])", low):
                out.append(c.strip())
        elif c in low:
            out.append(c)
    return out


def extract_entities(text: str) -> dict:
    ents: dict = {}
    m = _ORDER.search(text)
    if m:
        ents["order_id"] = next(g for g in m.groups() if g).upper()
    m = _AMOUNT.search(text)
    if m:
        raw = (m.group(1) or m.group(2)).replace(",", "")
        try:
            ents["amount_inr"] = float(raw) if "." in raw else int(raw)
        except ValueError:
            pass
    best = 0
    for num, unit in _DURATION.findall(text):
        n = int(num) if num.isdigit() else _NUM_WORDS.get(num.lower(), _NUM_WORDS.get(num, 0))
        days = n * _UNITS.get(unit.lower(), _UNITS.get(unit, 0))
        best = max(best, days)
    if best:
        ents["elapsed_days"] = best
    low = f" {text.lower()} "
    for canonical, variants in PRODUCTS.items():
        if any(v in low for v in variants):
            ents["product"] = canonical
            break
    return ents


def build_summary(category_name: str | None, sub_issue: str | None, entities: dict, secondary: list[str]) -> str:
    if not category_name:
        return "Unclear complaint - routed for manual review"
    head = sub_issue or category_name
    parts = [head]
    if entities.get("product"):
        parts[0] += f" ({entities['product']})"
    details = []
    if entities.get("order_id"):
        details.append(f"order {entities['order_id']}")
    if entities.get("amount_inr") is not None:
        details.append(f"amount ₹{entities['amount_inr']:,}")
    if entities.get("elapsed_days"):
        d = entities["elapsed_days"]
        details.append(f"pending ~{d} day{'s' if d != 1 else ''}")
    if details:
        parts.append(", ".join(details))
    if secondary:
        parts.append("also: " + ", ".join(secondary))
    return " - ".join(parts)


def assess_priority(text: str, sentiment: dict, entities: dict, sla_hours: int | None) -> dict:
    reasons: list[str] = []
    score = 0
    if s := _contains(text, SAFETY):
        score += 5
        reasons.append(f"safety hazard mentioned ({', '.join(s[:2])})")
    if s := _contains(text, LEGAL):
        score += 3
        reasons.append(f"legal / regulatory escalation threat ({', '.join(s[:2])})")
    if s := _contains(text, SOCIAL):
        score += 2
        reasons.append("public / social-media escalation threat")
    if _contains(text, REPEAT):
        score += 1
        reasons.append("repeat contact / long-pending issue")
    if s := _contains(text, URGENT):
        score += 1
        reasons.append("customer marked it urgent")
    days = entities.get("elapsed_days", 0)
    if days >= 7:
        score += 2 if days >= 14 else 1
        reasons.append(f"waiting for ~{days} days")
    if sentiment.get("polarity", 0) <= -0.6:
        score += 1
        reasons.append("strongly negative sentiment")

    if score >= 5:
        level = "Critical"
    elif score >= 3:
        level = "High"
    elif score >= 1:
        level = "Medium"
    else:
        level = "Low"
    factor = {"Critical": 0.25, "High": 0.5, "Medium": 1.0, "Low": 1.0}[level]
    return {
        "level": level,
        "score": score,
        "reasons": reasons,
        "target_resolution_hours": int((sla_hours or 48) * factor),
    }
