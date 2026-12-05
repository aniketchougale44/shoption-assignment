"""Text normalisation for noisy, informal, code-mixed complaints.

Produces two views of each complaint:

* ``clean``  - Unicode-normalised, de-noised text (what the customer meant to type):
               SMS slang expanded ("plz" -> "please"), elongations squeezed
               ("sooooo" -> "soo") and obvious typos fixed ("delivred" -> "delivered").
* ``gloss``  - the clean text with romanized Hindi / Marathi function words
               glossed into English ("paise kat gaye" -> "money deducted").
               Multilingual encoders understand Devanagari Hindi/Marathi well but
               romanized Indic poorly; embedding both views and averaging them
               recovers most of that gap (see docs/EVALUATION.md, ablation).

Every correction is recorded so the API can explain what it changed.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass, field

_ZERO_WIDTH = re.compile(r"[​-‏‪-‮⁠﻿]")
_ELONGATION = re.compile(r"([^\d\s])\1{2,}", re.UNICODE)  # "sooooo" / "!!!!" -> 2 chars; numbers untouched
_LATIN_WORD = re.compile(r"\b[a-zA-Z]+\b")

SLANG = {
    "pls": "please", "plz": "please", "plzz": "please", "pleaseee": "please", "u": "you", "ur": "your",
    "r": "are", "nt": "not", "dnt": "don't", "dont": "don't", "didnt": "didn't", "doesnt": "doesn't",
    "isnt": "isn't", "wont": "won't", "cant": "can't", "havent": "haven't", "hasnt": "hasn't",
    "msg": "message", "pymt": "payment", "pmt": "payment", "dlvry": "delivery", "delvry": "delivery",
    "amt": "amount", "acc": "account", "a/c": "account", "asap": "as soon as possible", "wrkng": "working",
    "wrking": "working", "nw": "now", "tym": "time", "thnx": "thanks", "thx": "thanks", "ty": "thanks",
    "bcoz": "because", "bcz": "because", "coz": "because", "wid": "with", "abt": "about", "prob": "problem",
    "probs": "problems", "pblm": "problem", "prblm": "problem", "mob": "mobile", "inst": "installation",
    "techn": "technician", "tech": "technician", "cust": "customer", "cc": "customer care", "rcvd": "received",
    "recd": "received", "ordr": "order", "refnd": "refund", "wk": "week", "wks": "weeks", "hrs": "hours",
}

# Domain vocabulary used for conservative fuzzy spelling correction.
DOMAIN_VOCAB = sorted(set("""
product products delivery delivered deliver deliveries order orders ordered received receive refund refunded
payment payments paid deducted debited charged installation install installed installer technician technicians
damaged damage broken defective faulty working stopped quality replacement replace warranty device devices
battery charging charger charge screen display bluetooth wifi network internet connect connected connection
customer service support complaint complaints resolved unresolved response respond reply helpline executive
amount money account invoice billing bill transaction cancelled cancel confirmed confirm confirmation parcel
package shipment courier tracking address wrong late delayed delay pending still yet days weeks months
mobile phone laptop tablet router television refrigerator fridge washing machine cooling heating leaking
noise switch restarting hanging overheating speaker camera software update properly received cashback coupon
discount schedule scheduled appointment visit visited arrived arrive missing accessories remote rude
day week month year hour delivering charges payments refunds replied replying installing deducting crashing crashes hangs called calling
calls connecting orders working works worked shipped shipping booked booking cancelling returned return
""".split()))

# romanized Hindi/Marathi -> English gloss (phrase-level first, then words)
GLOSS_PHRASES = [
    (r"\babhi tak\b", "yet"), (r"\bab tak\b", "yet"), (r"\bkat gaye\b", "deducted"), (r"\bkat gaya\b", "deducted"),
    (r"\bkat gye\b", "deducted"), (r"\bpaise kaple\b", "money deducted"), (r"\bon hi nahi\b", "not turning on"),
    (r"\bchalu hot nahi\b", "not turning on"), (r"\bchalu nahi\b", "not turning on"), (r"\bband ho gaya\b", "stopped working"),
    (r"\bkaam nahi kar raha\b", "not working"), (r"\bkam nahi kar raha\b", "not working"), (r"\bkaam nahi karta\b", "not working"),
    (r"\bkam karat nahi\b", "not working"), (r"\bnahi aaya\b", "not arrived"), (r"\bnahi aya\b", "not arrived"),
    (r"\baala nahi\b", "not arrived"), (r"\baali nahi\b", "not arrived"), (r"\bnahi mila\b", "not received"),
    (r"\bmilala nahi\b", "not received"), (r"\bmila hi nahi\b", "not received"), (r"\bphone nahi uthate\b", "do not answer calls"),
    (r"\bkoni uchalat nahi\b", "nobody answers"), (r"\bhang ho\b", "hangs"), (r"\bhang hota\b", "hangs"),
    (r"\bgaram ho\b", "overheats"), (r"\bbaar baar\b", "repeatedly"), (r"\bpaani tapak\b", "water leaking"),
    (r"\bpani gal\b", "water leaking"),
]
GLOSS_WORDS = {
    "nahi": "not", "nahin": "not", "nhi": "not", "nai": "not", "nahiye": "not", "mera": "my", "meri": "my", "mere": "my",
    "majha": "my", "maza": "my", "mazha": "my", "majhi": "my", "mazi": "my", "mujhe": "me", "mala": "me",
    "paise": "money", "paisa": "money", "rupaye": "rupees", "ajun": "yet", "ajoon": "still", "abhi": "now",
    "kab": "when", "kadhi": "when", "kyu": "why", "kyun": "why", "galat": "wrong", "chukicha": "wrong",
    "chukiche": "wrong", "kharab": "defective", "bekaar": "useless", "ghatiya": "poor quality", "tuta": "broken",
    "toota": "broken", "tuti": "broken", "tutleli": "broken", "tutla": "broken", "wapas": "back", "parat": "back",
    "bhej": "send", "bheja": "sent", "bhej diya": "sent", "hafte": "weeks", "hafta": "week", "din": "days",
    "divas": "days", "mahine": "months", "lekin": "but", "magar": "but", "pan": "but", "aur": "and", "ani": "and",
    "aani": "and", "koi": "anyone", "koni": "anyone", "kuni": "anyone", "jawab": "reply", "uttar": "reply",
    "shikayat": "complaint", "takrar": "complaint", "samadhan": "solution", "mistri": "technician",
    "garam": "hot", "thandi": "cold", "thanda": "cold", "hawa": "air", "pani": "water", "paani": "water",
    "khup": "very", "bahut": "very", "bohot": "very", "jaldi": "quickly", "lavkar": "quickly", "chalu": "on",
    "dikha": "shows", "maange": "demanded", "magitle": "demanded", "chahiye": "needed", "pahije": "needed",
    "zala": "happened", "zali": "happened", "jhala": "happened", "hua": "happened", "hui": "happened",
    "aaya": "came", "aala": "came", "aali": "came", "mila": "received", "milala": "received", "kela": "did",
    "kiya": "did", "sarkha": "repeatedly", "badlaycha": "to change", "badalna": "to change", "nikla": "turned out",
}


@dataclass
class NormalizedText:
    original: str
    clean: str
    gloss: str
    corrections: list[dict] = field(default_factory=list)


def _basic_clean(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "")
    text = _ZERO_WIDTH.sub("", text)
    text = _ELONGATION.sub(r"\1\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _fix_token(word: str, protected: set[str]) -> tuple[str, str | None]:
    low = word.lower()
    if low in SLANG:
        return SLANG[low], "slang"
    if len(low) < 4 or low in protected or low in DOMAIN_VOCAB:
        return word, None
    match = difflib.get_close_matches(low, DOMAIN_VOCAB, n=1, cutoff=0.82)
    # only fix genuine typos: keep inflected forms ("responding" is not a typo of
    # "respond") and require the same first letter, which typos rarely change
    if match and not (low.startswith(match[0]) or match[0].startswith(low)) and match[0][0] == low[0]:
        return match[0], "spelling"
    return word, None


def normalize(text: str) -> NormalizedText:
    from .language import HI_ROMAN, MR_ROMAN, SHARED_ROMAN  # avoid circular import at module load

    protected = HI_ROMAN | MR_ROMAN | SHARED_ROMAN | set(GLOSS_WORDS)
    clean = _basic_clean(text)
    corrections: list[dict] = []

    def repl(m: re.Match) -> str:
        word = m.group(0)
        fixed, kind = _fix_token(word, protected)
        if kind:
            corrections.append({"from": word, "to": fixed, "type": kind})
        return fixed

    clean = _LATIN_WORD.sub(repl, clean)

    gloss = clean.lower()
    for pattern, rep in GLOSS_PHRASES:
        gloss = re.sub(pattern, rep, gloss)
    gloss = _LATIN_WORD.sub(lambda m: GLOSS_WORDS.get(m.group(0), m.group(0)), gloss)

    return NormalizedText(original=text, clean=clean, gloss=gloss, corrections=corrections)
