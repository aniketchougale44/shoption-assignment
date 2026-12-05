"""Language identification tuned for Indian customer-support text.

Off-the-shelf detectors (langdetect, fastText-lid) struggle with exactly the
cases that matter here:
  * Hindi vs. Marathi - both are written in Devanagari and share vocabulary.
  * Romanized Hindi / Marathi ("paise kat gaye", "ajun aala nahi").
  * Code-mixing inside one sentence ("Installation अजून झालेलं नाही").

So we use a transparent, three-layer approach:
  1. Unicode script analysis per token (12 Indic scripts + Latin + Arabic).
  2. Discriminative function-word markers to separate Hindi from Marathi,
     in both Devanagari and romanized form.
  3. Token composition -> code-mix detection with a per-language breakdown.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# --------------------------------------------------------------------------- #
# Unicode script ranges
# --------------------------------------------------------------------------- #
SCRIPT_RANGES: list[tuple[str, int, int]] = [
    ("Devanagari", 0x0900, 0x097F),
    ("Bengali", 0x0980, 0x09FF),
    ("Gurmukhi", 0x0A00, 0x0A7F),
    ("Gujarati", 0x0A80, 0x0AFF),
    ("Odia", 0x0B00, 0x0B7F),
    ("Tamil", 0x0B80, 0x0BFF),
    ("Telugu", 0x0C00, 0x0C7F),
    ("Kannada", 0x0C80, 0x0CFF),
    ("Malayalam", 0x0D00, 0x0D7F),
    ("Arabic", 0x0600, 0x06FF),
]

# script -> (iso code, language name) for scripts that map to one language
SCRIPT_LANGUAGE = {
    "Bengali": ("bn", "Bengali"),
    "Gurmukhi": ("pa", "Punjabi"),
    "Gujarati": ("gu", "Gujarati"),
    "Odia": ("or", "Odia"),
    "Tamil": ("ta", "Tamil"),
    "Telugu": ("te", "Telugu"),
    "Kannada": ("kn", "Kannada"),
    "Malayalam": ("ml", "Malayalam"),
    "Arabic": ("ur", "Urdu"),
}

LANGUAGE_NAMES = {
    "en": "English", "hi": "Hindi", "mr": "Marathi",
    **{code: name for code, name in SCRIPT_LANGUAGE.values()},
}

# --------------------------------------------------------------------------- #
# Discriminative markers (function words / verb endings)
# --------------------------------------------------------------------------- #
HI_DEVANAGARI = {
    "है", "हैं", "था", "थी", "थे", "नहीं", "नही", "मेरा", "मेरी", "मेरे", "मुझे", "मैं", "मैंने", "अभी", "तक",
    "हुआ", "हुई", "हुए", "का", "की", "के", "में", "और", "लेकिन", "क्या", "रहा", "रही", "रहे", "गया", "गई", "गए",
    "दिया", "किया", "कोई", "भी", "से", "को", "पर", "हो", "बहुत", "कब", "क्यों", "आया", "आई", "मिला", "मिली",
    "वाले", "हम", "आप", "कृपया", "ठीक", "बार", "दिन", "जाता", "करना", "चाहिए",
}
MR_DEVANAGARI = {
    "आहे", "आहेत", "नाही", "नाहीये", "नाहीत", "माझं", "माझा", "माझी", "माझे", "मला", "अजून", "झालं", "झाला",
    "झाली", "झाले", "झालेलं", "झालेली", "होत", "होतो", "होते", "होता", "केलं", "केला", "केली", "आणि", "पण", "काय",
    "आलं", "आला", "आली", "आलाच", "मिळालं", "मिळाला", "मिळाली", "करत", "देत", "येत", "तुम्ही", "आम्ही", "कोणी",
    "खूप", "सारखा", "चालू", "नीट", "कधी", "का", "आहोत", "दिलं", "पाहिजे", "होईल", "लवकर", "वेळा", "दिवस",
    "अजिबात", "काहीच", "तर", "सांगा", "झालेलं", "चुकीचं", "पडली", "माझ्या",
}
HI_ROMAN = {
    "hai", "hain", "nahin", "nhi", "mera", "meri", "mere", "mujhe", "maine", "abhi", "tak", "hua", "hui",
    "huwa", "kab", "kyu", "kyun", "kyon", "kya", "raha", "rahi", "rahe", "gaya", "gayi", "gaye", "diya", "kiya",
    "paisa", "wapas", "jaldi", "bhai", "yaar", "aur", "lekin", "magar", "koi", "bhi", "se", "ko", "ka",
    "ki", "ke", "mein", "hota", "karo", "kar", "bahut", "bohot", "bilkul", "bekaar", "ghatiya", "aaya",
    "aya", "mila", "nikla", "chahiye", "wale", "hu", "hoon", "ho", "baar", "din", "hafte", "uthate", "dikha",
    "maange", "laga", "kat", "abhitak", "jata", "ne", "bina", "kiye", "di", "karu", "kaise",
    "milega", "aayega", "wala", "wale", "bolte", "rahe",
}
MR_ROMAN = {
    "ahe", "aahe", "nahiye", "majha", "maza", "mazha", "majhi", "mazi", "maja", "mala", "ajun", "ajoon", "zala",
    "jhala", "zhala", "zali", "jhali", "zale", "zalela", "zaleli", "kadhi", "kela", "keli", "kele",
    "hota", "ani", "aani", "pan", "tumhi", "amhi", "kay", "kaay", "karun", "yeta", "aala", "aali",
    "milala", "milali", "khup", "sarkha", "chalu", "nit", "pahije", "lavkar", "divas", "koni", "kuni", "uchalat",
    "magitle", "badlaycha", "aahot", "karat", "tutleli", "tar", "uttar", "takrar", "kaple",
    "cha", "chi", "che", "chya", "madhe", "madhye", "milnar", "pochla", "parat", "basvayla", "dabla", "tari", "bolat",
    "neet", "anubhav", "kahi",
}
MR_SUFFIXES = (
    "च्या", "चा", "ची", "चे", "चं", "साठी", "मध्ये", "वरून", "पासून", "पेक्षा", "कडे", "कडून", "ाच",
    "लं", "ळं", "तंय", "णं", "नाहीये", "लेलं", "लेली", "णार", "ायचं", "ायचा",
)
# A few frequent Latin words that are *not* English but shared by both
# romanized Hindi and Marathi - they signal "romanized Indic" without voting.
SHARED_ROMAN = {"na", "ho", "nahi", "paise", "pe", "hota", "pani", "garam", "bekar", "lavkar"}

_TOKEN_RE = re.compile(r"[\wऀ-෿؀-ۿ]+", re.UNICODE)


@dataclass
class LanguageInfo:
    code: str                       # e.g. "hi", "mr", "en", "hi-en", "mr-en"
    name: str                       # e.g. "Hindi-English (code-mixed)"
    primary_language: str           # dominant base language code
    script: str                     # "Devanagari", "Latin", "Mixed (Devanagari + Latin)", ...
    is_code_mixed: bool
    confidence: float
    composition: dict[str, float] = field(default_factory=dict)  # language -> share of tokens

    def as_dict(self) -> dict:
        return {
            "code": self.code,
            "name": self.name,
            "primary_language": self.primary_language,
            "script": self.script,
            "is_code_mixed": self.is_code_mixed,
            "confidence": round(self.confidence, 3),
            "composition": {k: round(v, 3) for k, v in self.composition.items()},
        }


def _char_script(ch: str) -> str | None:
    cp = ord(ch)
    if ch.isascii():
        return "Latin" if ch.isalpha() else None
    for name, lo, hi in SCRIPT_RANGES:
        if lo <= cp <= hi:
            return name
    if ch.isalpha():
        return "Latin"  # accented Latin etc.
    return None


def _token_script(token: str) -> str | None:
    scripts = Counter(s for s in map(_char_script, token) if s)
    return scripts.most_common(1)[0][0] if scripts else None


def detect_language(text: str) -> LanguageInfo:
    tokens = _TOKEN_RE.findall(text or "")
    tokens = [t for t in tokens if not t.isdigit()]
    if not tokens:
        return LanguageInfo("und", "Undetermined", "und", "Unknown", False, 0.0, {})

    by_lang: Counter[str] = Counter()
    scripts_seen: Counter[str] = Counter()
    hi_votes = mr_votes = 0.0
    roman_hi = roman_mr = roman_shared = 0

    for tok in tokens:
        script = _token_script(tok)
        if script is None:
            continue
        scripts_seen[script] += 1
        low = tok.lower()
        if script == "Devanagari":
            by_lang["devanagari"] += 1
            if tok in MR_DEVANAGARI:
                mr_votes += 1
            if tok in HI_DEVANAGARI:
                hi_votes += 1
            # Marathi orthography & morphology. Marathi attaches case markers to the
            # noun (-च्या/-चा/-ची genitive, -साठी, -मध्ये, -वरून, -पेक्षा) where Hindi
            # writes separate words (का/की/के, के लिए, में ...), uses the letters ळ / ॲ
            # and neuter past endings in -लं / -ळं / -तंय.
            if any(ch in tok for ch in "ळॲ"):
                mr_votes += 1
            elif len(tok) > 3 and tok.endswith(MR_SUFFIXES):
                mr_votes += 0.75
        elif script == "Latin":
            if low in MR_ROMAN:
                roman_mr += 1
                by_lang["mr_roman"] += 1
            elif low in HI_ROMAN:
                roman_hi += 1
                by_lang["hi_roman"] += 1
            elif low in SHARED_ROMAN:
                roman_shared += 1
                by_lang["hi_roman"] += 1
            else:
                by_lang["en"] += 1
        else:
            code, _ = SCRIPT_LANGUAGE.get(script, ("other", "Other"))
            by_lang[code] += 1

    total = sum(by_lang.values()) or 1

    # Resolve Devanagari tokens to Hindi or Marathi
    deva_lang = "mr" if mr_votes > hi_votes else "hi"
    deva_conf = 0.55 if mr_votes == hi_votes else min(0.99, 0.6 + 0.1 * abs(mr_votes - hi_votes))
    # Resolve romanized Indic tokens
    roman_lang = "mr" if roman_mr > roman_hi else "hi"

    composition: Counter[str] = Counter()
    for key, n in by_lang.items():
        if key == "devanagari":
            composition[deva_lang] += n
        elif key in ("hi_roman", "mr_roman"):
            composition[roman_lang] += n
        else:
            composition[key] += n
    composition_share = {k: v / total for k, v in composition.most_common()}

    # Romanized Indic needs at least 2 marker hits (or 25% of tokens) to count -
    # otherwise English sentences with a stray "me"/"se" get mislabelled.
    roman_indic_hits = roman_hi + roman_mr + roman_shared
    only_latin = set(scripts_seen) <= {"Latin"}
    if only_latin and (roman_indic_hits < 2 or roman_indic_hits / total < 0.2):
        composition_share = {"en": 1.0}

    ranked = sorted(composition_share.items(), key=lambda kv: -kv[1])
    primary, primary_share = ranked[0]
    # English loanwords inside Indic text are the norm -> treat English as the
    # *secondary* language and name the base language as primary.
    indic_langs = [k for k, _ in ranked if k != "en"]
    if primary == "en" and indic_langs and composition_share.get(indic_langs[0], 0) >= 0.2:
        primary = indic_langs[0]

    secondary = [k for k, v in ranked if k != primary and v >= 0.12]
    is_mixed = bool(secondary)

    # Script label
    main_scripts = [s for s, n in scripts_seen.most_common() if n / max(1, sum(scripts_seen.values())) >= 0.15]
    script_label = main_scripts[0] if len(main_scripts) == 1 else "Mixed (" + " + ".join(main_scripts) + ")"

    if is_mixed:
        parts = [primary] + secondary[:1]
        code = "-".join(parts)
        name = "-".join(LANGUAGE_NAMES.get(p, p) for p in parts) + " (code-mixed)"
        if "Devanagari" not in scripts_seen and primary in ("hi", "mr"):
            name += ", romanized"
    else:
        code = primary
        name = LANGUAGE_NAMES.get(primary, primary)
        if primary in ("hi", "mr") and "Devanagari" not in scripts_seen:
            name += " (romanized)"

    if primary in ("hi", "mr") and "Devanagari" in scripts_seen:
        confidence = deva_conf * (0.7 + 0.3 * composition_share.get(primary, 0))
    elif primary in ("hi", "mr"):
        diff = abs(roman_mr - roman_hi)
        confidence = min(0.95, 0.55 + 0.1 * diff)
    else:
        confidence = max(0.5, min(0.99, primary_share))

    return LanguageInfo(
        code=code,
        name=name,
        primary_language=primary,
        script=script_label,
        is_code_mixed=is_mixed,
        confidence=confidence,
        composition=composition_share,
    )
