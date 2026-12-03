"""Text cleaning, filtering and PII scrubbing for Marathi / Hindi / English corpora.

Every function here is pure and unit-testable; `prepare.py` composes them into a pipeline
and records how many documents each stage removes (written to the data card).
"""
from __future__ import annotations

import re
import unicodedata

DEVANAGARI = re.compile(r"[ऀ-ॿ]")
LATIN = re.compile(r"[A-Za-z]")
LETTER = re.compile(r"[ऀ-ॿA-Za-z]")

# Characters that are common in Marathi but rare in Hindi, and vice versa. Used by the
# lightweight language-ID heuristic below (good enough to route Wikipedia-style text;
# swap in fastText lid.176 / IndicLID for noisy web crawls).
MARATHI_MARKERS = re.compile(r"[ळ]|\b(आहे|आणि|नाही|होते|केले|त्यांच्या|मध्ये)\b")
HINDI_MARKERS = re.compile(r"\b(है|और|नहीं|था|किया|उनके|में|के लिए)\b")

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE = re.compile(r"(?<!\d)(?:\+?91[\s-]?)?[6-9]\d{9}(?!\d)")
URL = re.compile(r"https?://\S+|www\.\S+")
AADHAAR = re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)")
MULTISPACE = re.compile(r"[ \t ​]+")
MULTINEWLINE = re.compile(r"\n{3,}")
CONTROL = re.compile(r"[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]")


def normalize(text: str) -> str:
    """Unicode NFC (merges decomposed nukta/matra sequences), strip control chars,
    collapse whitespace. ZWJ/ZWNJ are kept: they change rendering of Devanagari conjuncts."""
    text = unicodedata.normalize("NFC", text)
    text = CONTROL.sub("", text)
    text = MULTISPACE.sub(" ", text)
    text = MULTINEWLINE.sub("\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def scrub_pii(text: str) -> tuple[str, int]:
    """Replace emails, Indian phone numbers, Aadhaar-like numbers and URLs with tags."""
    n = 0
    for pattern, tag in ((EMAIL, "<EMAIL>"), (PHONE, "<PHONE>"), (AADHAAR, "<ID>"), (URL, "<URL>")):
        text, k = pattern.subn(tag, text)
        n += k
    return text, n


def script_stats(text: str) -> dict:
    letters = len(LETTER.findall(text)) or 1
    return {
        "devanagari_ratio": len(DEVANAGARI.findall(text)) / letters,
        "latin_ratio": len(LATIN.findall(text)) / letters,
    }


def guess_language(text: str) -> str:
    """Return 'mr', 'hi', 'en' or 'unk' from script ratio + function-word markers."""
    s = script_stats(text)
    if s["latin_ratio"] > 0.8:
        return "en"
    if s["devanagari_ratio"] < 0.6:
        return "unk"
    mr, hi = len(MARATHI_MARKERS.findall(text)), len(HINDI_MARKERS.findall(text))
    if mr == hi == 0:
        return "unk"
    return "mr" if mr >= hi else "hi"


def quality_ok(text: str, min_chars: int = 200, max_symbol_ratio: float = 0.3,
               max_dup_line_ratio: float = 0.3) -> tuple[bool, str]:
    """Gopher/C4-style heuristics. Returns (keep, reason_if_dropped)."""
    if len(text) < min_chars:
        return False, "too_short"
    letters = len(LETTER.findall(text))
    non_space = len(re.sub(r"\s", "", text)) or 1
    if 1 - letters / non_space > max_symbol_ratio:
        return False, "symbol_heavy"
    lines = [l for l in text.split("\n") if l.strip()]
    if lines and 1 - len(set(lines)) / len(lines) > max_dup_line_ratio:
        return False, "repetitive_lines"
    words = text.split()
    if words and sum(len(w) for w in words) / len(words) > 25:
        return False, "no_word_boundaries"
    return True, ""
