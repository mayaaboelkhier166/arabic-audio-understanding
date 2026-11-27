"""Lightweight transcript quality helpers.

These guards are intentionally dependency-free.  They sit between ASR and
summarization to stop repeated decoder loops from becoming confident-looking
summaries.
"""

from __future__ import annotations

import re
from collections import Counter

from src.utils.arabic_text_utils import remove_diacritics


_AR_RE = re.compile(r"[\u0600-\u06FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")
_TOKEN_RE = re.compile(r"[\w\u0600-\u06FF]+", re.UNICODE)


def detect_script_language(text: str) -> str:
    """Return ``ar``, ``en``, ``mixed``, or ``unknown`` from character script."""
    ar = len(_AR_RE.findall(text or ""))
    latin = len(_LATIN_RE.findall(text or ""))
    total = ar + latin
    if total == 0:
        return "unknown"
    if ar / total >= 0.7:
        return "ar"
    if latin / total >= 0.7:
        return "en"
    return "mixed"


def _normalized_token(token: str) -> str:
    token = remove_diacritics(token or "").lower()
    return re.sub(r"[^\w\u0600-\u06FF]+", "", token, flags=re.UNICODE)


def _is_noise_token(token: str) -> bool:
    normalized = _normalized_token(token)
    if len(normalized) < 6:
        return False

    counts = Counter(normalized)
    most_common = counts.most_common(1)[0][1]
    diversity = len(counts) / len(normalized)

    # Decoder laughter / stuck loops: "هههههه", "ككهههههو", "تناتناتنا".
    if most_common / len(normalized) >= 0.58:
        return True
    if len(normalized) >= 10 and diversity <= 0.28:
        return True
    return False


def clean_asr_repetition_noise(text: str) -> str:
    """Remove common ASR repetition loops while preserving normal content."""
    if not text:
        return ""

    text = remove_diacritics(text)
    text = re.sub(r"https?://\S+", " ", text)

    # Character-level pre-pass \u2014 kills the worst Whisper hallucinations
    # ("\u0647\u064F\u0647\u064F\u0647\u064F\u0647\u064F\u0647\u064F\u0647\u064F\u0647\u064F..." or "\u0647\u0647\u0647\u0647\u0647\u0647\u0647..." for hundreds of chars in a single
    # token) before tokenization can confuse the word-level pass below.
    # Collapses any single character repeated 6+ times in a row down to 3.
    text = re.sub(r"(.)\1{5,}", r"\1\1\1", text)
    # Collapses repeated 2-char digraphs ("\u062A\u0646\u0627\u062A\u0646\u0627\u062A\u0646\u0627..." \u2192 "\u062A\u0646\u0627\u062A\u0646\u0627\u062A\u0646\u0627" capped).
    text = re.sub(r"(..)\1{3,}", r"\1\1\1", text)
    # Collapses repeated 3-char trigrams (".\u062A\u0633\u0627\u0639\u062F\u062A\u0646\u0627.\u062A\u0633\u0627\u0639\u062F\u062A\u0646\u0627..." style).
    text = re.sub(r"(...)\1{2,}", r"\1\1", text)

    text = re.sub(r"([.!?\u061F\u060C,;:])", r" \1 ", text)

    raw_tokens = text.split()
    cleaned: list[str] = []
    prev_norm = ""
    run_count = 0

    for token in raw_tokens:
        norm = _normalized_token(token)
        if not norm:
            cleaned.append(token)
            prev_norm = ""
            run_count = 0
            continue

        if _is_noise_token(norm):
            continue

        if norm == prev_norm:
            run_count += 1
            # Keep at most two repeats; beyond that it is usually decoder loop.
            if run_count > 2:
                continue
        else:
            prev_norm = norm
            run_count = 1

        cleaned.append(token)

    text = " ".join(cleaned)
    text = re.sub(r"\s+([.!?\u061F\u060C,;:])", r"\1", text)
    text = re.sub(r"([.!?\u061F]){2,}", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_repetitive_or_low_information(text: str) -> bool:
    """Heuristic quality gate for ASR transcripts and generated summaries."""
    text = (text or "").strip()
    if not text:
        return True

    tokens = [_normalized_token(t) for t in _TOKEN_RE.findall(text)]
    tokens = [t for t in tokens if t]
    if len(tokens) < 5:
        return True

    if any(_is_noise_token(t) for t in tokens):
        return True

    unique_ratio = len(set(tokens)) / len(tokens)
    if len(tokens) >= 12 and unique_ratio < 0.35:
        return True

    chars = [ch.lower() for ch in remove_diacritics(text) if ch.isalnum()]
    if len(chars) >= 24:
        counts = Counter(chars)
        if counts.most_common(1)[0][1] / len(chars) >= 0.45:
            return True

    return False
