"""
Arabic Inverse Text Normalization (ITN).

Converts spoken-form Arabic text to written form:
  "ألفين وثلاثة وعشرين" → "2023"
  "خمسمائة وثلاثة وعشرين" → "523"
  "الثالث من مايو" → "3 مايو"
  "نصف مليون" → "500000"

Production transcripts need ITN for readability and search-term matching
(users search "2023", not "ألفين وثلاثة وعشرين").
"""

import logging
import re
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ── Arabic number words → digits ──────────────────────────────────────────

_UNITS = {
    "صفر": 0, "واحد": 1, "واحدة": 1, "إثنان": 2, "اثنان": 2,
    "إثنين": 2, "اثنين": 2, "ثلاثة": 3, "ثلاث": 3, "أربعة": 4,
    "أربع": 4, "خمسة": 5, "خمس": 5, "ستة": 6, "ست": 6,
    "سبعة": 7, "سبع": 7, "ثمانية": 8, "ثمان": 8, "تسعة": 9, "تسع": 9,
}

_TENS = {
    "عشرة": 10, "عشر": 10,
    "عشرين": 20, "ثلاثين": 30, "أربعين": 40,
    "خمسين": 50, "ستين": 60,
    "سبعين": 70, "ثمانين": 80, "تسعين": 90,
}

# Compound hundreds: "ثلاثمائة" = 300 (unit+مائة merged)
_COMPOUND_HUNDREDS = {
    "مئتان": 200, "مئتين": 200,
    "ثلاثمائة": 300, "ثلاثمئة": 300,
    "أربعمائة": 400, "أربعمئة": 400,
    "خمسمائة": 500, "خمسمئة": 500,
    "ستمائة": 600, "ستمئة": 600,
    "سبعمائة": 700, "سبعمئة": 700,
    "ثمانمائة": 800, "ثمانمئة": 800,
    "تسعمائة": 900, "تسعمئة": 900,
}

_HUNDRED = {"مائة": 100, "مئة": 100}

# Scale words (multiply the preceding number)
_SCALES = {
    "ألف": 1000, "ألفا": 1000, "آلاف": 1000,
    "مليون": 1_000_000, "مليونا": 1_000_000, "ملايين": 1_000_000,
    "مليار": 1_000_000_000, "مليارات": 1_000_000_000,
}

# Dual forms (special: "ألفين" = 2000, "مليونين" = 2M)
_DUALS = {
    "ألفين": 2000,
    "مليونين": 2_000_000,
    "مليارين": 2_000_000_000,
}

# Ordinal patterns
_ORDINALS = {
    "الأول": 1, "الأولى": 1, "الثاني": 2, "الثانية": 2,
    "الثالث": 3, "الثالثة": 3, "الرابع": 4, "الرابعة": 4,
    "الخامس": 5, "الخامسة": 5, "السادس": 6, "السادسة": 6,
    "السابع": 7, "السابعة": 7, "الثامن": 8, "الثامنة": 8,
    "التاسع": 9, "التاسعة": 9, "العاشر": 10, "العاشرة": 10,
}

# Fractions
_FRACTIONS = {
    "نصف": 0.5, "نصفا": 0.5,
    "ربع": 0.25, "ربعا": 0.25,
    "ثلث": 1 / 3, "ثلثا": 1 / 3,
    "ثلاثة أرباع": 0.75,
    "ثلاثة أثلاث": 1.0,  # effectively whole, but grammatically plural
}

# Date/month patterns
_MONTHS = {
    "يناير": "1", "فبراير": "2", "مارس": "3", "أبريل": "4",
    "مايو": "5", "يونيو": "6", "يوليو": "7", "أغسطس": "8",
    "سبتمبر": "9", "أكتوبر": "10", "نوفمبر": "11", "ديسمبر": "12",
    "محرم": "1", "صفر": "2", "ربيع الأول": "3", "ربيع الآخر": "4",
    "جمادى الأولى": "5", "جمادى الآخرة": "6", "رجب": "7",
    "شعبان": "8", "رمضان": "9", "شوال": "10",
    "ذو القعدة": "11", "ذو الحجة": "12",
}

# ── All number words for regex building ────────────────────────────────────
_ALL_NUMBER_WORDS: Dict[str, int | float] = {}
_ALL_NUMBER_WORDS.update(_UNITS)
_ALL_NUMBER_WORDS.update(_TENS)
_ALL_NUMBER_WORDS.update(_COMPOUND_HUNDREDS)
_ALL_NUMBER_WORDS.update(_HUNDRED)
_ALL_NUMBER_WORDS.update(_DUALS)
_ALL_NUMBER_WORDS.update(_SCALES)
_ALL_NUMBER_WORDS.update(_FRACTIONS)


def apply_itn(text: str) -> str:
    """
    Apply Inverse Text Normalization to Arabic text.

    Converts spoken-form numbers, dates, and ordinals to written form.

    Parameters
    ----------
    text : str
        Arabic text with spoken-form numbers.

    Returns
    -------
    str
        Text with numbers in written (digit) form.
    """
    if not text or not text.strip():
        return text

    # Try NeMo ITN first (production quality)
    result = _nemo_itn(text)
    if result is not None:
        return result

    # Fallback to rule-based ITN
    return _rule_based_itn(text)


def _nemo_itn(text: str) -> Optional[str]:
    """Try NeMo text processing for ITN (best quality, requires nemo_text_processing)."""
    try:
        from nemo_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer
        normalizer = InverseNormalizer(lang="ar")
        return normalizer.normalize(text)
    except ImportError:
        return None
    except Exception as exc:
        logger.debug("NeMo ITN failed: %s", exc)
        return None


def _rule_based_itn(text: str) -> str:
    """Rule-based Arabic ITN — handles common patterns."""

    # ── Compound number phrases → digits ──────────────────────────────
    text = _replace_number_phrases(text)

    # ── Fractions: "نصف مليون" → "500000" ───────────────────────────
    text = _replace_fractions(text)

    # ── Ordinals: "الثالث من مايو" → "3 مايو" ──────────────────────
    for word, num in _ORDINALS.items():
        text = re.sub(rf'\b{re.escape(word)}\b', str(num), text)

    # ── Standalone number words ────────────────────────────────────────
    for word, num in _UNITS.items():
        text = re.sub(rf'\b{re.escape(word)}\b', _format_number(num), text)
    for word, num in _TENS.items():
        text = re.sub(rf'\b{re.escape(word)}\b', _format_number(num), text)
    for word, num in {**_COMPOUND_HUNDREDS, **_HUNDRED}.items():
        text = re.sub(rf'\b{re.escape(word)}\b', _format_number(num), text)
    for word, num in _DUALS.items():
        text = re.sub(rf'\b{re.escape(word)}\b', _format_number(num), text)

    # ── Month names ───────────────────────────────────────────────────
    for month, num in _MONTHS.items():
        text = re.sub(rf'\b{re.escape(month)}\b', num, text)

    # ── Compound: "و" between digits → concatenate ───────────────────
    text = re.sub(r'(\d+)\s*و\s*(\d+)', r'\1\2', text)

    return text


def _format_number(n: int | float) -> str:
    """Format a number: integers as ints, floats with minimal decimals."""
    if isinstance(n, float) and n != int(n):
        # Format fractions nicely: 0.5 → "0.5", 0.25 → "0.25"
        return f"{n:.4g}"
    return str(int(n))


# ── Recursive-descent number parser ───────────────────────────────────────


def _words_to_int(tokens: List[str]) -> Optional[int]:
    """
    Parse a sequence of Arabic number words into an integer.

    Uses a bucket approach: group tokens into (thousands, hundreds, tens, units),
    then compute as (thousands × 1000) + hundreds + tens + units.

    This correctly handles:
    - "خمسمائة وثلاثة وعشرين" → 523 (not 503)
    - "ألفين وثلاثة وعشرين" → 2023
    - "ثلاثمائة وسبعة وستين" → 367

    Returns None if tokens don't form a valid number phrase.
    """
    if not tokens:
        return None

    # Step 1: resolve each token to its numeric value
    resolved: List[Tuple[str, int]] = []
    for tok in tokens:
        if tok in _COMPOUND_HUNDREDS:
            resolved.append((tok, _COMPOUND_HUNDREDS[tok]))
        elif tok in _DUALS:
            resolved.append((tok, _DUALS[tok]))
        elif tok in _UNITS:
            resolved.append((tok, _UNITS[tok]))
        elif tok in _TENS:
            resolved.append((tok, _TENS[tok]))
        elif tok in _HUNDRED:
            resolved.append((tok, _HUNDRED[tok]))
        elif tok in _SCALES:
            resolved.append((tok, _SCALES[tok]))
        else:
            return None  # not a number word

    # Step 2: walk through resolved tokens and accumulate into buckets
    # The key insight: Arabic numbers are read as
    #   [multiplier]? scale [و hundreds] [و tens [و units]]
    # e.g. "ألفين وثلاثمائة وسبعة وستين" = 2×1000 + 300 + 7 + 60

    total = 0
    i = 0
    n = len(resolved)

    while i < n:
        word, val = resolved[i]

        # Scale word (ألف, مليون, مليار) — multiply the preceding accumulator
        if val >= 1000 and word not in _DUALS:
            # Look back: is there a preceding unit/number that modifies this scale?
            # e.g. "ثلاثة آلاف" = 3 × 1000
            # If no preceding number, default multiplier is 1
            multiplier = 1
            total += multiplier * val
            i += 1
            continue

        # Dual form (ألفين = 2×1000, مليونين = 2×M)
        if word in _DUALS:
            total += val
            i += 1
            continue

        # Compound hundred (خمسمائة = 500) — already resolved
        if word in _COMPOUND_HUNDREDS:
            total += val
            i += 1
            continue

        # Plain hundred (مائة/مئة) — may be preceded by a unit multiplier
        if word in _HUNDRED:
            # Check if previous token is a unit (1-9) that multiplies مائة
            # e.g. "ثلاث مائة" = 300
            # But we already handle compound hundreds above, so this is the
            # standalone case. Default multiplier is 1.
            total += 100
            i += 1
            continue

        # Tens word (عشرين, ثلاثين, etc.)
        if word in _TENS:
            total += val
            i += 1
            continue

        # Units word (واحد, اثنين, ثلاثة, etc.)
        if word in _UNITS:
            # Check if next token is a scale word (e.g. "ثلاثة آلاف")
            if i + 1 < n:
                next_word, next_val = resolved[i + 1]
                if next_val >= 1000 and next_word not in _DUALS:
                    # This unit is a multiplier for the scale
                    total += val * next_val
                    i += 2  # skip both unit and scale
                    continue
                if next_word in _HUNDRED:
                    # "ثلاث مائة" = 300
                    total += val * 100
                    i += 2
                    continue
            # Standalone unit
            total += val
            i += 1
            continue

        # Fallback
        i += 1

    return total if total > 0 else None


def _replace_number_phrases(text: str) -> str:
    """
    Replace Arabic number phrases (compound numbers) with digits.

    Uses the recursive-descent parser _words_to_int for correctness.
    Handles patterns like:
    - "ألفين وثلاثة وعشرين" → "2023"
    - "خمسمائة وثلاثة وعشرين" → "523"
    - "ثلاثمائة وسبعة وستين" → "367"
    """
    # Build regex from all number words (longest first to avoid partial matches)
    number_pattern = "|".join(
        re.escape(w) for w in sorted(_ALL_NUMBER_WORDS, key=len, reverse=True)
    )

    # Match sequences of number words connected by "و" or spaces
    # At least 2 number words in sequence
    pattern = rf'(?:(?:{number_pattern})(?:\s*و\s*|\s+))+(?:{number_pattern})'

    def _eval_phrase(match):
        phrase = match.group(0)
        # Split on و (Arabic conjunction) or spaces
        tokens = re.split(r'\s*و\s*|\s+', phrase)
        tokens = [t.strip() for t in tokens if t.strip()]

        result = _words_to_int(tokens)
        if result is not None:
            return str(result)
        return phrase  # couldn't parse — leave unchanged

    return re.sub(pattern, _eval_phrase, text)


def _replace_fractions(text: str) -> str:
    """
    Replace fraction + scale patterns: "نصف مليون" → "500000".
    """
    for frac_word, frac_val in sorted(_FRACTIONS.items(), key=lambda x: -len(x[0])):
        for scale_word, scale_val in _SCALES.items():
            pattern = rf'\b{re.escape(frac_word)}\s+{re.escape(scale_word)}\b'
            result_val = frac_val * scale_val
            result_str = _format_number(result_val)
            text = re.sub(pattern, result_str, text)
    return text
