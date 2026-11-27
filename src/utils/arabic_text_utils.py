"""
Arabic text normalisation utilities.

Covers common pre- and post-processing steps needed before feeding
Arabic text to NLP models: diacritics removal, letter normalisation,
tatweel stripping, and general cleanup.
"""

import logging
import re
import string
import unicodedata

logger = logging.getLogger(__name__)

# ── Unicode ranges for Arabic diacritics (tashkeel) ──────────────────────────
_ARABIC_DIACRITICS = re.compile(
    "["
    "\u0610-\u061A"  # Arabic signs
    "\u064B-\u065F"  # Arabic fathatan → hamza below
    "\u0670"         # Superscript alef
    "\u06D6-\u06DC"  # Quranic annotations
    "\u06DF-\u06E4"
    "\u06E7\u06E8"
    "\u06EA-\u06ED"
    "]"
)

# ── Tatweel (kashida) ────────────────────────────────────────────────────────
_TATWEEL = "\u0640"

# ── Alef variants → bare Alef (\u0627) ───────────────────────────────────────
_ALEF_VARIANTS = re.compile("[\u0622\u0623\u0625\u0671]")  # آ أ إ ٱ
_ALEF = "\u0627"

# ── Final / Isolated Yaa variants → Yaa (\u064A) ─────────────────────────────
_YAA_VARIANT = "\u0649"  # Alef Maksura ى
_YAA = "\u064A"          # ي

# ── Taa Marbuta → Haa ────────────────────────────────────────────────────────
_TAA_MARBUTA = "\u0629"  # ة
_HAA = "\u0647"           # ه

# ── Extra whitespace ─────────────────────────────────────────────────────────
_MULTI_SPACE = re.compile(r"\s+")

# Common punctuation (ASCII + Arabic typography variants)
_PUNCTUATION_CHARS = (
    string.punctuation
    + "«»“”‘’`´…،؛؟ـ"
    + "٫٬٪"
)
_PUNCT_TRANSLATION = str.maketrans({ch: " " for ch in _PUNCTUATION_CHARS})

# Arabic-Indic + Eastern Arabic-Indic digits -> ASCII digits
_DIGIT_TRANSLATION = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
    "01234567890123456789",
)


def remove_diacritics(text: str) -> str:
    """Remove all Arabic diacritical marks (tashkeel) from *text*."""
    return _ARABIC_DIACRITICS.sub("", text)


def normalize_alef(text: str) -> str:
    """Normalise Alef variants (آ أ إ ٱ) → bare Alef (ا)."""
    return _ALEF_VARIANTS.sub(_ALEF, text)


def normalize_yaa(text: str) -> str:
    """Normalise Alef Maksura (ى) → Yaa (ي)."""
    return text.replace(_YAA_VARIANT, _YAA)


def normalize_taa_marbuta(text: str) -> str:
    """Normalise Taa Marbuta (ة) → Haa (ه)."""
    return text.replace(_TAA_MARBUTA, _HAA)


def remove_tatweel(text: str) -> str:
    """Remove tatweel / kashida (ـ) stretching characters."""
    return text.replace(_TATWEEL, "")


def remove_non_arabic(text: str, keep_numbers: bool = True) -> str:
    """
    Remove characters that are not Arabic letters, whitespace,
    or (optionally) ASCII / Arabic-Indic digits.
    """
    if keep_numbers:
        pattern = re.compile(r"[^\u0600-\u06FF\s0-9\u0660-\u0669]")
    else:
        pattern = re.compile(r"[^\u0600-\u06FF\s]")
    return pattern.sub("", text)


def remove_punctuation(text: str) -> str:
    """Replace punctuation with spaces to stabilize token-based WER."""
    return text.translate(_PUNCT_TRANSLATION)


def normalize_digits(text: str) -> str:
    """Normalize Arabic-Indic and Eastern Arabic digits to ASCII."""
    return text.translate(_DIGIT_TRANSLATION)


def normalize_arabic(
    text: str,
    remove_diacritics_flag: bool = True,
    normalize_alef_flag: bool = True,
    normalize_yaa_flag: bool = True,
    normalize_taa_flag: bool = False,
    remove_tatweel_flag: bool = True,
    remove_punctuation_flag: bool = False,
    normalize_digits_flag: bool = False,
    strip_extra_whitespace: bool = True,
) -> str:
    """
    Apply a configurable chain of Arabic text normalisation steps.

    Parameters
    ----------
    text : str
        Raw Arabic text.
    remove_diacritics_flag : bool
        Remove tashkeel.
    normalize_alef_flag : bool
        Normalise Alef variants.
    normalize_yaa_flag : bool
        Normalise Alef Maksura to Yaa.
    normalize_taa_flag : bool
        Normalise Taa Marbuta to Haa (disabled by default as it can
        change meaning).
    remove_tatweel_flag : bool
        Strip kashida / tatweel.
    remove_punctuation_flag : bool
        Replace punctuation with spaces.
    normalize_digits_flag : bool
        Convert Arabic-Indic digits to ASCII digits.
    strip_extra_whitespace : bool
        Collapse multiple spaces into one and strip leading/trailing.

    Returns
    -------
    str
        Normalised text.
    """
    if remove_diacritics_flag:
        text = remove_diacritics(text)
    if normalize_alef_flag:
        text = normalize_alef(text)
    if normalize_yaa_flag:
        text = normalize_yaa(text)
    if normalize_taa_flag:
        text = normalize_taa_marbuta(text)
    if remove_tatweel_flag:
        text = remove_tatweel(text)
    if remove_punctuation_flag:
        text = remove_punctuation(text)
    if normalize_digits_flag:
        text = normalize_digits(text)
    if strip_extra_whitespace:
        text = _MULTI_SPACE.sub(" ", text).strip()

    return text


def normalize_arabic_for_wer(text: str) -> str:
    """
    Aggressive normalization suitable for ASR WER reporting.

    This keeps lexical content while reducing orthographic noise
    (diacritics, punctuation variants, digit forms, extra spaces).
    """
    return normalize_arabic(
        text,
        remove_diacritics_flag=True,
        normalize_alef_flag=True,
        normalize_yaa_flag=True,
        normalize_taa_flag=False,
        remove_tatweel_flag=True,
        remove_punctuation_flag=True,
        normalize_digits_flag=True,
        strip_extra_whitespace=True,
    )
