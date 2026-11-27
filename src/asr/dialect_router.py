"""
Dialect-aware ASR routing.

Classifies Arabic audio dialect (MSA, Egyptian, Levantine, Gulf, Maghrebi)
and routes to the best Whisper variant.  For MSA, the default model is used.
For dialectal Arabic, dialect-specific models can improve WER by 5-15 points.
"""

import logging
import os
from typing import Optional

logger = logging.getLogger(__name__)

# Dialect → recommended Whisper model mapping
DIALECT_MODELS = {
    "msa": None,  # use default (Whisper Large v3 or Small AR)
    "egyptian": "MohamedRashad/whisper-small-arabic",
    "levantine": None,  # fallback to default
    "gulf": None,  # fallback to default
    "maghrebi": None,  # fallback to default
}

# Simple dialect keyword heuristics (for text-based pre-routing)
_DIALECT_KEYWORDS = {
    "egyptian": ["عشان", "ليه", "إيه", "ده", "دي", "بتاع", "أهو", "كده", "يا باشا"],
    "levantine": ["شو", "ليش", "هيك", "هلق", "مشان", "يلا", "زلمي"],
    "gulf": ["شلون", "ليش", "زين", "مو", "عاد", "يبه", "حبيبي"],
    "maghrebi": ["واش", "بلا", "ديال", "هاد", "هادي", "كيداير"],
}


def detect_dialect_from_text(text: str) -> str:
    """
    Detect Arabic dialect from text using keyword heuristics.

    This is a lightweight approach — a proper dialect classifier would use
    a fine-tuned model, but keywords cover the most common cases.

    Parameters
    ----------
    text : str
        Arabic text (e.g., from a short ASR preview pass).

    Returns
    -------
    str
        Dialect label: "msa", "egyptian", "levantine", "gulf", "maghrebi".
    """
    if not text or not text.strip():
        return "msa"

    text_lower = text.strip()
    scores = {}
    for dialect, keywords in _DIALECT_KEYWORDS.items():
        score = sum(1 for kw in keywords if kw in text_lower)
        if score > 0:
            scores[dialect] = score

    if not scores:
        return "msa"

    best = max(scores, key=scores.get)
    # Require at least 2 keyword hits to avoid false positives
    if scores[best] < 2:
        return "msa"

    logger.info("Detected dialect: %s (score=%d)", best, scores[best])
    return best


def route_model_by_dialect(
    text: str,
    default_model: str = "",
) -> str:
    """
    Route to the best ASR model based on detected dialect.

    Parameters
    ----------
    text : str
        Arabic text (from a preview transcription or metadata).
    default_model : str
        Default model ID to use for MSA.

    Returns
    -------
    str
        Model ID to use for full transcription.
    """
    dialect = detect_dialect_from_text(text)
    model = DIALECT_MODELS.get(dialect)

    if model is None:
        return default_model

    logger.info("Routing to dialect-specific model: %s (dialect=%s)", model, dialect)
    return model


def detect_dialect_from_audio(
    audio_path: str,
    preview_seconds: float = 5.0,
) -> str:
    """
    Detect dialect by running a quick preview transcription and classifying.

    Parameters
    ----------
    audio_path : str
        Path to audio file.
    preview_seconds : float
        Seconds of audio to transcribe for dialect detection.

    Returns
    -------
    str
        Dialect label.
    """
    try:
        from src.asr.transcriber import Transcriber
        transcriber = Transcriber()
        # Quick preview transcription
        text = transcriber.transcribe_file(
            audio_path,
            max_duration=preview_seconds,
        )
        if hasattr(text, 'text'):
            text = text.text
        return detect_dialect_from_text(str(text))
    except Exception as exc:
        logger.warning("Dialect detection from audio failed: %s. Defaulting to MSA.", exc)
        return "msa"
