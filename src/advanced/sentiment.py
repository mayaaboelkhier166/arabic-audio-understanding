"""
Sentiment and Emotion Analysis Module.

Bilingual sentiment classifier:

- **Arabic** → ``CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment``
- **English** → ``distilbert-base-uncased-finetuned-sst-2-english``

Routing happens automatically based on the script of the input text
(``detect_script_language`` in ``src/utils/text_quality.py``).  Each
pipeline is lazy-loaded only when it's first needed for that language —
no wasted memory if you only ever process Arabic.

Falls back to a small keyword heuristic only when the relevant HF model
genuinely fails to load (network, disk, missing weights), and **logs
the actual exception** so silent regressions can't slip through.
"""

import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

from src.utils.text_quality import detect_script_language

logger = logging.getLogger(__name__)

# Production-grade Arabic + English sentiment defaults.  Override via env
# vars when you want to swap a checkpoint without touching code.
DEFAULT_AR_MODEL = os.getenv(
    "SENTIMENT_AR_MODEL",
    "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment",
)
DEFAULT_EN_MODEL = os.getenv(
    "SENTIMENT_EN_MODEL",
    "distilbert-base-uncased-finetuned-sst-2-english",
)


@dataclass
class EmotionSegment:
    """Represents an emotion detected in a segment."""

    start_time: float
    end_time: float
    emotion: str
    confidence: float


@dataclass
class SentimentResult:
    """Result from sentiment analysis."""

    sentiment: str  # positive, negative, neutral
    confidence: float
    emotion_segments: List[EmotionSegment]
    processing_time: float
    # True iff the keyword heuristic was used (real model couldn't load
    # or failed at inference time).  Frontends should grey out the
    # confidence bar when this is True since the score isn't a real
    # model probability.
    used_fallback: bool = False


_LABEL_MAP = {
    "positive": "positive",
    "pos": "positive",
    "label_2": "positive",
    "negative": "negative",
    "neg": "negative",
    "label_0": "negative",
    "neutral": "neutral",
    "neu": "neutral",
    "label_1": "neutral",
}


class SentimentAnalyzer:
    """
    Bilingual sentiment analyzer.

    Routes Arabic input through ``CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment``
    and English input through ``distilbert-base-uncased-finetuned-sst-2-english``.
    Per-language pipelines are lazy-loaded — only the model for the
    language you actually use gets allocated.

    Parameters
    ----------
    model_name : str, optional
        Back-compat: if provided, used as the Arabic model and English
        defaults to ``DEFAULT_EN_MODEL``.  Prefer ``ar_model`` / ``en_model``
        for clarity in new code.
    ar_model : str, optional
        Override the Arabic checkpoint.
    en_model : str, optional
        Override the English checkpoint.
    """

    def __init__(
        self,
        model_name: str | None = None,
        ar_model: str | None = None,
        en_model: str | None = None,
    ):
        # Back-compat with the old single-model constructor.
        self.ar_model = ar_model or model_name or DEFAULT_AR_MODEL
        self.en_model = en_model or DEFAULT_EN_MODEL
        self._pipe_ar = None
        self._pipe_en = None
        # Track failed loads so we don't retry every call.
        self._ar_failed = False
        self._en_failed = False

    # back-compat shim — some callers still introspect ``.model_name``
    @property
    def model_name(self) -> str:
        return self.ar_model

    def _get_pipeline_for(self, language: str):
        """
        Return the pipeline for the requested language family
        (``"ar"`` or anything else → English).  Caches successful loads;
        remembers failures so we don't repeatedly retry a missing model.
        """
        is_arabic = language == "ar"
        cached = self._pipe_ar if is_arabic else self._pipe_en
        if cached is not None:
            return cached
        if (is_arabic and self._ar_failed) or (not is_arabic and self._en_failed):
            return None

        model_id = self.ar_model if is_arabic else self.en_model
        try:
            from transformers import pipeline  # type: ignore

            pipe = pipeline(
                "text-classification",
                model=model_id,
                tokenizer=model_id,
                truncation=True,
            )
        except Exception as exc:
            # Log the actual exception — silent fallbacks were the entire
            # reason this module looked broken in production.
            logger.exception(
                "Could not load %s sentiment model '%s' — falling back to "
                "keyword heuristic for this language only.",
                "Arabic" if is_arabic else "English",
                model_id,
            )
            if is_arabic:
                self._ar_failed = True
            else:
                self._en_failed = True
            return None

        logger.info(
            "Loaded %s sentiment pipeline: %s",
            "Arabic" if is_arabic else "English", model_id,
        )
        if is_arabic:
            self._pipe_ar = pipe
        else:
            self._pipe_en = pipe
        return pipe

    def _keyword_fallback(self, text: str, language: str) -> tuple[str, float]:
        """Tiny script-aware bag-of-words used only when the real model can't load."""
        if language == "ar":
            positive_words = ["جيد", "ممتاز", "رائع", "سعيد", "نجاح", "حلو", "جميل"]
            negative_words = ["سيء", "فشل", "حزين", "غاضب", "مشكلة", "وحش", "كاره"]
        else:
            positive_words = [
                "good", "great", "amazing", "excellent", "happy", "love",
                "wonderful", "fantastic", "best", "awesome",
            ]
            negative_words = [
                "bad", "awful", "terrible", "horrible", "sad", "hate",
                "worst", "fail", "broken", "disappointing",
            ]
        text_lower = text.lower()
        pos = sum(1 for w in positive_words if w in text_lower)
        neg = sum(1 for w in negative_words if w in text_lower)
        tokens = max(len(text.split()), 1)
        if pos > neg:
            return "positive", min(pos / tokens, 1.0)
        if neg > pos:
            return "negative", min(neg / tokens, 1.0)
        return "neutral", 0.5

    def analyze_sentiment(
        self, text: str, language: str | None = None,
    ) -> SentimentResult:
        """
        Classify ``text`` as positive / negative / neutral.

        Parameters
        ----------
        text : str
            Input text.
        language : str, optional
            Force a language family.  ``"ar"`` / ``"en"`` / ``"auto"`` (default).
            Auto uses ``detect_script_language`` to pick the right pipeline.

        The auto-detector falls back to English for ``mixed`` / ``unknown``
        scripts since the English model has broader vocabulary coverage.
        """
        import time

        t0 = time.time()
        text = (text or "").strip()
        if not text:
            return SentimentResult(
                sentiment="neutral",
                confidence=0.0,
                emotion_segments=[],
                processing_time=time.time() - t0,
                used_fallback=False,
            )

        # Resolve language family (only "ar" vs "non-ar"/English routing).
        lang = (language or "auto").lower()
        if lang in ("auto", "detect", "none", ""):
            detected = detect_script_language(text)
            lang = "ar" if detected == "ar" else "en"
        elif lang.startswith("ar"):
            lang = "ar"
        else:
            lang = "en"

        used_fallback = False
        pipe = self._get_pipeline_for(lang)
        if pipe is not None:
            try:
                out = pipe(text[:4000])
                if isinstance(out, list) and out:
                    top = out[0]
                    label_raw = str(top.get("label", "neutral")).lower()
                    sentiment = _LABEL_MAP.get(
                        label_raw,
                        label_raw if label_raw in ("positive", "negative", "neutral")
                        else "neutral",
                    )
                    confidence = float(top.get("score", 0.0))
                else:
                    sentiment, confidence = self._keyword_fallback(text, lang)
                    used_fallback = True
            except Exception as exc:
                logger.exception("Sentiment pipeline failed for lang=%s — keyword fallback.", lang)
                sentiment, confidence = self._keyword_fallback(text, lang)
                used_fallback = True
        else:
            sentiment, confidence = self._keyword_fallback(text, lang)
            used_fallback = True

        return SentimentResult(
            sentiment=sentiment,
            confidence=confidence,
            emotion_segments=[],
            processing_time=time.time() - t0,
            used_fallback=used_fallback,
        )

    def analyze_emotion_timeline(
        self, text: str, segment_duration: float = 30.0
    ) -> List[EmotionSegment]:
        """
        Analyze emotion timeline across text segments.

        Parameters
        ----------
        text : str
            Input text.
        segment_duration : float
            Duration of each segment in seconds.

        Returns
        -------
        list[EmotionSegment]
            Emotion segments.
        """
        segments = []
        words = text.split()
        if not words:
            return []
        words_per_segment = max(1, int(len(words) / max(len(text) / segment_duration, 1)))

        for i in range(0, len(words), words_per_segment):
            segment_text = " ".join(words[i : i + words_per_segment])
            sentiment = self.analyze_sentiment(segment_text)

            segments.append(
                EmotionSegment(
                    start_time=i / len(words) * len(text),
                    end_time=(i + words_per_segment) / len(words) * len(text),
                    emotion=sentiment.sentiment,
                    confidence=sentiment.confidence,
                )
            )

        return segments

    def get_emotion_trend(self, emotion_segments: List[EmotionSegment]) -> Dict[str, float]:
        """
        Get emotion trend analysis.

        Parameters
        ----------
        emotion_segments : list[EmotionSegment]
            Emotion segments.

        Returns
        -------
        dict
            Emotion trend statistics.
        """
        emotion_counts = {}
        for segment in emotion_segments:
            if segment.emotion not in emotion_counts:
                emotion_counts[segment.emotion] = 0
            emotion_counts[segment.emotion] += 1

        total = len(emotion_segments)
        return {emotion: count / total for emotion, count in emotion_counts.items()}
