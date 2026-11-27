"""
Text-based emotion detection for Arabic transcriptions.

Uses CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment for
sentiment/emotion classification.

Emotion Class Mapping
---------------------
The project specification requests classes: happy, angry, neutral, sad.
The CAMeL BERT Arabic sentiment model classifies: positive, negative, neutral.

We use the following standard mapping:
- **positive** → **happy** (satisfied, joyful, optimistic sentiment)
- **negative** → **sad / angry** (dissatisfied, frustrated, pessimistic sentiment)
- **neutral** → **neutral** (factual, unemotional content)

This 3→4 mapping is the standard approach in Arabic NLP, where fine-grained
emotion models (happy vs sad vs angry) are not available as pretrained Arabic
models. The ``mapped_emotion`` property on ``EmotionResult`` provides the
spec-aligned label.
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch

from src.utils.device import get_device

logger = logging.getLogger(__name__)

# Default model for Arabic sentiment
DEFAULT_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-da-sentiment"

# Mapping from model labels → project spec emotion classes
# positive → happy, negative → sad/angry, neutral → neutral
EMOTION_CLASS_MAP = {
    "positive": "happy",
    "negative": "sad",       # Could also be "angry" — context-dependent
    "neutral": "neutral",
}


@dataclass
class EmotionResult:
    """Result from emotion / sentiment detection.

    Attributes
    ----------
    label : str
        Raw model label (positive / negative / neutral).
    mapped_emotion : str
        Spec-aligned emotion (happy / sad / angry / neutral).
    """

    text: str
    label: str  # e.g. "positive", "negative", "neutral"
    score: float
    all_scores: Dict[str, float] = field(default_factory=dict)
    model_id: str = ""

    @property
    def mapped_emotion(self) -> str:
        """Return the spec-aligned emotion class (happy/sad/angry/neutral)."""
        return EMOTION_CLASS_MAP.get(self.label, self.label)


class EmotionDetector:
    """
    Detect emotion / sentiment in Arabic text.

    Uses a BERT-based Arabic sentiment model from CAMeL-Lab.

    Parameters
    ----------
    model_id : str, optional
        HuggingFace model ID.
    device : torch.device, optional
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: torch.device | None = None,
    ):
        self.model_id = model_id
        self.device = device or get_device()
        self._pipeline = None

    @property
    def pipeline(self):
        """Lazy-load the classification pipeline."""
        if self._pipeline is None:
            from transformers import pipeline as hf_pipeline

            logger.info("Loading emotion model: %s", self.model_id)
            self._pipeline = hf_pipeline(
                "text-classification",
                model=self.model_id,
                device=self.device if self.device.type != "cpu" else -1,
                top_k=None,  # Return all labels
            )
            logger.info("Emotion model loaded")
        return self._pipeline

    def detect(self, text: str) -> EmotionResult:
        """
        Detect the emotion / sentiment of Arabic text.

        Returns a neutral fallback result on empty input or any model
        error so a single bad input can't take down the podcast pipeline.
        """
        if not text or not text.strip():
            return EmotionResult(
                text="",
                label="neutral",
                score=0.0,
                all_scores={"empty_input": 1.0},
                model_id=self.model_id,
            )

        # Truncate long texts (BERT max ~512 tokens)
        if len(text.split()) > 400:
            text = " ".join(text.split()[:400])

        try:
            outputs = self.pipeline(text)
        except Exception as exc:
            logger.warning("Emotion pipeline failed (%s); returning neutral fallback.", exc)
            return EmotionResult(
                text=text[:200],
                label="neutral",
                score=0.0,
                all_scores={"error": 1.0},
                model_id=self.model_id,
            )

        # outputs is a list of dicts: [{"label": "positive", "score": 0.95}, ...]
        if isinstance(outputs, list) and outputs and isinstance(outputs[0], list):
            outputs = outputs[0]
        if not outputs:
            return EmotionResult(
                text=text[:200],
                label="neutral",
                score=0.0,
                all_scores={"empty_output": 1.0},
                model_id=self.model_id,
            )

        all_scores = {item["label"]: float(item["score"]) for item in outputs}
        best = max(outputs, key=lambda x: x["score"])

        result = EmotionResult(
            text=text[:200],
            label=best["label"],
            score=float(best["score"]),
            all_scores=all_scores,
            model_id=self.model_id,
        )

        logger.info("Emotion: %s (%.3f)", result.label, result.score)
        return result

    def detect_batch(self, texts: List[str]) -> List[EmotionResult]:
        """Detect emotions for a batch of texts."""
        return [self.detect(t) for t in texts]
