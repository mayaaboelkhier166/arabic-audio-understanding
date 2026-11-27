"""
Dialect-Specific Whisper Module.

Classifies Arabic audio dialects and routes transcription to the
appropriate Whisper model variant for improved accuracy on regional
speech (Gulf, Levantine, Egyptian, Maghrebi, etc.).

Pipeline:
  Audio → Dialect classifier → Dialect label → Select Whisper variant →
  Transcribe with dialect-optimized model
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


# Arabic dialect labels
DIALECT_GULF = "gulf"
DIALECT_LEVANTINE = "levantine"
DIALECT_EGYPTIAN = "egyptian"
DIALECT_MAGHREBI = "maghrebi"
DIALECT_MSA = "msa"  # Modern Standard Arabic
DIALECT_OTHER = "other"

ALL_DIALECTS = [DIALECT_GULF, DIALECT_LEVANTINE, DIALECT_EGYPTIAN, DIALECT_MAGHREBI, DIALECT_MSA]


@dataclass
class DialectResult:
    """Result from dialect classification."""

    dialect: str
    confidence: float
    all_scores: Dict[str, float] = field(default_factory=dict)
    processing_time: float = 0.0


@dataclass
class DialectTranscriptionResult:
    """Result from dialect-specific transcription."""

    dialect: str
    dialect_confidence: float
    text: str
    model_used: str
    processing_time: float = 0.0


class ArabicDialectClassifier:
    """
    Classify Arabic audio into regional dialects.

    Uses a fine-tuned audio classification model (e.g., Whisper encoder
    head or a dedicated dialect ID model) to predict the dialect before
    selecting the best ASR model variant.

    Parameters
    ----------
    model_name : str
        HuggingFace model ID for dialect classification.
    device : str
        Torch device ("cpu" or "cuda").
    """

    # Mapping: dialect → preferred Whisper model variant
    DIALECT_MODEL_MAP = {
        DIALECT_GULF: "openai/whisper-large-v3",       # Gulf Arabic
        DIALECT_LEVANTINE: "openai/whisper-large-v3",   # Levantine
        DIALECT_EGYPTIAN: "openai/whisper-large-v3",    # Egyptian
        DIALECT_MAGHREBI: "openai/whisper-large-v3",    # Maghrebi (Darija)
        DIALECT_MSA: "ayoubkirouane/whisper-small-ar",  # MSA — small model sufficient
        DIALECT_OTHER: "openai/whisper-large-v3",       # Fallback to large
    }

    def __init__(
        self,
        model_name: str = "facebook/mms-lid-256",  # Massively Multilingual Speech LID
        device: str = "",
    ):
        self.model_name = model_name
        self._device = device
        self._classifier = None

    @property
    def device(self) -> str:
        if not self._device:
            try:
                import torch
                self._device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                self._device = "cpu"
        return self._device

    @property
    def classifier(self):
        if self._classifier is None:
            try:
                from transformers import pipeline
                self._classifier = pipeline(
                    "audio-classification",
                    model=self.model_name,
                    device=0 if self.device == "cuda" else -1,
                )
                logger.info("Loaded dialect classifier: %s", self.model_name)
            except Exception as exc:
                logger.warning("Failed to load dialect classifier '%s': %s", self.model_name, exc)
                self._classifier = None
        return self._classifier

    def classify(self, audio_path: str) -> DialectResult:
        """
        Classify the Arabic dialect of an audio file.

        Parameters
        ----------
        audio_path : str
            Path to audio file.

        Returns
        -------
        DialectResult
        """
        t0 = time.time()

        clf = self.classifier
        if clf is None:
            # Classifier unavailable — default to MSA
            return DialectResult(
                dialect=DIALECT_MSA,
                confidence=0.0,
                all_scores={d: 0.0 for d in ALL_DIALECTS},
                processing_time=time.time() - t0,
            )

        try:
            raw_results = clf(audio_path, top_k=10)
        except Exception as exc:
            logger.warning("Dialect classification failed: %s", exc)
            return DialectResult(
                dialect=DIALECT_MSA,
                confidence=0.0,
                processing_time=time.time() - t0,
            )

        # Map raw labels to our dialect names
        all_scores: Dict[str, float] = {d: 0.0 for d in ALL_DIALECTS}
        for item in raw_results:
            label = item["label"].lower()
            score = float(item["score"])

            # Map common LID labels to our dialect names
            if "ara" in label or "arabic" in label:
                dialect = self._map_lid_label(label)
                all_scores[dialect] = max(all_scores.get(dialect, 0.0), score)

        # Pick the best dialect
        best_dialect = max(all_scores, key=lambda d: all_scores[d])
        best_score = all_scores[best_dialect]

        # If no clear signal, default to MSA
        if best_score < 0.2:
            best_dialect = DIALECT_MSA

        elapsed = time.time() - t0
        logger.info(
            "Dialect classification: %s (%.2f confidence) in %.1fs",
            best_dialect, best_score, elapsed,
        )

        return DialectResult(
            dialect=best_dialect,
            confidence=best_score,
            all_scores=all_scores,
            processing_time=elapsed,
        )

    def get_model_for_dialect(self, dialect: str) -> str:
        """Return the recommended Whisper model for a given dialect."""
        return self.DIALECT_MODEL_MAP.get(dialect, self.DIALECT_MODEL_MAP[DIALECT_OTHER])

    def transcribe_with_dialect(
        self,
        audio_path: str,
        fallback_model: str = "ayoubkirouane/whisper-small-ar",
    ) -> DialectTranscriptionResult:
        """
        Classify dialect and transcribe with the appropriate model.

        Parameters
        ----------
        audio_path : str
            Path to audio file.
        fallback_model : str
            Model to use if dialect classification is unavailable.

        Returns
        -------
        DialectTranscriptionResult
        """
        t0 = time.time()

        # Step 1: Classify dialect
        dialect_result = self.classify(audio_path)

        # Step 2: Select model
        if dialect_result.confidence > 0.3:
            model_id = self.get_model_for_dialect(dialect_result.dialect)
        else:
            model_id = fallback_model
            logger.info(
                "Low dialect confidence (%.2f); using fallback model %s",
                dialect_result.confidence, fallback_model,
            )

        # Step 3: Transcribe
        try:
            from src.asr.transcriber import Transcriber
            transcriber = Transcriber(model_id=model_id)
            result = transcriber.transcribe(audio_path)
            text = result.text if hasattr(result, "text") else str(result)
        except Exception as exc:
            logger.warning("Dialect-specific transcription failed: %s", exc)
            text = ""

        elapsed = time.time() - t0
        return DialectTranscriptionResult(
            dialect=dialect_result.dialect,
            dialect_confidence=dialect_result.confidence,
            text=text,
            model_used=model_id,
            processing_time=elapsed,
        )

    @staticmethod
    def _map_lid_label(label: str) -> str:
        """Map a raw LID label to one of our dialect constants."""
        label_lower = label.lower()
        if "gulf" in label_lower or "khaliji" in label_lower or "sa" in label_lower or "ae" in label_lower:
            return DIALECT_GULF
        elif "levant" in label_lower or "jo" in label_lower or "lb" in label_lower or "sy" in label_lower:
            return DIALECT_LEVANTINE
        elif "egypt" in label_lower or "eg" in label_lower or "masr" in label_lower:
            return DIALECT_EGYPTIAN
        elif "maghreb" in label_lower or "ma" in label_lower or "darija" in label_lower or "tn" in label_lower:
            return DIALECT_MAGHREBI
        else:
            return DIALECT_MSA
