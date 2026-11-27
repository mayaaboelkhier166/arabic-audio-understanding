"""
ASR Ensemble Module.

Combines multiple Arabic ASR models by picking the prediction that agrees
*best* with the others, measured by word-error-rate (WER) distance. This is a
"medoid" ensemble: the candidate with the lowest average WER against the
other candidates wins. It requires no alignment infrastructure beyond
``jiwer`` (already in requirements) and is a real, principled strategy that
outperforms arbitrary single-model selection when the individual models are
reasonably accurate.

Confidence is reported as ``1 - best_avg_wer`` clamped to [0, 1].
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.asr.transcriber import Transcriber, TranscriptionResult

logger = logging.getLogger(__name__)


@dataclass
class EnsembleResult:
    """Result from ensemble ASR."""

    text: str
    model_votes: Dict[str, str]
    confidence: float
    processing_time: float


class ASREnsemble:
    """
    Ensemble of ASR models that selects the prediction most consistent with
    the others by minimising average WER.

    Parameters
    ----------
    models : list[str]
        List of model IDs to use in ensemble.
    voting_method : str
        Only ``"medoid"`` is supported. Legacy values (``"majority"``,
        ``"weighted"``) are accepted and mapped to ``"medoid"``.
    """

    def __init__(self, models: List[str] | None = None, voting_method: str = "medoid"):
        self.models = models or [
            "ayoubkirouane/whisper-small-ar",
            "openai/whisper-large-v3",
        ]
        self.voting_method = voting_method
        self._transcribers: Dict[str, Transcriber] = {}

    def _get_transcriber(self, model_id: str) -> Transcriber:
        """Get or create transcriber for model."""
        if model_id not in self._transcribers:
            self._transcribers[model_id] = Transcriber(model_id=model_id)
        return self._transcribers[model_id]

    def transcribe(self, audio_path: str | str) -> EnsembleResult:
        """
        Transcribe audio using ensemble of models.

        Parameters
        ----------
        audio_path : str
            Path to audio file.

        Returns
        -------
        EnsembleResult
            Ensemble transcription result.
        """
        import time

        t0 = time.time()

        # Get predictions from all models
        model_votes = {}
        predictions = []

        for model_id in self.models:
            try:
                transcriber = self._get_transcriber(model_id)
                result = transcriber.transcribe_file(audio_path)
                model_votes[model_id] = result.text
                predictions.append(result.text)
            except Exception as e:
                logger.warning(f"Model {model_id} failed: {e}")
                model_votes[model_id] = ""

        non_empty = [p for p in predictions if p.strip()]
        text, confidence = self._medoid_selection(non_empty)

        return EnsembleResult(
            text=text,
            model_votes=model_votes,
            confidence=confidence,
            processing_time=time.time() - t0,
        )

    def _medoid_selection(self, predictions: List[str]) -> tuple[str, float]:
        """
        Pick the prediction with the lowest average WER against the others.

        Returns a ``(text, confidence)`` pair where ``confidence`` is
        ``max(0, 1 - best_avg_wer)``.
        """
        if not predictions:
            return ("", 0.0)
        if len(predictions) == 1:
            return (predictions[0], 1.0)

        try:
            from jiwer import wer  # type: ignore
        except Exception as exc:
            logger.warning("jiwer unavailable (%s); falling back to first prediction.", exc)
            return (predictions[0], 0.5)

        n = len(predictions)
        best_idx = 0
        best_avg = float("inf")
        for i in range(n):
            errors = []
            for j in range(n):
                if i == j:
                    continue
                try:
                    errors.append(float(wer(predictions[j], predictions[i])))
                except Exception:
                    errors.append(1.0)
            avg = sum(errors) / max(len(errors), 1)
            if avg < best_avg:
                best_avg = avg
                best_idx = i

        confidence = max(0.0, min(1.0, 1.0 - best_avg))
        return (predictions[best_idx], confidence)
