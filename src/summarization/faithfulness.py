"""
Summary Faithfulness NLI Check.

Verifies that a generated summary is entailed by (faithful to) the
source text using a Natural Language Inference (NLI) model.  Designed
for Arabic content using a multilingual cross-encoder.

Pipeline:
  Source + Summary → NLI model → Entailment score → Flag unfaithful
  sentences → FaithfulnessReport
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

logger = logging.getLogger(__name__)


@dataclass
class SentenceVerdict:
    """NLI verdict for a single summary sentence."""

    sentence: str
    label: str  # "entailment" | "contradiction" | "neutral"
    score: float  # probability of the assigned label
    is_faithful: bool


@dataclass
class FaithfulnessReport:
    """Aggregated faithfulness report for a full summary."""

    source_length: int
    summary_length: int
    num_sentences: int
    num_faithful: int
    num_contradictions: int
    num_neutral: int
    faithfulness_ratio: float  # faithful / total
    verdicts: List[SentenceVerdict] = field(default_factory=list)
    is_faithful: bool = False  # True if ratio >= threshold
    processing_time: float = 0.0


class FaithfulnessChecker:
    """
    Check summary faithfulness using an NLI cross-encoder.

    Splits the summary into sentences, then for each sentence runs
    NLI with the source as premise.  A sentence is considered faithful
    if the NLI label is "entailment" with a score above a threshold.

    Parameters
    ----------
    model_name : str
        HuggingFace model ID for NLI.  Must accept (premise, hypothesis)
        pairs and return entailment / neutral / contradiction labels.
    entailment_threshold : float
        Minimum probability for the "entailment" label to consider a
        sentence faithful.
    faithfulness_threshold : float
        Minimum ratio of faithful sentences for the overall summary to
        be considered faithful.
    """

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-xsmall",
        entailment_threshold: float = 0.5,
        faithfulness_threshold: float = 0.7,
    ):
        self.model_name = model_name
        self.entailment_threshold = entailment_threshold
        self.faithfulness_threshold = faithfulness_threshold
        self._model = None

    @property
    def model(self):
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
                self._model = CrossEncoder(self.model_name)
                logger.info("Loaded NLI faithfulness model: %s", self.model_name)
            except ImportError:
                logger.warning(
                    "sentence-transformers not installed; "
                    "faithfulness checking unavailable"
                )
                return None
            except Exception as exc:
                logger.warning("Failed to load NLI model '%s': %s", self.model_name, exc)
                return None
        return self._model

    def check(
        self,
        source: str,
        summary: str,
    ) -> FaithfulnessReport:
        """
        Check whether summary is faithful to source.

        Parameters
        ----------
        source : str
            Original source text (premise).
        summary : str
            Generated summary to verify (hypothesis).

        Returns
        -------
        FaithfulnessReport
        """
        t0 = time.time()

        if not source or not summary:
            return FaithfulnessReport(
                source_length=len(source),
                summary_length=len(summary),
                num_sentences=0,
                num_faithful=0,
                num_contradictions=0,
                num_neutral=0,
                faithfulness_ratio=0.0,
                is_faithful=False,
                processing_time=time.time() - t0,
            )

        # Split summary into sentences
        sentences = self._split_sentences(summary)

        if not sentences:
            return FaithfulnessReport(
                source_length=len(source),
                summary_length=len(summary),
                num_sentences=0,
                num_faithful=0,
                num_contradictions=0,
                num_neutral=0,
                faithfulness_ratio=0.0,
                is_faithful=False,
                processing_time=time.time() - t0,
            )

        # Run NLI on each sentence
        verdicts = []
        model = self.model

        if model is None:
            # Model unavailable — mark all as neutral (no evidence)
            for s in sentences:
                verdicts.append(SentenceVerdict(
                    sentence=s,
                    label="neutral",
                    score=0.0,
                    is_faithful=False,
                ))
        else:
            pairs = [(source, s) for s in sentences]
            try:
                scores = model.predict(pairs)
                # CrossEncoder NLI returns logits or probabilities
                # Shape: (N, 3) — [contradiction, neutral, entailment]
                for i, (sent, raw) in enumerate(zip(sentences, scores)):
                    if hasattr(raw, "shape") and len(raw.shape) > 0 and raw.shape[0] >= 3:
                        # Softmax if logits
                        import numpy as np
                        exp = np.exp(raw - np.max(raw))
                        probs = exp / exp.sum()
                        labels = ["contradiction", "neutral", "entailment"]
                        best_idx = int(np.argmax(probs))
                        label = labels[best_idx]
                        score = float(probs[best_idx])
                    else:
                        # Fallback: treat as scalar entailment score
                        label = "entailment" if float(raw) > 0 else "neutral"
                        score = abs(float(raw))

                    is_faithful = (
                        label == "entailment"
                        and score >= self.entailment_threshold
                    )
                    verdicts.append(SentenceVerdict(
                        sentence=sent,
                        label=label,
                        score=score,
                        is_faithful=is_faithful,
                    ))
            except Exception as exc:
                logger.warning("NLI batch prediction failed: %s", exc)
                for s in sentences:
                    verdicts.append(SentenceVerdict(
                        sentence=s, label="neutral", score=0.0, is_faithful=False
                    ))

        num_faithful = sum(1 for v in verdicts if v.is_faithful)
        num_contradictions = sum(1 for v in verdicts if v.label == "contradiction")
        num_neutral = sum(1 for v in verdicts if v.label == "neutral")
        ratio = num_faithful / len(verdicts) if verdicts else 0.0

        elapsed = time.time() - t0
        logger.info(
            "Faithfulness check: %d/%d sentences faithful (%.0f%%) in %.1fs",
            num_faithful, len(verdicts), ratio * 100, elapsed,
        )

        return FaithfulnessReport(
            source_length=len(source),
            summary_length=len(summary),
            num_sentences=len(verdicts),
            num_faithful=num_faithful,
            num_contradictions=num_contradictions,
            num_neutral=num_neutral,
            faithfulness_ratio=ratio,
            verdicts=verdicts,
            is_faithful=ratio >= self.faithfulness_threshold,
            processing_time=elapsed,
        )

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split Arabic text into sentences."""
        for punct in ["۔", "؟", "!"]:
            text = text.replace(punct, ".")
        raw = [s.strip() for s in text.split(".") if s.strip()]
        # Merge very short fragments
        merged: List[str] = []
        for s in raw:
            if merged and len(s) < 10:
                merged[-1] += " " + s
            else:
                merged.append(s)
        return merged
