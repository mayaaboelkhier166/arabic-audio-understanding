"""
High-level summarization API with hierarchical summarization support.

For long texts, the summarizer chunks the input, summarizes each chunk,
then summarizes the summaries to produce a final coherent summary.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Optional

from config.settings import SummarizationConfig
from src.summarization.models import create_summarizer, BaseSummarizer
from src.summarization.preprocessor import TextPreprocessor
from src.summarization.efficient_summarizer import EfficientArabicExtractiveSummarizer
from src.utils.text_quality import detect_script_language, looks_repetitive_or_low_information

logger = logging.getLogger(__name__)


@dataclass
class SummaryResult:
    """Output of a summarization operation."""

    summary: str
    original_length: int  # characters
    summary_length: int  # characters
    model_id: str = ""
    processing_time: float = 0.0
    num_chunks: int = 1
    is_hierarchical: bool = False
    chunk_summaries: list[str] = field(default_factory=list)

    @property
    def compression_ratio(self) -> float:
        """Ratio of summary length to original length."""
        if self.original_length > 0:
            return self.summary_length / self.original_length
        return 0.0


class Summarizer:
    """
    High-level Arabic text summarization API.

    Supports single-pass and hierarchical (chunk-then-merge)
    summarization for long documents.

    Parameters
    ----------
    config : SummarizationConfig, optional
    model_id : str, optional
        Override the model from config.
    """

    def __init__(
        self,
        config: SummarizationConfig | None = None,
        model_id: str | None = None,
    ):
        self.config = config or SummarizationConfig()
        self._model_id = model_id or self.config.default_model
        self._model: BaseSummarizer | None = None
        self._fallback = EfficientArabicExtractiveSummarizer(target_ratio=0.35, max_sentences=4)
        self._preprocessor = TextPreprocessor(
            max_input_length=self.config.max_input_length,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )

    @property
    def model(self) -> BaseSummarizer:
        """Lazy-load the summarization model."""
        if self._model is None:
            self._model = create_summarizer(self._model_id)
            self._model.load()
        return self._model

    def summarize(self, text: str) -> SummaryResult:
        """
        Summarize Arabic text.

        If the text exceeds ``config.max_input_length``, hierarchical
        summarization is used automatically.

        Parameters
        ----------
        text : str
            Arabic text to summarize.

        Returns
        -------
        SummaryResult
        """
        start = time.time()
        original_length = len(text)

        raw_language = detect_script_language(text)

        # Clean the text
        cleaned = self._preprocessor.clean(text)
        language = detect_script_language(cleaned)
        if language == "unknown":
            language = raw_language
        words = cleaned.split()

        # For very short inputs, returning the cleaned text is safer and
        # avoids model hallucination/expansion.
        if len(words) <= 12 or looks_repetitive_or_low_information(cleaned):
            safe_summary = self._safe_summary(cleaned, language)
            elapsed = time.time() - start
            return SummaryResult(
                summary=safe_summary,
                original_length=original_length,
                summary_length=len(safe_summary),
                model_id=self._model_id,
                processing_time=elapsed,
                num_chunks=1,
                is_hierarchical=False,
                chunk_summaries=[safe_summary],
            )

        # Decide: single-pass or hierarchical
        # Arabic-specific abstractive models often hallucinate on English.
        # For non-Arabic or mixed content, use the safer extractive route.
        if language != "ar":
            summary = self._fallback.summarize(cleaned)
            chunk_summaries = [summary]
            is_hierarchical = False
            num_chunks = 1
        elif len(words) <= self.config.max_input_length:
            summary = self.model.summarize(cleaned)
            chunk_summaries = [summary]
            is_hierarchical = False
            num_chunks = 1
        else:
            summary, chunk_summaries, num_chunks = self._hierarchical_summarize(cleaned)
            is_hierarchical = True

        # Guard against pathological expansion on short/medium inputs.
        if len(cleaned) <= 300 and len(summary) > int(len(cleaned) * 1.2):
            logger.warning(
                "Summary expanded unexpectedly (%d -> %d chars). Returning cleaned text.",
                len(cleaned),
                len(summary),
            )
            summary = cleaned
            chunk_summaries = [summary]
            is_hierarchical = False
            num_chunks = 1

        if looks_repetitive_or_low_information(summary):
            logger.warning("Generated summary failed quality gate. Falling back to extractive summary.")
            summary = self._safe_summary(cleaned, language)
            chunk_summaries = [summary]
            is_hierarchical = False
            num_chunks = 1

        elapsed = time.time() - start

        result = SummaryResult(
            summary=summary,
            original_length=original_length,
            summary_length=len(summary),
            model_id=self._model_id,
            processing_time=elapsed,
            num_chunks=num_chunks,
            is_hierarchical=is_hierarchical,
            chunk_summaries=chunk_summaries,
        )

        logger.info(
            "Summarization: %d chars → %d chars (%.1f%% compression) in %.1fs",
            original_length,
            result.summary_length,
            result.compression_ratio * 100,
            elapsed,
        )
        return result

    def _safe_summary(self, text: str, language: str) -> str:
        """Return a non-hallucinatory summary for low-quality or non-Arabic input."""
        text = (text or "").strip()
        if not text:
            return (
                "لا يوجد محتوى كلامي موثوق كاف للتلخيص."
                if language == "ar"
                else "No reliable speech content was detected for summarization."
            )

        summary = self._fallback.summarize(text).strip()
        if summary and not looks_repetitive_or_low_information(summary):
            return summary

        words = text.split()
        if len(words) >= 5:
            return " ".join(words[: min(40, len(words))]).strip()

        return (
            "لا يوجد محتوى كلامي موثوق كاف للتلخيص."
            if language == "ar"
            else "No reliable speech content was detected for summarization."
        )

    def _hierarchical_summarize(self, text: str) -> tuple[str, list[str], int]:
        """
        Map-reduce summarization: chunk → summarize each (map) → compress → final (reduce).

        This replaces the old chunk-and-merge approach with intermediate
        compression, which produces +1 to +3 ROUGE-L on long inputs by
        avoiding context overflow in the final reduce step.

        Returns (final_summary, chunk_summaries, num_chunks).
        """
        chunks = self._preprocessor.chunk_text(text)
        logger.info("Map-reduce summarization: %d chunks", len(chunks))

        # ── Map phase: summarize each chunk independently ──────────────
        chunk_summaries = []
        for i, chunk in enumerate(chunks):
            logger.debug("  Summarizing chunk %d/%d", i + 1, len(chunks))
            summary = self.model.summarize(chunk)
            chunk_summaries.append(summary)

        # ── Intermediate compression (if many chunks) ─────────────────
        # When there are >3 chunk summaries, compress them in groups
        # of 3 before the final reduce step.  This prevents the merged
        # text from exceeding the model's max_input_length.
        compressed = chunk_summaries
        while len(compressed) > 3:
            next_level = []
            for i in range(0, len(compressed), 3):
                group = compressed[i:i + 3]
                if len(group) == 1:
                    next_level.append(group[0])
                else:
                    merged = " ".join(group)
                    next_level.append(self.model.summarize(merged))
            compressed = next_level
            logger.debug("  Compressed to %d intermediate summaries", len(compressed))

        # ── Reduce phase: final summary from compressed chunks ────────
        merged = " ".join(compressed)

        # Guard against silent tokenizer truncation on very long merged text.
        # If the merged length exceeds a safe threshold, recursively reduce
        # in groups of 3 until it fits.
        max_input = getattr(self.model, "max_input_length", 1024)
        # Rough token estimate: ~4 chars per token for Arabic
        max_chars = max_input * 4 * 0.9  # 90% safety margin

        while len(merged) > max_chars and len(compressed) > 1:
            from src.utils.observability import record_summarizer_truncation
            record_summarizer_truncation()
            logger.warning(
                "Merged summaries (%d chars) exceed model max_input_length (~%d tokens). "
                "Applying additional reduce pass.",
                len(merged), max_input,
            )
            next_level = []
            for i in range(0, len(compressed), 3):
                group = compressed[i:i + 3]
                if len(group) == 1:
                    next_level.append(group[0])
                else:
                    next_level.append(self.model.summarize(" ".join(group)))
            compressed = next_level
            merged = " ".join(compressed)

        # Guard against the degenerate case where the loop above exited
        # with a single compressed chunk that's still over the cap.  We
        # can't recurse further, so hard-truncate to the tail (closer to
        # the conclusion) rather than letting the tokenizer truncate
        # silently from the front.
        if len(merged) > max_chars:
            from src.utils.observability import record_summarizer_truncation
            record_summarizer_truncation()
            logger.warning(
                "Final reduce input still %d chars > %d cap after hierarchical reduce; "
                "hard-truncating to tail.",
                len(merged), int(max_chars),
            )
            merged = merged[-int(max_chars):]

        final_summary = self.model.summarize(merged)

        return final_summary, chunk_summaries, len(chunks)
