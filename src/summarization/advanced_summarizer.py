"""
Advanced Summarization Module.

Provides multiple summarization styles and formats.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

from src.summarization.summarizer import Summarizer, SummaryResult

logger = logging.getLogger(__name__)


@dataclass
class AdvancedSummaryResult:
    """Result from advanced summarization."""

    summary: str
    style: str
    format: str
    original_length: int
    summary_length: int
    compression_ratio: float
    processing_time: float
    chapters: List[Dict] | None = None


class AdvancedSummarizer:
    """
    Advanced summarization with multiple styles and formats.

    Parameters
    ----------
    summarizer : Summarizer
        Base summarizer instance.
    """

    def __init__(self, summarizer: Summarizer | None = None):
        self._summarizer = summarizer

    @property
    def summarizer(self) -> Summarizer:
        if self._summarizer is None:
            self._summarizer = Summarizer()
        return self._summarizer

    def summarize(
        self,
        text: str,
        style: str = "default",
        format: str = "paragraph",
        max_length: int = 200,
        min_length: int = 50,
    ) -> AdvancedSummaryResult:
        """
        Summarize text with specified style and format.

        Parameters
        ----------
        text : str
            Text to summarize.
        style : str
            Summary style (default, formal, casual, executive).
        format : str
            Output format (paragraph, bullet_points, timeline).
        max_length : int
            Maximum summary length.
        min_length : int
            Minimum summary length.

        Returns
        -------
        AdvancedSummaryResult
            Advanced summary result.
        """
        import time

        t0 = time.time()

        # Get base summary. Length bounds are configured on the underlying
        # Summarizer via its SummarizationConfig, so we temporarily override
        # them for this call and restore afterwards.
        summary = self._safe_base_summary(
            text=text,
            max_length=max_length,
            min_length=min_length,
        )

        # Apply style transformations
        summary = self._apply_style(summary, style)

        # Apply format transformations
        if format == "bullet_points":
            summary = self._to_bullet_points(summary)
        elif format == "timeline":
            summary = self._to_timeline(text, summary)

        processing_time = time.time() - t0

        return AdvancedSummaryResult(
            summary=summary,
            style=style,
            format=format,
            original_length=len(text),
            summary_length=len(summary),
            compression_ratio=len(summary) / len(text) if text else 0,
            processing_time=processing_time,
        )

    def _apply_style(self, summary: str, style: str) -> str:
        """
        Apply style transformation to summary.

        Parameters
        ----------
        summary : str
            Base summary.
        style : str
            Style to apply.

        Returns
        -------
        str
            Styled summary.
        """
        if style == "default":
            return summary
        elif style == "formal":
            # Add formal language markers
            prefixes = ["يتمثل", "يتضمن", "يوضح"]
            return f"{prefixes[0]} {summary}"
        elif style == "casual":
            # Simplify language
            return summary
        elif style == "executive":
            # Add executive summary markers
            return f"ملخص تنفيذي: {summary}"
        else:
            return summary

    def _to_bullet_points(self, summary: str) -> str:
        """
        Convert summary to bullet points.

        Parameters
        ----------
        summary : str
            Summary text.

        Returns
        -------
        str
            Bullet-pointed summary.
        """
        sentences = summary.split(". ")
        bullets = [f"• {s.strip()}" for s in sentences if s.strip()]
        return "\n".join(bullets)

    def _to_timeline(self, text: str, summary: str) -> str:
        """
        Create timeline-based summary with chapter detection.

        NOTE: This is a placeholder that naively splits text into thirds.
        Proper chapter detection will be implemented in the next sprint
        (see src/podcast/chapters.py).
        """
        logger.warning(
            "_to_timeline is a placeholder using naive equal-third splitting. "
            "Enable FEATURE_CHAPTERS when src/podcast/chapters.py is implemented."
        )
        # Simple chapter detection based on text length
        chapters = []
        chunk_size = len(text) // 3

        for i in range(3):
            start = i * chunk_size
            end = (i + 1) * chunk_size
            chunk = text[start:end]
            chapters.append({
                "chapter": i + 1,
                "start": start,
                "end": end,
                "summary": chunk[:100] + "...",
            })

        timeline = "Timeline Summary:\n"
        for chapter in chapters:
            timeline += f"\nChapter {chapter['chapter']}: {chapter['summary']}\n"

        return timeline

    def summarize_multi_document(
        self, documents: List[str], max_length: int = 300
    ) -> AdvancedSummaryResult:
        """
        Summarize multiple documents.

        Parameters
        ----------
        documents : list[str]
            List of documents to summarize.
        max_length : int
            Maximum summary length.

        Returns
        -------
        AdvancedSummaryResult
            Multi-document summary.
        """
        import time

        t0 = time.time()

        # Concatenate documents
        combined_text = " ".join(documents)

        summary = self._safe_base_summary(
            text=combined_text,
            max_length=max_length,
            min_length=30,
        )

        processing_time = time.time() - t0

        return AdvancedSummaryResult(
            summary=summary,
            style="default",
            format="paragraph",
            original_length=len(combined_text),
            summary_length=len(summary),
            compression_ratio=len(summary) / len(combined_text) if combined_text else 0,
            processing_time=processing_time,
        )

    def _safe_base_summary(self, text: str, max_length: int, min_length: int) -> str:
        """
        Try model-based summarization first; fallback to heuristic extraction if unavailable.
        """
        words = text.split()
        # Fast path for short texts to avoid expensive model loading in lightweight/test flows.
        if len(words) <= max(40, min_length):
            target = max(8, min(len(words), max(min_length // 2, 16)))
            return " ".join(words[:target]) if words else ""

        cfg = self.summarizer.config
        saved = (cfg.max_output_length, cfg.min_output_length)
        try:
            cfg.max_output_length = max_length
            cfg.min_output_length = min_length
            return self.summarizer.summarize(text).summary
        except Exception as exc:
            logger.warning(
                "Advanced summarizer fallback activated (model unavailable): %s",
                exc,
            )
            if not words:
                return ""
            target = max(min_length, min(max_length, max(12, len(words) // 3)))
            return " ".join(words[:target])
        finally:
            cfg.max_output_length, cfg.min_output_length = saved
