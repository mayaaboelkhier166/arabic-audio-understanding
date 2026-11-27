"""
Chapter Detection Module.

Segments a podcast transcript into thematic chapters using a combination
of semantic coherence scoring and topic-shift detection.  Designed for
Arabic podcast content.

Pipeline:
  Transcript → Sentence Windows → Embedding → Cosine-similarity curve →
  Valley detection → Chapter boundaries → Chapter titles (extractive)
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class Chapter:
    """A single detected chapter."""

    chapter_id: int
    start_char: int
    end_char: int
    title: str = ""
    summary: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    confidence: float = 0.0


@dataclass
class ChapterDetectionResult:
    """Result from chapter detection."""

    chapters: List[Chapter] = field(default_factory=list)
    num_chapters: int = 0
    processing_time: float = 0.0

    @property
    def has_chapters(self) -> bool:
        return len(self.chapters) > 0


class ChapterDetector:
    """
    Detect thematic chapters in a podcast transcript.

    Uses a sliding-window semantic-coherence approach:
    1. Split transcript into overlapping sentence windows.
    2. Encode each window with the configured embedding model.
    3. Compute cosine similarity between consecutive windows.
    4. Detect valleys (local minima below a threshold) as chapter boundaries.
    5. Extract a title for each chapter from the most representative sentence.

    Parameters
    ----------
    window_size : int
        Number of sentences per sliding window.
    stride : int
        Step size (in sentences) between consecutive windows.
    min_chapters : int
        Minimum number of chapters to return.
    max_chapters : int
        Maximum number of chapters to return.
    valley_threshold : float
        Similarity score below which a boundary is considered.  Lower
        values produce fewer, larger chapters.
    """

    def __init__(
        self,
        window_size: int = 5,
        stride: int = 2,
        min_chapters: int = 2,
        max_chapters: int = 15,
        valley_threshold: float = 0.6,
    ):
        self.window_size = window_size
        self.stride = stride
        self.min_chapters = min_chapters
        self.max_chapters = max_chapters
        self.valley_threshold = valley_threshold
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            from src.embeddings.encoder import SemanticEncoder
            self._encoder = SemanticEncoder()
        return self._encoder

    def detect_chapters(
        self,
        transcript: str,
        audio_duration: float = 0.0,
    ) -> ChapterDetectionResult:
        """
        Detect chapters in a transcript.

        Parameters
        ----------
        transcript : str
            Full transcript text.
        audio_duration : float
            Total audio duration in seconds (used to estimate chapter
            timestamps from character positions).

        Returns
        -------
        ChapterDetectionResult
        """
        t0 = time.time()

        if not transcript or len(transcript.strip()) < 50:
            return ChapterDetectionResult(processing_time=time.time() - t0)

        sentences = self._split_sentences(transcript)
        if len(sentences) < self.min_chapters * 2:
            # Too short for meaningful chapter detection
            chapter = Chapter(
                chapter_id=1,
                start_char=0,
                end_char=len(transcript),
                title=self._extract_title(sentences[:3]),
                start_time=0.0,
                end_time=audio_duration,
                confidence=1.0,
            )
            return ChapterDetectionResult(
                chapters=[chapter],
                num_chapters=1,
                processing_time=time.time() - t0,
            )

        # Build sliding windows and encode
        windows = self._build_windows(sentences)
        embeddings = self._encode_windows(windows)

        # Compute similarity curve
        sim_curve = self._similarity_curve(embeddings)

        # Detect valleys as chapter boundaries
        boundary_indices = self._detect_valleys(sim_curve)

        # Convert sentence-level boundaries to character positions
        chapters = self._build_chapters(
            sentences, boundary_indices, transcript, audio_duration
        )

        elapsed = time.time() - t0
        logger.info(
            "Chapter detection: %d sentences → %d chapters in %.1fs",
            len(sentences), len(chapters), elapsed,
        )

        return ChapterDetectionResult(
            chapters=chapters,
            num_chapters=len(chapters),
            processing_time=elapsed,
        )

    # ── Internal helpers ──────────────────────────────────────────────────

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        """Split Arabic text into sentences on punctuation marks."""
        # Arabic full stop, comma, semicolon, and Latin period
        for punct in ["۔", "؟", "!"]:
            text = text.replace(punct, ".")
        raw = [s.strip() for s in text.split(".") if s.strip()]
        # Merge very short fragments with the previous sentence
        merged: List[str] = []
        for s in raw:
            if merged and len(s) < 15:
                merged[-1] += " " + s
            else:
                merged.append(s)
        return merged

    def _build_windows(self, sentences: List[str]) -> List[str]:
        """Create overlapping sentence windows."""
        windows = []
        for i in range(0, len(sentences) - self.window_size + 1, self.stride):
            windows.append(" ".join(sentences[i : i + self.window_size]))
        if not windows:
            windows.append(" ".join(sentences))
        return windows

    def _encode_windows(self, windows: List[str]) -> np.ndarray:
        """Encode windows into embeddings."""
        embeddings = np.array([self.encoder.encode_text(w) for w in windows])
        # L2-normalize for cosine similarity via dot product
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8
        return embeddings / norms

    @staticmethod
    def _similarity_curve(embeddings: np.ndarray) -> np.ndarray:
        """Compute cosine similarity between consecutive windows."""
        if len(embeddings) < 2:
            return np.array([1.0])
        return np.dot(embeddings[:-1], embeddings[1:].T).diagonal()

    def _detect_valleys(self, sim_curve: np.ndarray) -> List[int]:
        """
        Find local minima below the valley threshold as chapter boundaries.

        Returns indices into the similarity curve (which map to window
        positions via stride).
        """
        if len(sim_curve) < 3:
            return []

        boundaries = []
        for i in range(1, len(sim_curve) - 1):
            is_local_min = sim_curve[i] < sim_curve[i - 1] and sim_curve[i] < sim_curve[i + 1]
            below_threshold = sim_curve[i] < self.valley_threshold
            if is_local_min and below_threshold:
                boundaries.append(i)

        # If too few boundaries found, relax threshold iteratively
        threshold = self.valley_threshold
        while len(boundaries) < self.min_chapters - 1 and threshold < 1.0:
            threshold += 0.05
            boundaries = []
            for i in range(1, len(sim_curve) - 1):
                is_local_min = sim_curve[i] < sim_curve[i - 1] and sim_curve[i] < sim_curve[i + 1]
                if is_local_min and sim_curve[i] < threshold:
                    boundaries.append(i)

        # If too many boundaries, keep only the deepest valleys
        if len(boundaries) > self.max_chapters - 1:
            scored = [(i, sim_curve[i]) for i in boundaries]
            scored.sort(key=lambda x: x[1])  # lowest similarity first
            boundaries = sorted([i for i, _ in scored[: self.max_chapters - 1]])

        return boundaries

    def _build_chapters(
        self,
        sentences: List[str],
        boundary_indices: List[int],
        transcript: str,
        audio_duration: float,
    ) -> List[Chapter]:
        """Convert sentence-level boundary indices into Chapter objects."""
        # Map window indices to sentence indices
        sent_boundaries = [0]
        for bi in boundary_indices:
            sent_idx = min((bi + 1) * self.stride, len(sentences) - 1)
            sent_boundaries.append(sent_idx)
        sent_boundaries.append(len(sentences))

        # Build character offset map for sentences
        char_offsets = []
        pos = 0
        for s in sentences:
            idx = transcript.find(s, pos)
            if idx == -1:
                idx = pos
            char_offsets.append(idx)
            pos = idx + len(s)

        total_chars = len(transcript)
        chapters = []

        for ci in range(len(sent_boundaries) - 1):
            start_sent = sent_boundaries[ci]
            end_sent = sent_boundaries[ci + 1]

            start_char = char_offsets[start_sent] if start_sent < len(char_offsets) else 0
            if end_sent >= len(char_offsets):
                end_char = total_chars
            else:
                end_char = char_offsets[end_sent]

            # Estimate timestamps from character position ratios
            char_ratio_start = start_char / total_chars if total_chars else 0
            char_ratio_end = end_char / total_chars if total_chars else 1

            chapter_sents = sentences[start_sent:end_sent]
            title = self._extract_title(chapter_sents[:5])

            chapters.append(
                Chapter(
                    chapter_id=ci + 1,
                    start_char=start_char,
                    end_char=end_char,
                    title=title,
                    start_time=char_ratio_start * audio_duration,
                    end_time=char_ratio_end * audio_duration,
                    confidence=0.7,
                )
            )

        return chapters

    @staticmethod
    def _extract_title(candidate_sentences: List[str]) -> str:
        """
        Pick the shortest sentence as a chapter title (heuristic).

        In production, replace with an LLM-based title generator.
        """
        if not candidate_sentences:
            return ""
        # Prefer short, informative sentences
        cleaned = [s.strip() for s in candidate_sentences if len(s.strip()) > 5]
        if not cleaned:
            return candidate_sentences[0][:80]
        return min(cleaned, key=len)[:120]
