"""
End-to-End Arabic Audio Pipeline.

Orchestrates: audio → transcribe → summarize → embed → index/search.
Each stage records its timing for profiling.
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from config.settings import PipelineConfig
from src.asr.transcriber import Transcriber, TranscriptionResult
from src.summarization.summarizer import Summarizer, SummaryResult
from src.embeddings.encoder import SemanticEncoder
from src.search.retriever import SemanticRetriever, SearchResults
from src.search.indexer import DocumentMetadata

logger = logging.getLogger(__name__)


@dataclass
class PipelineResult:
    """Full result from processing an audio file through the pipeline."""

    audio_path: str = ""
    transcription: TranscriptionResult | None = None
    summary: SummaryResult | None = None
    embedding: np.ndarray | None = None
    indexed: bool = False
    doc_id: str = ""

    # Timing per stage (seconds)
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        return sum(self.timings.values())

    @property
    def transcription_text(self) -> str:
        return self.transcription.text if self.transcription else ""

    @property
    def summary_text(self) -> str:
        return self.summary.summary if self.summary else ""


class ArabicAudioPipeline:
    """
    Full orchestrator for the Arabic Audio Understanding system.

    Parameters
    ----------
    config : PipelineConfig, optional
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        self._transcriber: Transcriber | None = None
        self._summarizer: Summarizer | None = None
        self._encoder: SemanticEncoder | None = None
        self._retriever: SemanticRetriever | None = None
        self._doc_counter = 0

    # ── Lazy-loaded components ────────────────────────────────────────────

    @property
    def transcriber(self) -> Transcriber:
        if self._transcriber is None:
            self._transcriber = Transcriber(config=self.config.asr)
        return self._transcriber

    @property
    def summarizer(self) -> Summarizer:
        if self._summarizer is None:
            self._summarizer = Summarizer(config=self.config.summarization)
        return self._summarizer

    @property
    def encoder(self) -> SemanticEncoder:
        if self._encoder is None:
            self._encoder = SemanticEncoder(config=self.config.embedding)
        return self._encoder

    @property
    def retriever(self) -> SemanticRetriever:
        if self._retriever is None:
            self._retriever = SemanticRetriever(
                encoder=self.encoder,
                config=self.config.search,
            )
        return self._retriever

    # ── Core Pipeline ─────────────────────────────────────────────────────

    def process_audio(
        self,
        audio_path: str | Path,
        doc_id: str | None = None,
    ) -> PipelineResult:
        """
        Process a single audio file through the full pipeline.

        Steps: transcribe → summarize → embed → (optionally) index.

        Parameters
        ----------
        audio_path : str | Path
        doc_id : str, optional
            Document identifier. Auto-generated if not provided.

        Returns
        -------
        PipelineResult
        """
        audio_path = Path(audio_path)
        if doc_id is None:
            self._doc_counter += 1
            doc_id = f"doc_{self._doc_counter:04d}"

        result = PipelineResult(audio_path=str(audio_path), doc_id=doc_id)

        # Stage 1: ASR
        logger.info("Pipeline [%s] — Stage 1: Transcription", doc_id)
        t0 = time.time()
        result.transcription = self.transcriber.transcribe_file(audio_path)
        result.timings["asr"] = time.time() - t0

        if not result.transcription_text:
            logger.warning("Empty transcription for %s", audio_path)
            return result

        # Stage 2: Summarization
        if self.config.enable_summarization:
            logger.info("Pipeline [%s] — Stage 2: Summarization", doc_id)
            t0 = time.time()
            result.summary = self.summarizer.summarize(result.transcription_text)
            result.timings["summarization"] = time.time() - t0

        # Stage 3: Embedding
        logger.info("Pipeline [%s] — Stage 3: Embedding", doc_id)
        t0 = time.time()
        result.embedding = self.encoder.encode_text(result.transcription_text)
        result.timings["embedding"] = time.time() - t0

        # Stage 4: Indexing
        if self.config.enable_search_indexing:
            logger.info("Pipeline [%s] — Stage 4: Indexing", doc_id)
            t0 = time.time()
            self.retriever.index_single(
                doc_id=doc_id,
                text=result.transcription_text,
                source=str(audio_path),
            )
            result.indexed = True
            result.timings["indexing"] = time.time() - t0

        logger.info(
            "Pipeline [%s] complete: %.1fs total "
            "(ASR=%.1fs, Sum=%.1fs, Emb=%.1fs, Idx=%.1fs)",
            doc_id,
            result.total_time,
            result.timings.get("asr", 0),
            result.timings.get("summarization", 0),
            result.timings.get("embedding", 0),
            result.timings.get("indexing", 0),
        )
        return result

    def search(self, query: str, top_k: int | None = None) -> SearchResults:
        """Search the indexed documents by text query."""
        return self.retriever.search(query, top_k)

    def search_by_audio(
        self, audio_path: str | Path, top_k: int | None = None
    ) -> SearchResults:
        """Search by audio: transcribe first, then search."""
        return self.retriever.search_by_audio(audio_path, top_k)

    def save_index(self, name: str | None = None) -> Path:
        """Save the search index."""
        return self.retriever.save_index(name)

    def load_index(self, directory: str | Path) -> None:
        """Load a pre-built search index."""
        self.retriever.load_index(directory)
