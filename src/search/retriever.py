"""
Semantic retriever: encode query → search FAISS → return ranked results.

Supports both text queries and audio queries (transcribe first, then search).
"""

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from config.settings import SearchConfig, EmbeddingConfig
from src.embeddings.encoder import SemanticEncoder
from src.search.indexer import FAISSIndexer, DocumentMetadata

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """A single search hit."""

    doc_id: str
    text: str
    score: float
    rank: int
    source: str = ""


@dataclass
class SearchResults:
    """Container for a list of search hits."""

    query: str
    results: List[SearchResult] = field(default_factory=list)
    total_indexed: int = 0
    search_time: float = 0.0

    @property
    def num_results(self) -> int:
        return len(self.results)


class SemanticRetriever:
    """
    End-to-end semantic retriever.

    Combines a ``SemanticEncoder`` with a ``FAISSIndexer`` to provide
    a search interface that accepts raw text (or audio) queries.

    Parameters
    ----------
    encoder : SemanticEncoder, optional
    indexer : FAISSIndexer, optional
        If None, a new empty indexer is created when needed.
    config : SearchConfig, optional
    """

    def __init__(
        self,
        encoder: SemanticEncoder | None = None,
        indexer: FAISSIndexer | None = None,
        config: SearchConfig | None = None,
    ):
        self.config = config or SearchConfig()
        self._encoder = encoder
        self._indexer = indexer

    @property
    def encoder(self) -> SemanticEncoder:
        if self._encoder is None:
            self._encoder = SemanticEncoder()
        return self._encoder

    @property
    def indexer(self) -> FAISSIndexer:
        if self._indexer is None:
            self._indexer = FAISSIndexer(dimension=self.encoder.dimension, config=self.config)
        return self._indexer

    # ── Indexing ──────────────────────────────────────────────────────────

    def index_documents(
        self,
        doc_ids: List[str],
        texts: List[str],
        sources: List[str] | None = None,
    ) -> int:
        """
        Encode and index a batch of documents.

        Parameters
        ----------
        doc_ids : list[str]
        texts : list[str]
        sources : list[str], optional

        Returns
        -------
        int
            Number of documents indexed.
        """
        sources = sources or [""] * len(texts)
        logger.info("Indexing %d documents …", len(texts))

        embeddings = self.encoder.encode_texts(texts)
        metadata = [
            DocumentMetadata(doc_id=did, text=txt, source=src)
            for did, txt, src in zip(doc_ids, texts, sources)
        ]
        self.indexer.add(embeddings, metadata)
        return len(texts)

    def index_single(self, doc_id: str, text: str, source: str = "") -> None:
        """Index a single document."""
        embedding = self.encoder.encode_text(text)
        meta = DocumentMetadata(doc_id=doc_id, text=text, source=source)
        self.indexer.add_single(embedding, meta)

    # ── Searching ─────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int | None = None,
    ) -> SearchResults:
        """
        Search for documents similar to a text query.

        Parameters
        ----------
        query : str
            Text query.
        top_k : int, optional

        Returns
        -------
        SearchResults
        """
        top_k = top_k or self.config.top_k
        start = time.time()

        query_embedding = self.encoder.encode_text(query)
        raw_results = self.indexer.search(query_embedding, top_k)

        results = [
            SearchResult(
                doc_id=meta.doc_id,
                text=meta.text,
                score=score,
                rank=i + 1,
                source=meta.source,
            )
            for i, (meta, score) in enumerate(raw_results)
        ]

        elapsed = time.time() - start
        search_results = SearchResults(
            query=query,
            results=results,
            total_indexed=self.indexer.size,
            search_time=elapsed,
        )

        logger.info(
            "Search: '%s' → %d results in %.3fs",
            query[:50],
            len(results),
            elapsed,
        )
        return search_results

    def search_by_audio(
        self,
        audio_path: str | Path,
        top_k: int | None = None,
    ) -> SearchResults:
        """
        Search by audio: transcribe the audio, then search by text.

        Parameters
        ----------
        audio_path : str | Path
        top_k : int, optional

        Returns
        -------
        SearchResults
        """
        from src.asr.transcriber import Transcriber

        transcriber = Transcriber()
        result = transcriber.transcribe_file(audio_path)
        logger.info("Audio query transcribed: '%s'", result.text[:80])
        return self.search(result.text, top_k)

    # ── Persistence ───────────────────────────────────────────────────────

    def save_index(self, name: str | None = None) -> Path:
        """Save the FAISS index to disk."""
        return self.indexer.save(name)

    def load_index(self, directory: str | Path) -> None:
        """Load a FAISS index from disk."""
        self._indexer = FAISSIndexer.load(directory)
