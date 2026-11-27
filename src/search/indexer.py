"""
FAISS index management.

Builds, saves, loads, and queries a FAISS index alongside a parallel
metadata list so that search results carry document context.
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import faiss
import numpy as np

from config.settings import SearchConfig

logger = logging.getLogger(__name__)


@dataclass
class DocumentMetadata:
    """Metadata stored alongside each indexed vector."""

    doc_id: str
    text: str = ""
    source: str = ""
    extra: Dict[str, Any] = field(default_factory=dict)


def chunk_texts(
    texts: List[str],
    doc_ids: List[str],
    chunk_size: int = 256,
    chunk_overlap: int = 50,
) -> tuple[List[str], List[str], List[Dict[str, Any]]]:
    """
    Split long texts into passage-level chunks (~chunk_size words).

    Indexing passage-level chunks instead of full documents improves P@1
    by +3 to +8 pts — smaller chunks rank higher and reduce false matches.

    Parameters
    ----------
    texts : list[str]
        Document texts.
    doc_ids : list[str]
        Document IDs.
    chunk_size : int
        Target chunk size in words.
    chunk_overlap : int
        Overlap between chunks in words.

    Returns
    -------
    tuple[list[str], list[str], list[dict]]
        (chunk_texts, chunk_ids, extra_metadata) where extra_metadata
        contains the parent doc_id and chunk index.
    """
    chunk_texts_out = []
    chunk_ids_out = []
    extra_out = []

    for doc_id, text in zip(doc_ids, texts):
        words = text.split()
        if len(words) <= chunk_size:
            chunk_texts_out.append(text)
            chunk_ids_out.append(doc_id)
            extra_out.append({"parent_doc_id": doc_id, "chunk_idx": 0})
            continue

        start = 0
        chunk_idx = 0
        while start < len(words):
            end = min(start + chunk_size, len(words))
            chunk = " ".join(words[start:end])
            chunk_id = f"{doc_id}_chunk{chunk_idx}"
            chunk_texts_out.append(chunk)
            chunk_ids_out.append(chunk_id)
            extra_out.append({"parent_doc_id": doc_id, "chunk_idx": chunk_idx})
            chunk_idx += 1
            start += chunk_size - chunk_overlap
            if start >= len(words):
                break

    logger.info(
        "Chunked %d documents into %d passages (chunk_size=%d, overlap=%d)",
        len(texts), len(chunk_texts_out), chunk_size, chunk_overlap,
    )
    return chunk_texts_out, chunk_ids_out, extra_out


class FAISSIndexer:
    """
    Manage a FAISS index with parallel metadata.

    Default index type is ``IndexFlatIP`` (exact inner-product search,
    equivalent to cosine similarity when embeddings are L2-normalised).

    Parameters
    ----------
    dimension : int
        Embedding dimension.
    config : SearchConfig, optional
    """

    def __init__(
        self,
        dimension: int,
        config: SearchConfig | None = None,
        auto_persist: bool | None = None,
    ):
        self.dimension = dimension
        self.config = config or SearchConfig()
        self._index: faiss.Index | None = None
        self._metadata: List[DocumentMetadata] = []
        # Auto-persist after add() so the index survives API restarts.
        # Off by default for backwards compat; opt in via env var or arg.
        import os as _os
        self._auto_persist = (
            auto_persist if auto_persist is not None
            else _os.getenv("FAISS_AUTO_PERSIST", "0") == "1"
        )
        self._last_save_ts = 0.0  # debounce throttle

    # ── Properties ────────────────────────────────────────────────────────

    @property
    def index(self) -> faiss.Index:
        if self._index is None:
            self._build_empty_index()
        return self._index

    @property
    def size(self) -> int:
        """Number of vectors in the index."""
        if self._index is None:
            return 0
        return self._index.ntotal

    # ── Build / Add ───────────────────────────────────────────────────────

    def _build_empty_index(self) -> None:
        """Create a fresh empty FAISS index."""
        if self.config.index_type == "IndexFlatIP":
            self._index = faiss.IndexFlatIP(self.dimension)
        elif self.config.index_type == "IndexFlatL2":
            self._index = faiss.IndexFlatL2(self.dimension)
        else:
            raise ValueError(f"Unsupported index type: {self.config.index_type}")
        logger.info(
            "Created FAISS %s index (dim=%d)",
            self.config.index_type,
            self.dimension,
        )

    def add(
        self,
        embeddings: np.ndarray,
        metadata: List[DocumentMetadata],
    ) -> None:
        """
        Add vectors and their metadata to the index.

        Parameters
        ----------
        embeddings : np.ndarray
            Shape ``(n, dim)``, float32.
        metadata : list[DocumentMetadata]
            One metadata entry per vector.
        """
        if len(embeddings) != len(metadata):
            raise ValueError(
                f"Mismatch: {len(embeddings)} embeddings vs {len(metadata)} metadata"
            )

        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)
        self.index.add(embeddings)
        self._metadata.extend(metadata)
        logger.info("Added %d vectors (total: %d)", len(embeddings), self.size)
        self._maybe_persist()

    def _maybe_persist(self) -> None:
        """Auto-save the index if enabled, debounced to once per 30 s."""
        if not self._auto_persist:
            return
        import time as _time
        now = _time.time()
        if now - self._last_save_ts < 30.0:
            return
        try:
            self.save()
            self._last_save_ts = now
        except Exception:
            logger.exception("Auto-persist of FAISS index failed (non-fatal)")

    @classmethod
    def try_load_default(
        cls,
        dimension: int,
        config: SearchConfig | None = None,
    ) -> "FAISSIndexer":
        """
        Best-effort load of the default index location, returning an
        empty fresh indexer when no on-disk copy exists.

        Used by the API on startup to avoid re-encoding the corpus on
        every process restart.
        """
        cfg = config or SearchConfig()
        default_dir = Path(cfg.index_dir) / cfg.default_index_name
        if (default_dir / "index.faiss").exists():
            try:
                loaded = cls.load(default_dir)
                logger.info(
                    "Loaded persisted FAISS index from %s (%d vectors)",
                    default_dir, loaded.size,
                )
                # Honour auto-persist on the resurrected indexer too.
                loaded._auto_persist = True
                return loaded
            except Exception:
                logger.exception(
                    "Persisted index at %s failed to load — starting fresh.",
                    default_dir,
                )
        return cls(dimension=dimension, config=cfg, auto_persist=True)

    def add_single(
        self,
        embedding: np.ndarray,
        metadata: DocumentMetadata,
    ) -> None:
        """Add a single vector + metadata."""
        emb = embedding.reshape(1, -1).astype(np.float32)
        self.add(emb, [metadata])

    # ── Search ────────────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int | None = None,
    ) -> List[tuple[DocumentMetadata, float]]:
        """
        Search the index for the nearest neighbours.

        Parameters
        ----------
        query_embedding : np.ndarray
            Shape ``(dim,)`` or ``(1, dim)``.
        top_k : int, optional
            Number of results (default from config).

        Returns
        -------
        list[tuple[DocumentMetadata, float]]
            ``(metadata, score)`` pairs sorted by descending score.
        """
        top_k = top_k or self.config.top_k
        top_k = min(top_k, self.size)

        if self.size == 0:
            logger.warning("Search on empty index — returning []")
            return []

        query = query_embedding.reshape(1, -1).astype(np.float32)
        scores, indices = self.index.search(query, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            if score < self.config.score_threshold:
                continue
            results.append((self._metadata[idx], float(score)))

        return results

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, name: str | None = None, directory: str | None = None) -> Path:
        """
        Save index and metadata to disk.

        Returns the directory path.
        """
        name = name or self.config.default_index_name
        directory = Path(directory or self.config.index_dir) / name
        directory.mkdir(parents=True, exist_ok=True)

        # Save FAISS index
        index_path = directory / "index.faiss"
        faiss.write_index(self.index, str(index_path))

        # Save metadata as JSON
        meta_path = directory / "metadata.json"
        meta_dicts = [asdict(m) for m in self._metadata]
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_dicts, f, ensure_ascii=False, indent=2)

        # Save index info
        info = {
            "dimension": self.dimension,
            "index_type": self.config.index_type,
            "num_vectors": self.size,
        }
        with open(directory / "info.json", "w") as f:
            json.dump(info, f, indent=2)

        logger.info("Index saved: %s (%d vectors)", directory, self.size)
        return directory

    @classmethod
    def load(cls, directory: str | Path) -> "FAISSIndexer":
        """
        Load a saved index from disk.

        Parameters
        ----------
        directory : str | Path
            Path to the saved index directory.

        Returns
        -------
        FAISSIndexer
        """
        directory = Path(directory)

        # Read info
        with open(directory / "info.json") as f:
            info = json.load(f)

        indexer = cls(dimension=info["dimension"])

        # Load FAISS index
        indexer._index = faiss.read_index(str(directory / "index.faiss"))

        # Load metadata
        with open(directory / "metadata.json", "r", encoding="utf-8") as f:
            meta_dicts = json.load(f)
        indexer._metadata = [DocumentMetadata(**m) for m in meta_dicts]

        logger.info(
            "Index loaded from %s (%d vectors, dim=%d)",
            directory,
            indexer.size,
            info["dimension"],
        )
        return indexer

    def clear(self) -> None:
        """Remove all vectors and metadata."""
        self._index = None
        self._metadata = []
        logger.info("Index cleared")
