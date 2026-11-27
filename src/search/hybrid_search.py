"""
Hybrid Search Module.

Combines semantic search (FAISS) with keyword search (BM25) for better results.
"""

import logging
from typing import Dict, List, Optional

import numpy as np
from rank_bm25 import BM25Okapi

from src.embeddings.encoder import SemanticEncoder
from src.search.indexer import FAISSIndexer, DocumentMetadata
from src.search.retriever import SearchResult, SearchResults
from src.utils.arabic_text_utils import normalize_arabic

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """
    Cross-encoder re-ranker for multilingual (including Arabic) retrieval.

    Uses a ``sentence-transformers`` CrossEncoder to score each
    ``(query, document)`` pair and returns indices sorted by descending score.

    Falls back to the original ordering if the model cannot be loaded, so the
    surrounding pipeline never crashes because of an offline/missing weights.

    Parameters
    ----------
    model_name : str
        HuggingFace cross-encoder model id. Default is a multilingual
        MS-MARCO cross-encoder that handles Arabic queries.
        Use ``BAAI/bge-reranker-v2-m3`` for best Arabic IR performance.
    """

    # Known good reranker models for Arabic
    RECOMMENDED_MODELS = {
        "default": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
        "arabic_best": "BAAI/bge-reranker-v2-m3",
    }

    def __init__(
        self,
        model_name: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ):
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder  # type: ignore

            self._model = CrossEncoder(self.model_name)
            logger.info("Loaded cross-encoder reranker: %s", self.model_name)
        except Exception as exc:
            logger.warning(
                "Could not load cross-encoder '%s' (%s). Falling back to identity reranking.",
                self.model_name,
                exc,
            )
            self._model = None
        return self._model

    def rerank(self, query: str, documents: List[str], top_k: int = 10) -> List[int]:
        """
        Re-rank ``documents`` for ``query`` and return the indices of the
        top-k highest-scoring documents.
        """
        if not documents:
            return []

        model = self._load()
        if model is None:
            logger.error(
                "Cross-encoder reranker model failed to load; returning identity ranking. "
                "Reranking was requested but cannot be performed."
            )
            from src.utils.observability import record_reranker_load_failed
            record_reranker_load_failed()
            return list(range(min(top_k, len(documents))))

        try:
            pairs = [(query, doc) for doc in documents]
            scores = model.predict(pairs)
            order = np.argsort(-np.asarray(scores))
            return [int(i) for i in order[:top_k]]
        except Exception as exc:
            logger.error("Cross-encoder rerank failed (%s). Falling back to identity ranking.", exc)
            from src.utils.observability import record_reranker_load_failed
            record_reranker_load_failed()
            return list(range(min(top_k, len(documents))))


class HybridSearcher:
    """
    Hybrid search combining semantic and keyword search.

    Parameters
    ----------
    encoder : SemanticEncoder
        Semantic encoder for embeddings.
    alpha : float
        Weight for semantic search (0-1). Keyword weight is 1-alpha.
    use_reranking : bool
        Whether to apply the multilingual cross-encoder re-ranker on top of the
        blended semantic + BM25 candidates. Gracefully falls back to the blend
        ordering if the cross-encoder weights cannot be loaded.
    """

    def __init__(
        self,
        encoder: SemanticEncoder,
        alpha: float = 0.7,
        use_reranking: bool = False,
        reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    ):
        self.encoder = encoder
        self.alpha = alpha
        self.use_reranking = use_reranking
        self.reranker_model = reranker_model
        self.indexer: Optional[FAISSIndexer] = None
        self.bm25: Optional[BM25Okapi] = None
        self.reranker: Optional[CrossEncoderReranker] = None
        self.documents: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self._metadata_by_pos: List[DocumentMetadata] = []

    def index_documents(self, documents: List[str], metadata: List[DocumentMetadata] | None = None):
        """
        Index documents for hybrid search.

        Parameters
        ----------
        documents : list[str]
            List of document texts.
        metadata : list[DocumentMetadata], optional
            Metadata for each document.
        """
        self.documents = documents
        self._metadata_by_pos = []

        # Build FAISS index (semantic search)
        self.indexer = FAISSIndexer(dimension=self.encoder.dimension)
        self.embeddings = np.array([self.encoder.encode_text(doc) for doc in documents])

        for i, (doc, emb) in enumerate(zip(documents, self.embeddings)):
            if metadata and i < len(metadata):
                meta = metadata[i]
                if not meta.text:
                    meta.text = doc
            else:
                meta = DocumentMetadata(doc_id=str(i), text=doc)
            # Always record the document-list position so the searcher can
            # merge semantic + BM25 scores regardless of what doc_id the user
            # provided (string ids, UUIDs, podcast_N, ...).
            meta.extra["pos"] = i
            self._metadata_by_pos.append(meta)
            self.indexer.add_single(emb, meta)

        # Build BM25 index (keyword search)
        # Normalize Arabic text: remove diacritics, unify letter variants
        tokenized_docs = [
            normalize_arabic(doc).split() for doc in documents
        ]
        self.bm25 = BM25Okapi(tokenized_docs)

        # Initialize reranker if enabled
        if self.use_reranking:
            self.reranker = CrossEncoderReranker(model_name=self.reranker_model)

        logger.info(f"Indexed {len(documents)} documents for hybrid search")

    def search(
        self,
        query: str,
        top_k: int = 5,
        alpha: Optional[float] = None,
    ) -> "SearchResults":
        """
        Search using hybrid semantic + keyword search.

        Returns
        -------
        SearchResults
            Ranked search results with combined scores.
        """
        if self.indexer is None or self.bm25 is None:
            raise ValueError("No documents indexed. Call index_documents() first.")

        alpha = alpha if alpha is not None else self.alpha

        n_docs = len(self.documents)

        # Semantic search — returns list[(DocumentMetadata, score)]
        query_embedding = self.encoder.encode_text(query)
        semantic_results = self.indexer.search(query_embedding, top_k=max(top_k * 4, n_docs))

        # Map doc-list position → (metadata, semantic_score). We read the
        # position from ``metadata.extra["pos"]`` which is written at index
        # time — this avoids having to parse ``doc_id`` (which may be a
        # user-supplied string, not an int).
        semantic_by_idx: Dict[int, tuple] = {}
        for meta, score in semantic_results:
            idx = meta.extra.get("pos")
            if idx is None:
                try:
                    idx = int(meta.doc_id)
                except (TypeError, ValueError):
                    continue
            if 0 <= int(idx) < n_docs:
                semantic_by_idx[int(idx)] = (meta, float(score))

        # Keyword search — one BM25 score per document index
        tokenized_query = normalize_arabic(query).split()
        bm25_scores = self.bm25.get_scores(tokenized_query)

        # Combine scores on the integer doc index (consistent key type).
        # For documents that didn't appear in the semantic top-k we fall back
        # to the metadata captured at index time so user-supplied fields
        # (source, extra, doc_id) survive into the final results.
        combined: Dict[int, Dict] = {}
        for idx in range(n_docs):
            if idx in semantic_by_idx:
                sem_meta, sem_score = semantic_by_idx[idx]
            else:
                sem_meta = self._metadata_by_pos[idx]
                sem_score = 0.0
            combined[idx] = {
                "semantic_score": sem_score,
                "keyword_score": float(bm25_scores[idx]) if idx < len(bm25_scores) else 0.0,
                "combined_score": 0.0,
                "metadata": sem_meta,
            }

        # Normalize then blend
        semantic_max = max(s["semantic_score"] for s in combined.values()) or 1.0
        keyword_max = max(s["keyword_score"] for s in combined.values()) or 1.0
        for scores in combined.values():
            norm_sem = scores["semantic_score"] / semantic_max if semantic_max > 0 else 0.0
            norm_kw = scores["keyword_score"] / keyword_max if keyword_max > 0 else 0.0
            scores["combined_score"] = alpha * norm_sem + (1 - alpha) * norm_kw

        sorted_items = sorted(
            combined.items(),
            key=lambda x: x[1]["combined_score"],
            reverse=True,
        )

        # Cross-encoder rerank on the top candidates, if enabled
        if self.use_reranking and self.reranker:
            pool = sorted_items[: max(top_k * 2, top_k)]
            pool_docs = [self.documents[idx] for idx, _ in pool]
            reranked = self.reranker.rerank(query, pool_docs, top_k=len(pool))
            sorted_items = [pool[i] for i in reranked] + [
                item for i, item in enumerate(pool) if i not in reranked
            ]

        results = []
        for idx, scores in sorted_items[:top_k]:
            meta = scores["metadata"]
            results.append(
                SearchResult(
                    doc_id=meta.doc_id,
                    text=self.documents[idx],
                    score=scores["combined_score"],
                    rank=len(results) + 1,
                    source=meta.source,
                )
            )

        return SearchResults(
            query=query,
            results=results,
            total_indexed=n_docs,
            search_time=0.0,
        )


def expand_query(query: str, expansion_terms: List[str] | None = None) -> str:
    """
    Expand query with additional terms for better search.

    **Strategy**:
    - If expansion_terms provided: append them directly
    - Otherwise: auto-expand using Arabic synonym dictionary

    **Parameters**
    ----------
    query : str
        Original query (Arabic or English).
    expansion_terms : list[str], optional
        Custom expansion terms to append.

    **Returns**
    -------
    str
        Expanded query with additional terms.

    **Example**
    -------
    >>> expand_query("طب")  # "medicine"
    "طب الطب الحديث الممارسة الطبية"
    """
    # Arabic synonym dictionary for common retrieval terms
    ARABIC_SYNONYMS = {
        # Medical/Health
        "طب": ["الطب", "الطب الحديث", "الممارسة الطبية"],
        "مرض": ["المرض", "الإصابة", "العلة"],
        "علاج": ["المعالجة", "العلاج الطبي", "الشفاء"],
        
        # General
        "نجاح": ["الإنجاز", "التوفيق", "الفوز"],
        "فشل": ["الإخفاق", "الفشل الذريع"],
        "جيد": ["ممتاز", "رائع", "حسن"],
        "سيء": ["وخيم", "سوء", "قبيح"],
        
        # Technology
        "برمجة": ["الحاسوب", "البرمجيات", "الكود"],
        "ذكاء": ["الذكاء الاصطناعي", "التعلم الآلي"],
        "بيانات": ["البيانات الكبيرة", "معلومات"],
    }

    expanded = [query]

    # Add provided expansion terms
    if expansion_terms:
        expanded.extend(expansion_terms)

    # Auto-expand with synonyms if available
    for word in query.split():
        if word in ARABIC_SYNONYMS:
            expanded.extend(ARABIC_SYNONYMS[word])

    # Remove duplicates while preserving order
    seen = set()
    result = []
    for term in expanded:
        if term not in seen:
            result.append(term)
            seen.add(term)

    return " ".join(result)
