"""
Topic Modeling Module.

Supports two modes:
- `lda` (default for tests/lightweight environments)
- `bertopic` (when optional dependencies are installed)
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

try:
    from bertopic import BERTopic

    BERTOPIC_AVAILABLE = True
except Exception:
    BERTopic = None
    BERTOPIC_AVAILABLE = False

from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

from src.utils.arabic_text_utils import normalize_arabic_for_wer

# Minimal Arabic stopword list — the most frequent function words that
# otherwise dominate LDA topics on transcripts.  Kept small on purpose;
# anything more aggressive should come from a proper stopword resource.
_ARABIC_STOPWORDS = [
    "في", "من", "على", "إلى", "عن", "مع", "هذا", "هذه", "ذلك", "تلك",
    "هو", "هي", "هم", "هن", "أنت", "أنا", "نحن", "كان", "كانت", "يكون",
    "أن", "إن", "أو", "لا", "ما", "لم", "لن", "قد", "كل", "بعض",
    "ثم", "كما", "بين", "حتى", "إذا", "لكن", "غير", "نفس", "كذلك", "أيضا",
    "هنا", "هناك", "أين", "متى", "كيف", "ماذا", "لماذا", "الذي", "التي", "الذين",
]


@dataclass
class Topic:
    """Represents a detected topic."""

    topic_id: int
    keywords: List[str]
    weight: float
    description: str = ""


@dataclass
class TopicModelingResult:
    """Result from topic modeling."""

    topics: List[Topic]
    document_topic_distribution: List[List[float]]
    dominant_topic: int
    processing_time: float
    topic_model: Optional[object] = None


class TopicModeler:
    """
    Topic modeler with a lightweight LDA fallback.
    """

    def __init__(
        self,
        n_topics: int = 5,
        method: str = "bertopic",
        embedding_model: str = "sentence-transformers/LaBSE",
        language: str = "ar",
        min_topic_size: int = 2,
    ):
        self.n_topics = n_topics
        self.method = method
        self.embedding_model = embedding_model
        self.language = language
        self.min_topic_size = min_topic_size
        self._model = None
        self._vectorizer = None

    def fit_transform(self, documents: List[str]) -> TopicModelingResult:
        """
        Fit topic model and return topic assignments.
        """
        import time

        t0 = time.time()
        docs = [d for d in (documents or []) if (d or "").strip()]

        if not docs:
            return TopicModelingResult(
                topics=[],
                document_topic_distribution=[],
                dominant_topic=-1,
                processing_time=time.time() - t0,
                topic_model=None,
            )

        if self.method == "bertopic" and BERTOPIC_AVAILABLE:
            return self._fit_bertopic(docs, t0)

        return self._fit_lda(docs, t0)

    def _fit_lda(self, documents: List[str], t0: float) -> TopicModelingResult:
        """Fit classical LDA for robust, dependency-light topic modeling."""
        n_topics = max(1, int(self.n_topics))
        # Arabic-aware vectoriser:
        # - normalise diacritics and alef variants so "تكنولوجيا" and
        #   "تِكْنُولُوجْيَا" collapse to the same vocab entry
        # - filter the most frequent Arabic function words so they don't
        #   dominate the top-5 keyword lists
        self._vectorizer = CountVectorizer(
            max_df=0.95,
            min_df=1,
            preprocessor=normalize_arabic_for_wer,
            stop_words=_ARABIC_STOPWORDS,
        )
        dtm = self._vectorizer.fit_transform(documents)

        self._model = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            learning_method="batch",
        )
        doc_topic = self._model.fit_transform(dtm)

        feature_names = np.array(self._vectorizer.get_feature_names_out())
        topics: List[Topic] = []
        topic_weights = doc_topic.mean(axis=0)
        for i, comp in enumerate(self._model.components_):
            top_idx = np.argsort(comp)[::-1][:5]
            keywords = feature_names[top_idx].tolist() if len(feature_names) > 0 else [f"topic_{i}"]
            topics.append(
                Topic(
                    topic_id=i,
                    keywords=keywords,
                    weight=float(topic_weights[i]) if i < len(topic_weights) else 0.0,
                    description=f"Topic {i}: {', '.join(keywords[:3])}",
                )
            )

        dominant_topic = int(np.argmax(topic_weights)) if len(topic_weights) > 0 else -1

        return TopicModelingResult(
            topics=topics,
            document_topic_distribution=doc_topic.tolist(),
            dominant_topic=dominant_topic,
            processing_time=time.time() - t0,
            topic_model=self._model,
        )

    def _fit_bertopic(self, documents: List[str], t0: float) -> TopicModelingResult:
        """Fit BERTopic when dependencies are available."""
        try:
            self._model = BERTopic(
                nr_topics=self.n_topics,
                min_topic_size=self.min_topic_size,
                embedding_model=self.embedding_model,
                language=self.language,
                calculate_probabilities=True,
                verbose=False,
            )
            topic_ids, probabilities = self._model.fit_transform(documents)
            info = self._model.get_topic_info()

            topics: List[Topic] = []
            for _, row in info.iterrows():
                topic_id = int(row["Topic"])
                if topic_id == -1:
                    continue
                words = self._model.get_topic(topic_id) or []
                keywords = [w for w, _ in words[:5]] or [f"topic_{topic_id}"]
                topics.append(
                    Topic(
                        topic_id=topic_id,
                        keywords=keywords,
                        weight=float(row.get("Count", 0)) / max(len(documents), 1),
                        description=f"Topic {topic_id}: {', '.join(keywords[:3])}",
                    )
                )

            if probabilities is not None and len(probabilities) > 0:
                doc_topic = probabilities.tolist()
                dominant_topic = int(np.argmax(np.mean(probabilities, axis=0)))
            else:
                doc_topic = [[0.0 for _ in range(max(self.n_topics, 1))] for _ in documents]
                dominant_topic = topic_ids[0] if topic_ids else -1

            return TopicModelingResult(
                topics=topics,
                document_topic_distribution=doc_topic,
                dominant_topic=dominant_topic,
                processing_time=time.time() - t0,
                topic_model=self._model,
            )
        except Exception as exc:
            logger.warning("BERTopic failed (%s). Falling back to LDA.", exc)
            return self._fit_lda(documents, t0)

    def get_topic_for_document(self, document: str, model: Optional[object] = None) -> Tuple[int, float]:
        """
        Predict dominant topic for a single document.
        """
        model = model or self._model
        if model is None:
            return -1, 0.0

        try:
            if isinstance(model, LatentDirichletAllocation) and self._vectorizer is not None:
                dist = model.transform(self._vectorizer.transform([document]))[0]
                topic_id = int(np.argmax(dist))
                return topic_id, float(dist[topic_id])
            if BERTOPIC_AVAILABLE and isinstance(model, BERTopic):
                topics, probs = model.transform([document])
                topic_id = int(topics[0]) if topics else -1
                confidence = float(max(probs[0])) if probs is not None and len(probs) > 0 else 0.0
                return topic_id, confidence
        except Exception:
            pass
        return -1, 0.0

    def get_topic_sizes(self, model: Optional[object] = None) -> Dict[int, int]:
        """
        Return document counts per topic when available.
        """
        model = model or self._model
        if model is None:
            return {}
        if BERTOPIC_AVAILABLE and isinstance(model, BERTopic):
            info = model.get_topic_info()
            return {
                int(row["Topic"]): int(row["Count"])
                for _, row in info.iterrows()
                if int(row["Topic"]) != -1
            }
        return {}

    def reduce_topics(self, nr_topics: Optional[int] = None, model: Optional[object] = None) -> None:
        """
        Reduce topics for BERTopic (no-op for LDA fallback).
        """
        model = model or self._model
        if BERTOPIC_AVAILABLE and isinstance(model, BERTopic):
            try:
                model.reduce_topics(documents=None, nr_topics=nr_topics or max(1, self.n_topics // 2))
            except Exception as exc:
                logger.warning("Topic reduction failed: %s", exc)

    def get_topic_hierarchy(self, model: Optional[object] = None) -> Optional[Dict]:
        """
        Return hierarchical topic info when available.
        """
        model = model or self._model
        if BERTOPIC_AVAILABLE and isinstance(model, BERTopic):
            try:
                if hasattr(model, "get_hierarchical_topics"):
                    return model.get_hierarchical_topics()
            except Exception:
                return None
        return None

    def get_dominant_topic(self, document: str, topics: List[Topic]) -> int:
        """
        Keyword-overlap dominant topic helper.
        """
        doc_words = set((document or "").split())
        scores = []
        for topic in topics:
            overlap = len(doc_words.intersection(set(topic.keywords)))
            score = overlap / len(topic.keywords) if topic.keywords else 0
            scores.append(score)
        return int(np.argmax(scores)) if scores else 0

    def visualize_topics(self, topics: List[Topic]) -> Dict[str, List[str]]:
        """
        Get visualization-ready topic data.
        """
        return {
            "topic_ids": [t.topic_id for t in topics],
            "keywords": [", ".join(t.keywords) for t in topics],
            "weights": [t.weight for t in topics],
        }
