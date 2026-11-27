"""
Unit tests for Topic Modeling module.
"""

import pytest
from src.advanced.topic_modeling import TopicModeler, Topic, TopicModelingResult


def test_topic_modeler_initialization():
    """Test topic modeler initialization."""
    modeler = TopicModeler(n_topics=5, method="lda")
    assert modeler.n_topics == 5
    assert modeler.method == "lda"
    assert modeler._model is None


def test_topic_extraction():
    """Test topic extraction from documents."""
    modeler = TopicModeler(n_topics=3, method="lda")
    documents = [
        "الذكاء الاصطناعي مهم جدا في عصرنا الحالي",
        "التعليم يساعد في تطوير المجتمع",
        "التكنولوجيا تغير حياتنا بشكل كبير",
    ]

    result = modeler.fit_transform(documents)

    assert isinstance(result, TopicModelingResult)
    assert result.topics is not None
    assert len(result.topics) <= 3
    assert result.processing_time >= 0


def test_topic_keywords():
    """Test that topics have keywords."""
    modeler = TopicModeler(n_topics=2, method="lda")
    documents = ["الذكاء الاصطناعي مهم جدا", "التعليم يساعد في التطور"]

    result = modeler.fit_transform(documents)

    if result.topics:
        for topic in result.topics:
            assert topic.keywords is not None
            assert len(topic.keywords) > 0
            assert topic.weight > 0


def test_document_topic_distribution():
    """Test document-topic distribution."""
    modeler = TopicModeler(n_topics=3, method="lda")
    documents = ["doc1", "doc2"]

    result = modeler.fit_transform(documents)

    assert len(result.document_topic_distribution) == len(documents)
    if result.document_topic_distribution:
        for dist in result.document_topic_distribution:
            assert len(dist) == 3
            assert all(0 <= p <= 1 for p in dist)


def test_topic_visualization():
    """Test topic visualization data."""
    modeler = TopicModeler(n_topics=2, method="lda")
    documents = ["test document"]
    result = modeler.fit_transform(documents)

    viz_data = modeler.visualize_topics(result.topics)

    assert "topic_ids" in viz_data
    assert "keywords" in viz_data
    assert "weights" in viz_data
    assert len(viz_data["topic_ids"]) == len(result.topics)
