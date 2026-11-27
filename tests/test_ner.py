"""
Unit tests for NER module.
"""

import pytest
from src.advanced.ner import ArabicNER, NERResult


def test_ner_initialization():
    """Test NER module initialization."""
    ner = ArabicNER()
    assert ner.model_name == "aubmindlab/bert-base-arabertv2"
    assert ner._model is None


def test_ner_extract_entities():
    """Test entity extraction from text."""
    ner = ArabicNER()
    text = "ذهب محمد إلى الرياض"
    result = ner.extract_entities(text)

    assert isinstance(result, NERResult)
    assert result.entities is not None
    assert result.entity_counts is not None
    assert result.processing_time >= 0


def test_ner_filter_entities():
    """Test filtering entities by label."""
    ner = ArabicNER()
    text = "ذهب محمد إلى الرياض"
    result = ner.extract_entities(text)

    if result.entities:
        filtered = ner.filter_entities(result.entities, ["PERSON"])
        assert all(e.label == "PERSON" for e in filtered)


def test_ner_highlight_entities():
    """Test entity highlighting in text."""
    ner = ArabicNER()
    text = "ذهب محمد إلى الرياض"
    result = ner.extract_entities(text)

    if result.entities:
        highlighted = ner.highlight_entities(text, result.entities)
        assert "<span" in highlighted
        assert "</span>" in highlighted
