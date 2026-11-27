"""
Unit tests for Advanced Summarizer module.
"""

import pytest
from src.summarization.advanced_summarizer import AdvancedSummarizer, AdvancedSummaryResult


def test_advanced_summarizer_initialization():
    """Test advanced summarizer initialization."""
    summarizer = AdvancedSummarizer()
    assert summarizer is not None
    assert summarizer.summarizer is not None


def test_summarize_with_style():
    """Test summarization with different styles."""
    summarizer = AdvancedSummarizer()
    text = "هذا نص طويل عن الذكاء الاصطناعي في العالم العربي"

    styles = ["default", "formal", "casual", "executive"]
    for style in styles:
        result = summarizer.summarize(text, style=style)
        assert isinstance(result, AdvancedSummaryResult)
        assert result.style == style
        assert result.summary is not None


def test_summarize_with_format():
    """Test summarization with different formats."""
    summarizer = AdvancedSummarizer()
    text = "هذا نص طويل عن الذكاء الاصطناعي في العالم العربي"

    formats = ["paragraph", "bullet_points", "timeline"]
    for format in formats:
        result = summarizer.summarize(text, format=format)
        assert isinstance(result, AdvancedSummaryResult)
        assert result.format == format


def test_bullet_point_format():
    """Test bullet point format."""
    summarizer = AdvancedSummarizer()
    text = "هذا نص طويل عن الذكاء الاصطناعي في العالم العربي"

    result = summarizer.summarize(text, format="bullet_points")
    assert "•" in result.summary


def test_multi_document_summarization():
    """Test multi-document summarization."""
    summarizer = AdvancedSummarizer()
    documents = [
        "الذكاء الاصطناعي مهم جدا",
        "التعليم يساعد في التطور",
        "التكنولوجيا تغير حياتنا",
    ]

    result = summarizer.summarize_multi_document(documents)

    assert isinstance(result, AdvancedSummaryResult)
    assert result.summary is not None
    assert result.original_length > 0


def test_compression_ratio():
    """Test that summary is shorter than original."""
    summarizer = AdvancedSummarizer()
    text = "هذا نص طويل جدا يحتوي على معلومات كثيرة عن الذكاء الاصطناعي وتطبيقاته في العالم العربي والتحديات التي يواجهها"

    result = summarizer.summarize(text)
    assert result.compression_ratio < 1.0
    assert result.summary_length < result.original_length
