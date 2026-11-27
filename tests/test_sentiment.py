"""
Unit tests for Sentiment Analysis module.
"""

import pytest
from src.advanced.sentiment import SentimentAnalyzer, SentimentResult


def test_sentiment_analyzer_initialization():
    """Test sentiment analyzer initialization."""
    analyzer = SentimentAnalyzer()
    assert analyzer.model_name == "aubmindlab/bert-base-arabertv2"
    assert analyzer._model is None


def test_sentiment_analysis():
    """Test sentiment analysis of text."""
    analyzer = SentimentAnalyzer()
    text = "هذا مشروع ممتاز ومفيد جدا"

    result = analyzer.analyze_sentiment(text)

    assert isinstance(result, SentimentResult)
    assert result.sentiment in ["positive", "negative", "neutral"]
    assert 0 <= result.confidence <= 1
    assert result.processing_time >= 0


def test_sentiment_positive():
    """Test positive sentiment detection."""
    analyzer = SentimentAnalyzer()
    text = "هذا مشروع ممتاز"

    result = analyzer.analyze_sentiment(text)
    assert result.sentiment in ["positive", "neutral"]


def test_sentiment_negative():
    """Test negative sentiment detection."""
    analyzer = SentimentAnalyzer()
    text = "هذا مشروع سيء وفاشل"

    result = analyzer.analyze_sentiment(text)
    assert result.sentiment in ["negative", "neutral"]


def test_emotion_timeline():
    """Test emotion timeline analysis."""
    analyzer = SentimentAnalyzer()
    text = "هذا مشروع ممتاز لكن هناك بعض المشاكل"

    segments = analyzer.analyze_emotion_timeline(text, segment_duration=30.0)

    assert segments is not None
    assert len(segments) > 0
    for segment in segments:
        assert segment.emotion in ["positive", "negative", "neutral"]
        assert segment.start_time >= 0
        assert segment.end_time > segment.start_time


def test_emotion_trend():
    """Test emotion trend analysis."""
    analyzer = SentimentAnalyzer()
    text = "ممتاز ممتاز سيء سيء ممتاز"

    segments = analyzer.analyze_emotion_timeline(text)
    trend = analyzer.get_emotion_trend(segments)

    assert isinstance(trend, dict)
    if trend:
        for emotion, ratio in trend.items():
            assert emotion in ["positive", "negative", "neutral"]
            assert 0 <= ratio <= 1
