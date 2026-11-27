"""
Tests for the end-to-end Pipeline module.
"""

import pytest
import numpy as np


class TestPipelineResult:
    """Tests for PipelineResult dataclass."""

    def test_total_time(self):
        from src.pipeline.audio_pipeline import PipelineResult
        result = PipelineResult(
            timings={"asr": 2.0, "summarization": 1.5, "embedding": 0.3}
        )
        assert result.total_time == pytest.approx(3.8)

    def test_empty_transcription(self):
        from src.pipeline.audio_pipeline import PipelineResult
        result = PipelineResult()
        assert result.transcription_text == ""
        assert result.summary_text == ""

    def test_transcription_text(self):
        from src.pipeline.audio_pipeline import PipelineResult
        from src.asr.transcriber import TranscriptionResult
        result = PipelineResult(
            transcription=TranscriptionResult(text="مرحبا بالعالم")
        )
        assert result.transcription_text == "مرحبا بالعالم"


class TestArabicAudioPipeline:
    """Tests for ArabicAudioPipeline initialisation."""

    def test_init_default(self):
        from src.pipeline.audio_pipeline import ArabicAudioPipeline
        pipeline = ArabicAudioPipeline()
        assert pipeline.config is not None
        # Should not have loaded any models yet
        assert pipeline._transcriber is None
        assert pipeline._summarizer is None
        assert pipeline._encoder is None

    def test_init_custom_config(self):
        from src.pipeline.audio_pipeline import ArabicAudioPipeline
        from config.settings import PipelineConfig
        config = PipelineConfig(enable_summarization=False)
        pipeline = ArabicAudioPipeline(config=config)
        assert pipeline.config.enable_summarization is False


class TestBatchProcessor:
    """Tests for BatchProcessor."""

    def test_empty_report(self):
        from src.pipeline.batch_processor import BatchProcessor
        processor = BatchProcessor()
        report = processor.get_summary_report()
        assert report["status"] == "no results"
