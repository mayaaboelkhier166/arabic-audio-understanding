"""
Tests for the Summarization module.
"""

import pytest


class TestTextPreprocessor:
    """Tests for src.summarization.preprocessor.TextPreprocessor."""

    def test_clean_removes_urls(self):
        from src.summarization.preprocessor import TextPreprocessor
        pp = TextPreprocessor()
        text = "زيارة الموقع https://example.com للمزيد"
        cleaned = pp.clean(text)
        assert "https" not in cleaned

    def test_clean_collapses_whitespace(self):
        from src.summarization.preprocessor import TextPreprocessor
        pp = TextPreprocessor()
        text = "كلمة   أولى    كلمة   ثانية"
        cleaned = pp.clean(text)
        assert "   " not in cleaned

    def test_truncate_short_text(self):
        from src.summarization.preprocessor import TextPreprocessor
        pp = TextPreprocessor(max_input_length=100)
        text = "هذا نص قصير"
        assert pp.truncate(text) == text

    def test_truncate_long_text(self):
        from src.summarization.preprocessor import TextPreprocessor
        pp = TextPreprocessor(max_input_length=5)
        text = "كلمة واحد اثنين ثلاثة أربعة خمسة ستة سبعة"
        truncated = pp.truncate(text)
        assert len(truncated.split()) == 5

    def test_chunk_text_short(self):
        from src.summarization.preprocessor import TextPreprocessor
        pp = TextPreprocessor(chunk_size=100)
        text = "نص قصير جداً"
        chunks = pp.chunk_text(text)
        assert len(chunks) == 1

    def test_chunk_text_long(self):
        from src.summarization.preprocessor import TextPreprocessor
        pp = TextPreprocessor(chunk_size=5, chunk_overlap=1)
        words = ["كلمة"] * 20
        text = " ".join(words)
        chunks = pp.chunk_text(text)
        assert len(chunks) > 1

    def test_clean_removes_asr_repetition_loops(self):
        from src.summarization.preprocessor import TextPreprocessor
        pp = TextPreprocessor()
        text = "I ate fast food. hahahaha hahahaha hahahaha hahahaha final weight."
        cleaned = pp.clean(text)
        assert "final weight" in cleaned
        assert cleaned.count("hahahaha") <= 2


class TestSummarizerQualityGates:
    """Tests for safe fallback behavior around noisy ASR transcripts."""

    def test_english_input_uses_safe_extractive_summary(self):
        from src.summarization.summarizer import Summarizer
        summarizer = Summarizer(model_id="fast-extractive-ar")
        text = (
            "I ate junk food for thirty days. I walked ten thousand steps every day. "
            "At the end I checked my weight and compared it with day one."
        )
        result = summarizer.summarize(text)
        assert "junk food" in result.summary
        assert "I walked" in result.summary

    def test_repetitive_input_does_not_return_repetition_as_summary(self):
        from src.summarization.summarizer import Summarizer
        summarizer = Summarizer(model_id="fast-extractive-ar")
        text = "هههههههههههه هههههههههههه هههههههههههه هههههههههههه"
        result = summarizer.summarize(text)
        assert "هههه" not in result.summary
        assert result.summary


class TestSummarizationModels:
    """Tests for src.summarization.models factory."""

    def test_create_arat5(self):
        from src.summarization.models import create_summarizer, AraT5Summarizer
        model = create_summarizer("malmarjeh/t5-arabic-text-summarization")
        assert isinstance(model, AraT5Summarizer)

    def test_create_mt5(self):
        from src.summarization.models import create_summarizer, MT5Summarizer
        model = create_summarizer("ahmed0189/mT5-Arabic-text-summarization")
        assert isinstance(model, MT5Summarizer)

    def test_create_arabart(self):
        from src.summarization.models import create_summarizer, AraBARTSummarizer
        model = create_summarizer("abdalrahmanshahrour/arabartsummarization")
        assert isinstance(model, AraBARTSummarizer)

    def test_create_fast_extractive(self):
        from src.summarization.models import create_summarizer, EfficientExtractiveSummarizer
        model = create_summarizer("fast-extractive-ar")
        assert isinstance(model, EfficientExtractiveSummarizer)


class TestSummaryResult:
    """Tests for the SummaryResult dataclass."""

    def test_compression_ratio(self):
        from src.summarization.summarizer import SummaryResult
        result = SummaryResult(
            summary="ملخص",
            original_length=100,
            summary_length=20,
        )
        assert result.compression_ratio == pytest.approx(0.2)

    def test_compression_ratio_zero(self):
        from src.summarization.summarizer import SummaryResult
        result = SummaryResult(summary="", original_length=0, summary_length=0)
        assert result.compression_ratio == 0.0


# ── End-to-end smoke test (requires HF_TOKEN) ─────────────────────────────

import os as _os

_e2e_skip = pytest.mark.skipif(
    not _os.getenv("HF_TOKEN"),
    reason="HF_TOKEN not set — XL-Sum requires authentication",
)


@_e2e_skip
class TestSummarizationE2E:
    """Summarization E2E smoke test: ROUGE-1 >= 0.20 on XL-Sum Arabic."""

    @pytest.fixture(scope="class")
    def summarizer(self):
        from src.summarization.models import create_summarizer
        from config.settings import SummarizationConfig
        config = SummarizationConfig()
        model = create_summarizer(config.ARAT5, config=config)
        model.load()
        return model

    @pytest.fixture(scope="class")
    def xlsum_sample(self):
        from datasets import load_dataset
        ds = load_dataset("csebuetnlp/xlsum", "arabic", split="test", trust_remote_code=True)
        for item in ds:
            text = item.get("text", "")
            summary = item.get("summary", "")
            if text and summary and len(text.split()) >= 50:
                return item
        pytest.skip("No suitable XL-Sum sample found")

    def test_rouge1_above_threshold(self, summarizer, xlsum_sample):
        from src.utils.metrics import compute_rouge
        text = xlsum_sample["text"]
        reference = xlsum_sample["summary"]
        prediction = summarizer.summarize(text)
        scores = compute_rouge([reference], [prediction])
        assert scores["rouge1"] >= 0.20, f"ROUGE-1 {scores['rouge1']:.4f} below 0.20"

    def test_summary_not_empty(self, summarizer, xlsum_sample):
        text = xlsum_sample["text"]
        prediction = summarizer.summarize(text)
        assert prediction.strip(), "Summary is empty"
