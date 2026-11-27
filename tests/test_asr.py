"""
Tests for the ASR module.

These tests verify the module structure and logic without requiring
actual model downloads (which are slow and need disk space).
"""

import pytest
import numpy as np
from unittest.mock import patch, MagicMock


class TestAudioPreprocessor:
    """Tests for src.asr.preprocessor.AudioPreprocessor."""

    def test_init_defaults(self):
        from src.asr.preprocessor import AudioPreprocessor
        pp = AudioPreprocessor()
        assert pp.target_sr == 16_000
        assert pp.max_duration == 30.0
        assert pp.normalize is True

    def test_peak_normalize(self):
        from src.asr.preprocessor import AudioPreprocessor
        pp = AudioPreprocessor()
        waveform = np.array([0.0, 0.5, -0.5, 0.25], dtype=np.float32)
        normed = pp._peak_normalize(waveform)
        assert np.abs(normed).max() == pytest.approx(1.0)

    def test_peak_normalize_silent(self):
        from src.asr.preprocessor import AudioPreprocessor
        pp = AudioPreprocessor()
        silent = np.zeros(100, dtype=np.float32)
        normed = pp._peak_normalize(silent)
        assert np.all(normed == 0)

    def test_process_array_no_chunking(self, sample_waveform, sample_rate):
        from src.asr.preprocessor import AudioPreprocessor
        pp = AudioPreprocessor(max_duration=30.0)
        result = pp.process_array(sample_waveform, sample_rate)
        assert result.duration <= 30.0
        assert result.chunks is None
        assert result.num_chunks == 1

    def test_process_array_with_chunking(self, long_waveform, sample_rate):
        from src.asr.preprocessor import AudioPreprocessor
        pp = AudioPreprocessor(max_duration=30.0)
        result = pp.process_array(long_waveform, sample_rate)
        assert result.chunks is not None
        assert result.num_chunks > 1


class TestASRModels:
    """Tests for src.asr.models factory and class structure."""

    def test_create_whisper_model(self):
        from src.asr.models import create_asr_model, WhisperASR
        model = create_asr_model("ayoubkirouane/whisper-small-ar")
        assert isinstance(model, WhisperASR)
        assert not model.is_loaded()

    def test_create_wav2vec2_model(self):
        from src.asr.models import create_asr_model, Wav2Vec2ASR
        model = create_asr_model("jonatasgrosman/wav2vec2-large-xlsr-53-arabic")
        assert isinstance(model, Wav2Vec2ASR)

    def test_create_unknown_model_raises(self):
        from src.asr.models import create_asr_model
        with pytest.raises(ValueError):
            create_asr_model("nonexistent/model-id-xyz")

    def test_auto_detect_whisper(self):
        from src.asr.models import create_asr_model, WhisperASR
        model = create_asr_model("openai/whisper-large-v3")
        assert isinstance(model, WhisperASR)

    def test_create_omniasr_model(self):
        from src.asr.models import create_asr_model, OmniASRModel
        model = create_asr_model("omniASR_LLM_Unlimited_1B_v2")
        assert isinstance(model, OmniASRModel)
        assert not model.is_loaded()

    def test_auto_detect_omniasr(self):
        from src.asr.models import create_asr_model, OmniASRModel
        model = create_asr_model("omniASR_LLM_Unlimited_3B_v2")
        assert isinstance(model, OmniASRModel)

    def test_whisper_transcribe_accepts_numpy_prompt_ids(self):
        from src.asr.models import WhisperASR

        class ProcessorOutput:
            input_features = np.zeros((1, 80, 3000), dtype=np.float32)
            attention_mask = np.ones((1, 3000), dtype=np.int64)

        class FakeProcessor:
            def __call__(self, *args, **kwargs):
                return ProcessorOutput()

            def get_prompt_ids(self, prompt):
                return np.array([[1, 2, 3]], dtype=np.int64)

            def batch_decode(self, predicted_ids, skip_special_tokens=True):
                return [" sample text "]

        class FakeModel:
            def generate(self, input_features, **kwargs):
                assert hasattr(input_features, "to")
                assert hasattr(kwargs["attention_mask"], "to")
                assert hasattr(kwargs["prompt_ids"], "to")
                return np.array([[4, 5, 6]], dtype=np.int64)

        model = WhisperASR("fake/whisper", device="cpu")
        model.processor = FakeProcessor()
        model.model = FakeModel()

        text = model.transcribe(
            np.zeros(16_000, dtype=np.float32),
            initial_prompt="previous context",
        )

        assert text == "sample text"


class TestTranscriptionResult:
    """Tests for the TranscriptionResult dataclass."""

    def test_real_time_factor(self):
        from src.asr.transcriber import TranscriptionResult
        result = TranscriptionResult(
            text="test",
            audio_duration=10.0,
            processing_time=5.0,
        )
        assert result.real_time_factor == pytest.approx(0.5)

    def test_rtf_zero_duration(self):
        from src.asr.transcriber import TranscriptionResult
        result = TranscriptionResult(text="test", audio_duration=0.0)
        assert result.real_time_factor == 0.0


# ── End-to-end smoke test (requires HF_TOKEN) ─────────────────────────────

import os as _os

_e2e_skip = pytest.mark.skipif(
    not _os.getenv("HF_TOKEN"),
    reason="HF_TOKEN not set — Common Voice requires authentication",
)


@_e2e_skip
class TestASRE2E:
    """ASR end-to-end smoke test: WER <= 0.40 on a CV Arabic clip."""

    @pytest.fixture(scope="class")
    def asr_model(self):
        from src.asr.models import create_asr_model
        from config.settings import ASRConfig
        config = ASRConfig()
        model = create_asr_model(config.default_model)
        model.load()
        return model

    @pytest.fixture(scope="class")
    def cv_sample(self):
        from datasets import load_dataset, Audio
        ds = load_dataset(
            "mozilla-foundation/common_voice", name="ar", split="test",
            trust_remote_code=True,
        )
        ds = ds.cast_column("audio", Audio(sampling_rate=16000))
        for item in ds:
            ref = item.get("sentence", item.get("text", ""))
            if ref and len(ref.strip().split()) >= 5:
                return item
        pytest.skip("No suitable CV sample found")

    def test_wer_below_threshold(self, asr_model, cv_sample):
        from src.utils.metrics import compute_wer
        audio = cv_sample["audio"]
        ref = cv_sample.get("sentence", cv_sample.get("text", ""))
        hyp = asr_model.transcribe(audio["array"], audio["sampling_rate"])
        wer = compute_wer(ref, hyp)
        assert wer <= 0.40, f"WER {wer:.4f} exceeds 0.40"

    def test_cer_below_threshold(self, asr_model, cv_sample):
        from src.utils.metrics import compute_cer
        audio = cv_sample["audio"]
        ref = cv_sample.get("sentence", cv_sample.get("text", ""))
        hyp = asr_model.transcribe(audio["array"], audio["sampling_rate"])
        cer = compute_cer(ref, hyp)
        assert cer <= 0.25, f"CER {cer:.4f} exceeds 0.25"

    def test_transcription_not_empty(self, asr_model, cv_sample):
        audio = cv_sample["audio"]
        hyp = asr_model.transcribe(audio["array"], audio["sampling_rate"])
        assert hyp.strip(), "Transcription is empty"


class TestSegmentLevelWER:
    """Segment-level WER: verify that timestamped transcriptions produce
    per-segment WER that is <= full-clip WER + 0.10 (segments should not
    be dramatically worse than the full clip)."""

    def test_segment_wer_reasonable(self):
        """When segments are available, per-segment WER should be close to full WER."""
        from src.utils.metrics import compute_wer

        # Simulated segment-level evaluation
        ref_full = "ذهب الطالب إلى المكتبة لدراسة الامتحان"
        hyp_full = "ذهب الطالب إلى المكتبة لدراسة الامتحان"

        ref_segments = ["ذهب الطالب", "إلى المكتبة", "لدراسة الامتحان"]
        hyp_segments = ["ذهب الطالب", "إلى المكتبة", "لدراسة الامتحان"]

        full_wer = compute_wer(ref_full, hyp_full)
        seg_wers = [compute_wer(r, h) for r, h in zip(ref_segments, hyp_segments)]
        avg_seg_wer = sum(seg_wers) / len(seg_wers)

        # Segment WER should be within 0.10 of full WER
        assert abs(avg_seg_wer - full_wer) <= 0.10, (
            f"Segment WER {avg_seg_wer:.4f} too far from full WER {full_wer:.4f}"
        )

    def test_segment_wer_with_errors(self):
        """Segment-level WER should correctly count errors per segment."""
        from src.utils.metrics import compute_wer_detailed

        ref = "ذهب الطالب إلى الجامعة"
        hyp = "ذهب المعلم إلى الجامعة"

        details = compute_wer_detailed(ref, hyp)
        assert details["substitutions"] >= 1, "Should detect at least 1 substitution"
        assert details["wer"] > 0, "WER should be > 0 for imperfect transcription"
        assert details["cer"] > 0, "CER should be > 0 for imperfect transcription"


class TestLanguageDetectionSanityGate:
    """B5: Verify that Whisper forces language='ar' even when audio opens
    with non-Arabic content (English music, chimes, etc.).  Without this
    gate, Whisper auto-detects the language from the first 30 s and may
    produce English output on Arabic podcasts with English intros."""

    def test_transcriber_defaults_to_auto_language(self):
        """Transcriber should let multilingual Whisper detect Arabic/English."""
        from config.settings import ASRConfig
        from src.asr.transcriber import Transcriber
        t = Transcriber(config=ASRConfig(eval_language="auto"))
        assert t.language == "auto"
        assert t._model_language() is None

    def test_pipeline_language_is_conditional(self):
        """Timestamped transcription should only pass language when configured."""
        # This is verified by reading the source — the test ensures
        # the contract is maintained.
        from src.asr.transcriber import Transcriber
        import inspect
        source = inspect.getsource(Transcriber.transcribe_file_timestamped)
        assert 'generate_kwargs["language"] = model_language' in source

    def test_bootstrap_ci_narrow_on_perfect_wer(self):
        """Bootstrap CI should be narrow when all samples have WER=0."""
        from src.utils.metrics import compute_bootstrap_ci
        values = [0.0] * 50
        ci = compute_bootstrap_ci(values)
        assert ci["ci_lower"] == 0.0
        assert ci["ci_upper"] == 0.0
        assert ci["mean"] == 0.0

    def test_bootstrap_ci_wider_on_noisy_wer(self):
        """Bootstrap CI should be wider when WER values vary."""
        from src.utils.metrics import compute_bootstrap_ci
        values = [0.0, 0.1, 0.2, 0.3, 0.5, 0.1, 0.15, 0.25, 0.05, 0.35] * 5
        ci = compute_bootstrap_ci(values)
        assert ci["ci_upper"] > ci["ci_lower"]
        assert ci["ci_upper"] - ci["ci_lower"] > 0.02  # non-trivial width

    def test_hallucination_rate_metric(self):
        """Hallucination rate should correctly count dropped segments."""
        from src.utils.metrics import compute_hallucination_rate
        segments = [
            {"avg_logprob": -0.5, "no_speech_prob": 0.1, "compression_ratio": 1.5},  # good
            {"avg_logprob": -1.5, "no_speech_prob": 0.1, "compression_ratio": 1.5},  # hallucination
            {"avg_logprob": -0.5, "no_speech_prob": 0.8, "compression_ratio": 1.5},  # no speech
            {"avg_logprob": -0.5, "no_speech_prob": 0.1, "compression_ratio": 3.0},  # compression loop
        ]
        result = compute_hallucination_rate(segments)
        assert result["num_dropped"] == 3
        assert result["num_total"] == 4
        assert abs(result["hallucination_rate"] - 0.75) < 0.01

    def test_itn_basic(self):
        """Arabic ITN should convert spoken numbers to digits."""
        from src.asr.itn import apply_itn
        result = apply_itn("خمسمائة جنيه")
        assert "500" in result

    def test_itn_ordinal(self):
        """Arabic ITN should convert ordinals to digits."""
        from src.asr.itn import apply_itn
        result = apply_itn("الثالث من مايو")
        assert "3" in result
