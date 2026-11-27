"""
Regression test for the pyloudnorm reshape bug:
"Audio must have five channels or less" was raised when
RMSNormalizer.normalize was called with 1-D mono audio because the
function reshaped to (1, N_samples), which pyloudnorm interprets as
"1 sample, N channels" — exceeding its 5-channel limit.
"""

import numpy as np
import pytest

from src.asr.preprocessor import RMSNormalizer


@pytest.fixture
def normalizer():
    return RMSNormalizer()


@pytest.mark.parametrize(
    "shape",
    [
        (16_000,),               # 1-D mono — the case that was broken
        (32_000,),               # 1-D mono, longer
        (16_000, 1),             # (samples, channels=1)
        (16_000, 2),             # (samples, channels=2) stereo
    ],
    ids=lambda s: "x".join(str(d) for d in s),
)
def test_normalize_does_not_raise_on_valid_shapes(normalizer, shape):
    rng = np.random.default_rng(0)
    waveform = (0.1 * rng.normal(size=shape)).astype(np.float32)
    out = normalizer.normalize(waveform, sample_rate=16_000)
    # Output shape preserved, no exception, finite values
    assert out.shape == waveform.shape
    assert np.all(np.isfinite(out))


def test_normalize_handles_silence(normalizer):
    # Pure silence has loudness = -inf; should return waveform unchanged.
    waveform = np.zeros(16_000, dtype=np.float32)
    out = normalizer.normalize(waveform, sample_rate=16_000)
    np.testing.assert_array_equal(out, waveform)


def test_normalize_actually_normalizes(normalizer):
    # Quiet input should be amplified toward the target loudness.
    rng = np.random.default_rng(0)
    quiet = (0.001 * rng.normal(size=16_000)).astype(np.float32)
    out = normalizer.normalize(quiet, sample_rate=16_000)
    # Should be louder than input (peak should grow)
    assert np.abs(out).max() > np.abs(quiet).max()
    # But still bounded by peak_dbfs
    peak_limit = 10.0 ** (normalizer.peak_dbfs / 20.0)
    assert np.abs(out).max() <= peak_limit + 1e-6
