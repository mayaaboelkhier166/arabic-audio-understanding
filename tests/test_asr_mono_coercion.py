"""
Regression test for the bullet-proof mono coercion at every ASR boundary.

We've hit "Audio must have five channels or less" from Whisper's feature
extractor multiple times when upstream layers (pyloudnorm, Silero,
soundfile) reshape the waveform in unexpected ways.  ``to_mono_1d`` is
the canonical guard called at every model boundary; this test pins its
behaviour for every shape we've seen in the wild.
"""

import numpy as np
import pytest

from src.utils.audio_utils import to_mono_1d


@pytest.mark.parametrize(
    "shape",
    [
        (16_000,),               # 1-D mono
        (1, 16_000),             # (channels=1, samples) — singleton
        (16_000, 1),             # (samples, channels=1) — singleton other way
        (2, 16_000),             # stereo (C, S)
        (16_000, 2),             # stereo (S, C) — wrong layout
        (6, 16_000),             # 5.1 surround (C, S)
        (16_000, 6),             # 5.1 surround (S, C) — the M4A case
        (1, 1, 16_000),          # batched singleton
        (2, 1, 16_000),          # batched stereo
        (1, 6, 16_000),          # batched 5.1
    ],
    ids=lambda s: "x".join(str(d) for d in s),
)
def test_to_mono_1d_always_returns_1d_float32(shape):
    rng = np.random.default_rng(0)
    arr = rng.normal(size=shape).astype(np.float32)
    out = to_mono_1d(arr)
    assert out.ndim == 1, f"shape {shape} → got ndim {out.ndim}"
    assert out.dtype == np.float32
    # Output length should equal the longest input dimension (the samples axis).
    assert out.size == max(shape), f"shape {shape} → expected {max(shape)} samples, got {out.size}"


def test_to_mono_1d_handles_empty_array():
    out = to_mono_1d(np.zeros(0, dtype=np.float32))
    assert out.shape == (0,)
    assert out.dtype == np.float32


def test_to_mono_1d_handles_zero_d_scalar():
    out = to_mono_1d(np.float32(0.5))
    assert out.shape == (0,)
    assert out.dtype == np.float32


def test_to_mono_1d_preserves_signal_for_mono():
    arr = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    out = to_mono_1d(arr)
    np.testing.assert_array_equal(out, arr)


def test_to_mono_1d_averages_stereo_correctly():
    # (channels=2, samples=3) layout
    arr = np.array([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]], dtype=np.float32)
    out = to_mono_1d(arr)
    np.testing.assert_array_equal(out, np.array([2.0, 2.0, 2.0], dtype=np.float32))


def test_alias_in_models_module_is_same_function():
    """The ``_to_mono_1d`` alias kept in src.asr.models for back-compat
    must point to the same function, not a stale copy."""
    from src.asr.models import _to_mono_1d
    assert _to_mono_1d is to_mono_1d
