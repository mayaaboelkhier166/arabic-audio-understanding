"""
Audio preprocessor for ASR models.

Handles loading, resampling to 16 kHz, normalisation, and chunking.
Supports two chunking strategies:

- **fixed** (legacy): Split at fixed-duration intervals with overlap.
- **vad** (recommended): Use Silero VAD to detect speech boundaries and
  chunk on speech segments, avoiding word-boundary cuts and wasted ASR
  calls on silence / music intros / ad breaks.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from src.utils.audio_utils import load_audio, chunk_audio, DEFAULT_SR

logger = logging.getLogger(__name__)

# Silero VAD model (lazy-loaded singleton)
_silero_vad_model = None
_silero_vad_utils = None


def _get_silero_vad():
    """Lazy-load Silero VAD model and utilities."""
    global _silero_vad_model, _silero_vad_utils
    if _silero_vad_model is not None:
        return _silero_vad_model, _silero_vad_utils
    try:
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        # Force ALL model parameters & buffers to float32.
        # Silero VAD is a TorchScript model whose STFT conv1d
        # forward_basis_buffer can be loaded as float64, causing
        # "expected scalar type Double but found Float" when the
        # input tensor is float32.  `.float()` alone may not reach
        # all JIT-internal buffers, so we also cast via `to()`.
        model = model.float()
        try:
            model = model.to(torch.float32)
        except Exception:
            pass
        _silero_vad_model = model
        _silero_vad_utils = utils
        logger.info("Silero VAD model loaded")
    except Exception as exc:
        logger.warning("Silero VAD unavailable (%s). Falling back to fixed chunking.", exc)
        _silero_vad_model = None
        _silero_vad_utils = None
    return _silero_vad_model, _silero_vad_utils


@dataclass
class PreprocessedAudio:
    """Container for preprocessed audio data."""

    waveform: np.ndarray
    sample_rate: int
    duration: float
    num_chunks: int
    chunks: list[np.ndarray] | None = None  # None if not chunked
    # B1: provenance / quality metadata
    original_sample_rate: int | None = None  # None if unknown
    clipped_ratio: float = 0.0              # fraction of clipped samples
    bandwidth_tag: str = "wideband"          # "telephone" | "narrowband" | "wideband"
    denoised: bool = False


class RMSNormalizer:
    """
    EBU R128 loudness normalisation (target -23 LUFS, peak -1 dBFS).

    Podcasts vary by 20+ dB between episodes and even within an episode
    (host vs guest).  RMS normalisation before ASR recovers 1–4 WER pts
    on quiet or over-driven audio.

    Falls back to simple RMS scaling if ``pyloudnorm`` is not installed.
    """

    def __init__(self, target_lufs: float = -23.0, peak_dbfs: float = -1.0):
        self.target_lufs = target_lufs
        self.peak_dbfs = peak_dbfs

    def normalize(self, waveform: np.ndarray, sample_rate: int) -> np.ndarray:
        """Normalize loudness to target LUFS with peak limiting."""
        try:
            import pyloudnorm as pyln
            from src.utils.audio_utils import to_mono_1d

            # pyloudnorm expects (N_samples,) for mono or (N_samples, N_channels)
            # for multi-channel.  Our pipeline only ever passes mono past this
            # point, so coerce defensively to 1-D and never reshape into the
            # forbidden (1, N_samples) layout that triggers
            # "Audio must have five channels or less".
            mono = to_mono_1d(waveform)
            if mono.size == 0:
                return waveform

            meter = pyln.Meter(sample_rate)
            loudness = meter.integrated_loudness(mono)
            if loudness == -np.inf or np.isnan(loudness):
                return waveform

            # Apply gain on the original waveform shape (preserves whatever
            # downstream expects), not the coerced view.
            normalized = pyln.normalize.loudness(waveform, loudness, self.target_lufs)
            peak_linear = 10.0 ** (self.peak_dbfs / 20.0)
            return np.clip(normalized, -peak_linear, peak_linear)
        except ImportError:
            logger.debug("pyloudnorm not installed, using simple RMS normalization")
            return self._simple_rms_normalize(waveform)

    @staticmethod
    def _simple_rms_normalize(waveform: np.ndarray, target_rms: float = 0.03) -> np.ndarray:
        """Fallback: scale to target RMS level."""
        rms = np.sqrt(np.mean(waveform ** 2))
        if rms < 1e-8:
            return waveform
        gain = target_rms / rms
        return np.clip(waveform * gain, -1.0, 1.0)


class AudioPreprocessor:
    """
    Preprocess audio files for ASR inference or training.

    Parameters
    ----------
    target_sr : int
        Target sample rate (default 16 000 Hz).
    max_duration : float
        Maximum duration in seconds per chunk.
    normalize : bool
        Peak-normalise waveform to [-1, 1].
    chunking_mode : str
        ``"vad"`` (recommended) uses Silero VAD to chunk on speech
        boundaries; ``"fixed"`` splits at regular intervals with overlap.
    vad_min_speech_duration : float
        Minimum speech segment length (seconds) to keep as a chunk.
    vad_min_silence_duration : float
        Minimum silence gap (seconds) to split on.
    vad_speech_pad_duration : float
        Padding around each speech segment (seconds) to avoid edge cuts.
    """

    def __init__(
        self,
        target_sr: int = DEFAULT_SR,
        max_duration: float = 30.0,
        normalize: bool = True,
        chunking_mode: str = "vad",
        vad_min_speech_duration: float = 2.0,
        vad_min_silence_duration: float = 0.5,
        vad_speech_pad_duration: float = 0.3,
        # B1: acoustic preprocessing options
        rms_normalize: bool = True,
        remove_dc_offset: bool = True,
        denoise: bool = False,
    ):
        self.target_sr = target_sr
        self.max_duration = max_duration
        self.normalize = normalize
        self.chunking_mode = chunking_mode
        self.vad_min_speech_duration = vad_min_speech_duration
        self.vad_min_silence_duration = vad_min_silence_duration
        self.vad_speech_pad_duration = vad_speech_pad_duration
        self.rms_normalize = rms_normalize
        self.remove_dc_offset = remove_dc_offset
        self.denoise = denoise
        self._rms_normalizer = RMSNormalizer() if rms_normalize else None

    # ── public API ────────────────────────────────────────────────────────

    def process_file(self, path: str | Path) -> PreprocessedAudio:
        """Load, resample, normalise, and optionally chunk an audio file."""
        waveform, sr = load_audio(path, target_sr=self.target_sr)
        original_sr = sr  # remember for bandwidth provenance

        # B1: DC offset removal
        if self.remove_dc_offset:
            waveform = self._remove_dc_offset(waveform)

        # B1: Clipping detection (before normalization)
        clipped_ratio = self._detect_clipping(waveform)
        if clipped_ratio > 0.005:
            logger.warning(
                "Audio has %.1f%% clipped samples — ASR quality may be degraded",
                clipped_ratio * 100,
            )

        # B1: Bandwidth provenance check
        bandwidth_tag = self._check_bandwidth(original_sr)

        # Peak normalization
        if self.normalize:
            waveform = self._peak_normalize(waveform)

        # B1: RMS / loudness normalization (EBU R128)
        if self._rms_normalizer is not None:
            waveform = self._rms_normalizer.normalize(waveform, self.target_sr)

        # B1: Optional denoising (env-gated)
        denoised = False
        if self.denoise:
            waveform, denoised = self._apply_denoising(waveform, self.target_sr)

        duration = len(waveform) / sr
        needs_chunking = duration > self.max_duration

        chunks = None
        if needs_chunking:
            if self.chunking_mode == "vad":
                chunks = self._chunk_with_vad(waveform, sr)
                # VAD may produce no chunks; fall back to fixed
                if not chunks:
                    logger.warning("VAD produced no chunks; falling back to fixed chunking")
                    from src.utils.observability import record_vad_empty_fallback
                    record_vad_empty_fallback()
                    chunks = chunk_audio(
                        waveform, sr=sr,
                        chunk_duration=self.max_duration,
                        overlap_duration=1.0,
                    )
            else:
                chunks = chunk_audio(
                    waveform, sr=sr,
                    chunk_duration=self.max_duration,
                    overlap_duration=1.0,
                )
            logger.info(
                "Audio chunked (%s): %.1fs → %d chunks of ≤%.1fs",
                self.chunking_mode, duration, len(chunks), self.max_duration,
            )

        return PreprocessedAudio(
            waveform=waveform,
            sample_rate=sr,
            duration=duration,
            num_chunks=len(chunks) if chunks else 1,
            chunks=chunks,
            original_sample_rate=original_sr,
            clipped_ratio=clipped_ratio,
            bandwidth_tag=bandwidth_tag,
            denoised=denoised,
        )

    def process_array(self, waveform: np.ndarray, sr: int) -> PreprocessedAudio:
        """Process a raw numpy array (e.g. from a dataset)."""
        from torchaudio.transforms import Resample

        if sr != self.target_sr:
            ts_waveform = torch.from_numpy(waveform.astype(np.float32))
            if ts_waveform.ndim == 1:
                ts_waveform = ts_waveform.unsqueeze(0)
            resampler = Resample(orig_freq=sr, new_freq=self.target_sr)
            ts_waveform = resampler(ts_waveform)
            waveform = ts_waveform.squeeze(0).numpy()
            sr = self.target_sr

        original_sr = sr
        waveform = waveform.astype(np.float32)

        # B1: DC offset removal
        if self.remove_dc_offset:
            waveform = self._remove_dc_offset(waveform)

        # B1: Clipping detection
        clipped_ratio = self._detect_clipping(waveform)

        # B1: Bandwidth check
        bandwidth_tag = self._check_bandwidth(original_sr)

        if self.normalize:
            waveform = self._peak_normalize(waveform)

        # B1: RMS normalization
        if self._rms_normalizer is not None:
            waveform = self._rms_normalizer.normalize(waveform, self.target_sr)

        # B1: Optional denoising
        denoised = False
        if self.denoise:
            waveform, denoised = self._apply_denoising(waveform, self.target_sr)

        duration = len(waveform) / sr
        chunks = None
        if duration > self.max_duration:
            if self.chunking_mode == "vad":
                chunks = self._chunk_with_vad(waveform, sr)
                if not chunks:
                    chunks = chunk_audio(waveform, sr=sr, chunk_duration=self.max_duration)
            else:
                chunks = chunk_audio(waveform, sr=sr, chunk_duration=self.max_duration)

        return PreprocessedAudio(
            waveform=waveform,
            sample_rate=sr,
            duration=duration,
            num_chunks=len(chunks) if chunks else 1,
            chunks=chunks,
            original_sample_rate=original_sr,
            clipped_ratio=clipped_ratio,
            bandwidth_tag=bandwidth_tag,
            denoised=denoised,
        )

    # ── VAD chunking ──────────────────────────────────────────────────────

    def _chunk_with_vad(self, waveform: np.ndarray, sr: int) -> List[np.ndarray]:
        """
        Chunk audio using Silero VAD speech-boundary detection.

        Returns speech-only chunks, each ≤ max_duration seconds, split at
        silence boundaries.  Non-speech segments (music, ads, silence) are
        skipped, saving ASR compute.
        """
        model, utils = _get_silero_vad()
        if model is None:
            return []

        (get_speech_timestamps, _, read_audio, _, _) = utils

        # Silero expects 16 kHz mono tensor; its STFT buffers may be float64
        # so we pass double() to avoid "expected Double but found Float".
        audio_tensor = torch.from_numpy(waveform).double()

        # Reset model state to avoid stale hidden states
        try:
            model.reset_states()
        except Exception:
            pass

        try:
            speech_timestamps = get_speech_timestamps(
                audio_tensor,
                model,
                sampling_rate=sr,
                min_speech_duration_ms=int(self.vad_min_speech_duration * 1000),
                min_silence_duration_ms=int(self.vad_min_silence_duration * 1000),
                speech_pad_ms=int(self.vad_speech_pad_duration * 1000),
            )
        except RuntimeError as e:
            if "expected scalar type" in str(e):
                # Retry with float32 input — some Silero versions have Float buffers
                logger.warning("VAD dtype mismatch with double, retrying with float: %s", e)
                audio_tensor = torch.from_numpy(waveform).float()
                try:
                    model.reset_states()
                except Exception:
                    pass
                speech_timestamps = get_speech_timestamps(
                    audio_tensor,
                    model,
                    sampling_rate=sr,
                    min_speech_duration_ms=int(self.vad_min_speech_duration * 1000),
                    min_silence_duration_ms=int(self.vad_min_silence_duration * 1000),
                    speech_pad_ms=int(self.vad_speech_pad_duration * 1000),
                )
            else:
                raise

        if not speech_timestamps:
            logger.info("VAD detected no speech segments")
            return []

        chunks: List[np.ndarray] = []
        pad_samples = int(self.vad_speech_pad_duration * sr)

        for seg in speech_timestamps:
            start = max(0, seg["start"] - pad_samples)
            end = min(len(waveform), seg["end"] + pad_samples)
            speech_chunk = waveform[start:end]

            # If a single speech segment exceeds max_duration, sub-split it
            if len(speech_chunk) / sr > self.max_duration:
                sub_chunks = chunk_audio(
                    speech_chunk, sr=sr,
                    chunk_duration=self.max_duration,
                    overlap_duration=0.5,
                )
                chunks.extend(sub_chunks)
            else:
                chunks.append(speech_chunk)

        logger.info(
            "VAD chunking: %d speech segments → %d chunks",
            len(speech_timestamps), len(chunks),
        )
        return chunks

    # ── helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _peak_normalize(waveform: np.ndarray) -> np.ndarray:
        """Normalise waveform to [-1, 1]."""
        peak = np.abs(waveform).max()
        if peak > 0:
            waveform = waveform / peak
        return waveform

    # ── B1: Acoustic preprocessing helpers ────────────────────────────────

    @staticmethod
    def _remove_dc_offset(waveform: np.ndarray) -> np.ndarray:
        """Remove DC offset (mean subtraction)."""
        return waveform - np.mean(waveform)

    @staticmethod
    def _detect_clipping(waveform: np.ndarray, threshold: float = 0.99) -> float:
        """
        Detect clipping: fraction of samples near the digital ceiling.

        Returns fraction of samples with |amplitude| > threshold.
        >0.5% is a warning condition — clipping silently destroys ASR.
        """
        if len(waveform) == 0:
            return 0.0
        clipped = np.sum(np.abs(waveform) > threshold)
        return float(clipped / len(waveform))

    @staticmethod
    def _check_bandwidth(original_sr: int) -> str:
        """
        Tag audio bandwidth provenance.

        Telephone-band audio (≤8 kHz) has 5–10 pts worse WER — this tag
        lets the eval pipeline report per-bandwidth WER.
        """
        if original_sr <= 8000:
            return "telephone"
        elif original_sr <= 16000:
            return "narrowband"
        else:
            return "wideband"

    def _apply_denoising(self, waveform: np.ndarray, sr: int) -> tuple[np.ndarray, bool]:
        """
        Optional denoising for low-SNR podcasts (env-gated via DEEPFILTERNET=1).

        Uses DeepFilterNet (CPU-friendly) or Demucs (GPU).  Surprisingly
        often denoising hurts ASR (artifacts), but for outdoor recordings
        it wins.  Always eval with denoise on/off before deploying.

        Returns (waveform, was_denoised).
        """
        import os
        backend = os.getenv("DENOISER_BACKEND", "deepfilternet")

        try:
            if backend == "demucs":
                import torch as _torch
                if not _torch.cuda.is_available():
                    logger.warning("Demucs requires GPU; skipping denoising")
                    return waveform, False
                # Demucs denoising (GPU)
                from demucs.pretrained import get_model
                from demucs.apply import apply_model
                model = get_model("htdemucs")
                model.to("cuda")
                audio_tensor = _torch.from_numpy(waveform).float().unsqueeze(0).unsqueeze(0).to("cuda")
                with _torch.no_grad():
                    denoised = apply_model(model, audio_tensor)[0].squeeze(0).squeeze(0).cpu().numpy()
                return denoised, True
            else:
                # DeepFilterNet (CPU-friendly)
                from df.enhance import init_df, enhance
                model_df, df_state, _ = init_df()
                denoised = enhance(model_df, df_state, waveform)
                return denoised, True
        except ImportError:
            logger.debug("Denoiser backend '%s' not available; skipping", backend)
            return waveform, False
        except Exception as exc:
            logger.warning("Denoising failed (%s); using raw audio", exc)
            return waveform, False
