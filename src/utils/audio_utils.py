"""
Audio I/O and preprocessing utilities.

Functions
---------
load_audio      – Load + resample an audio file to a target sample rate.
chunk_audio     – Split a long waveform into overlapping chunks.
get_audio_duration – Return the duration (seconds) of an audio file.
save_audio      – Write a numpy waveform to a WAV file.
"""

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)

DEFAULT_SR = 16_000  # 16 kHz — standard for ASR models


def to_mono_1d(waveform: np.ndarray) -> np.ndarray:
    """
    Coerce any audio array to a 1-D mono float32 waveform.

    Handles:
      - 0-D / empty arrays → empty float32 array
      - 1-D ``(samples,)`` → returned as-is
      - 2-D ``(channels, samples)`` or ``(samples, channels)`` →
        downmixed by averaging along the channel axis (the smaller dim)
      - 3-D ``(batch, channels, samples)`` → all axes except the longest
        (samples) are averaged together
      - Singleton dims squeezed away (``(1, 1, samples)`` → ``(samples,)``)

    Whisper's feature extractor rejects arrays it interprets as having
    >5 channels (and pyannote/pyloudnorm/Silero each reshape arrays in
    surprising ways).  Calling this at every model boundary makes the
    pipeline robust to any upstream layer.
    """
    arr = np.asarray(waveform)
    if arr.size == 0 or arr.ndim == 0:
        return np.zeros(0, dtype=np.float32)

    # Drop singleton dims first.
    arr = np.squeeze(arr)

    if arr.ndim == 1:
        return arr.astype(np.float32, copy=False)

    if arr.ndim == 2:
        # Channel axis = smaller dim (samples >> channels for real audio).
        channel_axis = int(np.argmin(arr.shape))
        return arr.mean(axis=channel_axis).astype(np.float32, copy=False)

    # 3-D+: collapse every axis except the longest (assumed to be samples).
    sample_axis = int(np.argmax(arr.shape))
    other_axes = tuple(i for i in range(arr.ndim) if i != sample_axis)
    return arr.mean(axis=other_axes).astype(np.float32, copy=False)

# Container formats that need ffmpeg to demux the audio track.
# soundfile/librosa often choke on these or pull weird channel layouts.
_VIDEO_OR_CONTAINER_EXTS = {
    ".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".3gp", ".flv",
    ".wmv", ".mpg", ".mpeg", ".ts", ".mts",
    # Exotic / lossy audio containers libsndfile cannot decode reliably.
    ".m4a", ".aac", ".opus", ".amr", ".wma",
}


def _ffmpeg_to_wav(
    src_path: str,
    target_sr: int,
    mono: bool,
) -> Tuple[np.ndarray, int]:
    """Decode any audio/video file via ffmpeg → mono/stereo WAV at target_sr."""
    import soundfile as sf

    ffmpeg_exe = _detect_ffmpeg_executable()
    if ffmpeg_exe is None:
        raise RuntimeError(
            f"Could not decode '{src_path}'. ffmpeg is required for video and "
            "many compressed audio formats. Install ffmpeg and put it on PATH."
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_wav:
        tmp_wav_path = Path(tmp_wav.name)
    try:
        cmd = [
            str(ffmpeg_exe),
            "-y",
            "-vn",            # discard any video stream
            "-i", src_path,
            "-ac", "1" if mono else "2",
            "-ar", str(target_sr),
            "-acodec", "pcm_s16le",
            str(tmp_wav_path),
        ]
        result = subprocess.run(
            cmd,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if result.returncode != 0:
            err = result.stderr.decode("utf-8", errors="replace")[-500:]
            raise RuntimeError(
                f"ffmpeg failed to decode '{src_path}'. Last 500 chars of stderr:\n{err}"
            )
        waveform, sr = sf.read(str(tmp_wav_path), dtype="float32")
        return waveform, sr
    finally:
        try:
            tmp_wav_path.unlink(missing_ok=True)
        except Exception:
            pass


def load_audio(
    path: str | Path,
    target_sr: int = DEFAULT_SR,
    mono: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Load an audio file and resample to *target_sr*.

    Accepts any format ffmpeg can decode — including videos (mp4, mov,
    mkv, webm, …) and arbitrary channel counts.  Multi-channel inputs
    are downmixed to mono when ``mono=True``.

    Parameters
    ----------
    path : str | Path
        Path to audio or video file.
    target_sr : int
        Target sample rate in Hz.
    mono : bool
        If True, convert to mono.

    Returns
    -------
    waveform : np.ndarray
        1-D float32 array of shape ``(num_samples,)`` (mono) or
        ``(channels, num_samples)`` (stereo).
    sr : int
        The actual sample rate (== *target_sr*).
    """
    import soundfile as sf
    import torch

    path = str(path)
    ext = Path(path).suffix.lower()
    logger.debug("Loading audio: %s  (target_sr=%d)", path, target_sr)
    waveform = None
    sr = None

    # Strategy:
    #   - Video / exotic container → always go through ffmpeg (deterministic mono 16k).
    #   - Anything else → try soundfile fast path; if it produces >2 channels
    #     or fails, fall back to ffmpeg.
    if ext in _VIDEO_OR_CONTAINER_EXTS:
        try:
            waveform, sr = _ffmpeg_to_wav(path, target_sr, mono)
            logger.debug("Decoded via ffmpeg (container/video): %s", path)
        except Exception as ff_exc:
            logger.warning("ffmpeg primary decode failed for %s: %s", path, ff_exc)
            raise
    else:
        # Fast path for libsndfile-friendly formats (WAV, FLAC, OGG, …).
        try:
            waveform, sr = sf.read(path, dtype="float32")
            # Reject many-channel surround files from the fast path; ffmpeg
            # will downmix them cleanly.
            channels = 1 if waveform.ndim == 1 else waveform.shape[1]
            if channels > 2:
                logger.info(
                    "soundfile returned %d channels for %s; falling back to ffmpeg downmix",
                    channels, path,
                )
                waveform, sr = _ffmpeg_to_wav(path, target_sr, mono)
        except Exception as sf_exc:
            logger.debug("soundfile failed for %s: %s", path, sf_exc)
            try:
                import librosa
                waveform, sr = librosa.load(path, sr=None, mono=mono)
                waveform = waveform.astype(np.float32)
                logger.debug("Loaded via librosa fallback: %s", path)
            except Exception as librosa_exc:
                logger.debug("librosa fallback failed for %s: %s", path, librosa_exc)
                waveform, sr = _ffmpeg_to_wav(path, target_sr, mono)
                logger.debug("Loaded via ffmpeg fallback: %s", path)

    # Soundfile returns (frames, channels) or (frames). Convert to (channels, frames).
    if waveform.ndim == 1:
        waveform = waveform.reshape(1, -1)
    else:
        waveform = waveform.T
        
    tensor_wf = torch.from_numpy(waveform)
    
    if mono and tensor_wf.shape[0] > 1:
        tensor_wf = torch.mean(tensor_wf, dim=0, keepdim=True)
        
    if sr != target_sr:
        from torchaudio.transforms import Resample
        resampler = Resample(orig_freq=sr, new_freq=target_sr)
        tensor_wf = resampler(tensor_wf)
        sr = target_sr

    waveform = tensor_wf.squeeze(0).numpy().astype(np.float32)

    # Belt-and-suspenders: when mono is requested, GUARANTEE 1-D output.
    # squeeze(0) is a no-op when channel dim != 1, so without this a
    # multi-channel array could still escape and crash Whisper downstream.
    if mono and waveform.ndim != 1:
        waveform = to_mono_1d(waveform)

    logger.debug(
        "Loaded: samples=%d  duration=%.2fs  sr=%d",
        len(waveform),
        len(waveform) / sr,
        sr,
    )
    return waveform, sr


def _detect_ffmpeg_executable() -> Path | None:
    """
    Find ffmpeg from PATH or local project tools folder.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return Path(ffmpeg_path)

    project_root = Path(__file__).resolve().parents[2]
    tools_dir = project_root / "tools"
    if tools_dir.exists():
        matches = list(tools_dir.glob("**/ffmpeg.exe"))
        if matches:
            return matches[0].resolve()

    return None


def chunk_audio(
    waveform: np.ndarray,
    sr: int = DEFAULT_SR,
    chunk_duration: float = 30.0,
    overlap_duration: float = 1.0,
) -> List[np.ndarray]:
    """
    Split a waveform into fixed-duration overlapping chunks.

    The last chunk may be shorter than *chunk_duration*.

    Parameters
    ----------
    waveform : np.ndarray
        1-D float32 waveform.
    sr : int
        Sample rate.
    chunk_duration : float
        Duration of each chunk in seconds.
    overlap_duration : float
        Overlap between consecutive chunks in seconds.

    Returns
    -------
    list[np.ndarray]
        List of waveform chunks.
    """
    chunk_samples = int(chunk_duration * sr)
    overlap_samples = int(overlap_duration * sr)
    step = chunk_samples - overlap_samples

    if step <= 0:
        raise ValueError("overlap_duration must be less than chunk_duration")

    chunks: List[np.ndarray] = []
    start = 0
    while start < len(waveform):
        end = min(start + chunk_samples, len(waveform))
        chunks.append(waveform[start:end])
        if end == len(waveform):
            break
        start += step

    logger.debug(
        "Chunked audio: %d chunks (%.1fs each, %.1fs overlap)",
        len(chunks),
        chunk_duration,
        overlap_duration,
    )
    return chunks


def get_audio_duration(path: str | Path) -> float:
    """
    Return the duration (in seconds) of an audio file without loading
    the entire waveform into memory.

    Parameters
    ----------
    path : str | Path
        Path to audio file.

    Returns
    -------
    float
        Duration in seconds.
    """
    import soundfile as sf

    info = sf.info(str(path))
    return float(info.duration)


def save_audio(
    path: str | Path,
    waveform: np.ndarray,
    sr: int = DEFAULT_SR,
) -> Path:
    """
    Save a numpy waveform to a WAV file.

    Parameters
    ----------
    path : str | Path
        Destination file path.
    waveform : np.ndarray
        1-D float32 waveform.
    sr : int
        Sample rate.

    Returns
    -------
    Path
        The written file path.
    """
    import soundfile as sf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), waveform, sr)
    logger.info("Saved audio: %s  (%.2fs)", path, len(waveform) / sr)
    return path
