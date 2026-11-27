"""
Streaming ASR Module.

Real-time audio processing with sliding-window buffering, partial-result
emission, and latency tracking.

Pipeline:
  Audio chunks → deque buffer → faster-whisper (sliding window) →
  partial + stable segments → WebSocket emission

Uses faster-whisper (CTranslate2 backend) for true incremental decoding
with VAD filtering. Falls back to the standard Transcriber if
faster-whisper is not installed.
"""

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from config.settings import StreamingConfig

logger = logging.getLogger(__name__)


@dataclass
class StreamingSegment:
    """Represents a streaming audio segment."""

    segment_id: int
    text: str
    start_time: float
    end_time: float
    is_final: bool
    msg_type: str = "stable"  # "partial" | "stable"


@dataclass
class StreamingResult:
    """Result from streaming ASR."""

    segments: List[StreamingSegment]
    full_transcript: str
    total_duration: float
    processing_time: float


class StreamingASR:
    """
    Real-time streaming ASR with sliding-window buffering.

    Uses faster-whisper for incremental decoding when available;
    falls back to the standard Transcriber per-chunk pipeline.

    Parameters
    ----------
    model_id : str
        ASR model ID (faster-whisper size or HuggingFace ID).
    config : StreamingConfig
        Buffer and step configuration.
    """

    def __init__(
        self,
        model_id: str = "ayoubkirouane/whisper-small-ar",
        config: StreamingConfig | None = None,
    ):
        self.model_id = model_id
        self.config = config or StreamingConfig()
        self._fw_model = None  # faster-whisper model
        self._transcriber = None  # fallback transcriber
        self._audio_buffer: deque = deque()
        self._chunk_count = 0
        self._last_decode_time: float = 0.0
        self._stable_prefix = ""
        self._first_chunk_time: float | None = None
        self._first_partial_emitted = False

    @property
    def fw_model(self):
        """Lazy-load faster-whisper model."""
        if self._fw_model is None:
            try:
                from faster_whisper import WhisperModel
                device = "cuda" if _cuda_available() else "cpu"
                compute_type = "float16" if device == "cuda" else "int8"
                self._fw_model = WhisperModel(
                    self.model_id, device=device, compute_type=compute_type,
                )
                logger.info("Loaded faster-whisper model: %s (%s)", self.model_id, device)
            except ImportError:
                logger.info("faster-whisper not installed; using standard Transcriber fallback")
                self._fw_model = None
            except Exception as exc:
                logger.warning("faster-whisper load failed: %s; falling back", exc)
                self._fw_model = None
        return self._fw_model

    @property
    def transcriber(self):
        """Fallback transcriber when faster-whisper unavailable."""
        if self._transcriber is None:
            from src.asr.transcriber import Transcriber
            self._transcriber = Transcriber(model_id=self.model_id)
        return self._transcriber

    def process_chunk(self, audio_chunk: bytes, chunk_id: int) -> StreamingSegment:
        """
        Process a single audio chunk with sliding-window buffering.

        Appends chunk to internal buffer.  Once enough audio has
        accumulated (step_seconds since last decode), runs transcription
        on the trailing buffer_seconds of audio and emits a partial
        result for the new step and a stable confirmation for the older
        portion.

        Parameters
        ----------
        audio_chunk : bytes
            Raw PCM float32 audio at config.sample_rate.
        chunk_id : int
            Chunk identifier.

        Returns
        -------
        StreamingSegment
        """
        t_arrival = time.time()
        if self._first_chunk_time is None:
            self._first_chunk_time = t_arrival

        # Append to buffer
        self._audio_buffer.append(audio_chunk)
        self._chunk_count += 1

        # Compute buffer duration
        total_bytes = sum(len(c) for c in self._audio_buffer)
        total_samples = total_bytes // 4  # float32 = 4 bytes
        buffer_duration = total_samples / self.config.sample_rate

        # Check if we have enough new audio to decode
        step_samples = int(self.config.step_seconds * self.config.sample_rate)
        new_samples_since_decode = (
            (total_samples - int(self._last_decode_time * self.config.sample_rate))
            if self._last_decode_time > 0
            else total_samples
        )

        if new_samples_since_decode < step_samples and buffer_duration < self.config.buffer_seconds:
            # Not enough new audio — emit empty partial to keep connection alive
            return StreamingSegment(
                segment_id=chunk_id,
                text="",
                start_time=self._last_decode_time,
                end_time=buffer_duration,
                is_final=False,
                msg_type="partial",
            )

        # Backpressure: drop oldest chunks if buffer exceeds 2× buffer_seconds
        max_buffer_samples = int(self.config.buffer_seconds * 2 * self.config.sample_rate)
        if total_samples > max_buffer_samples:
            dropped = 0
            while total_samples > max_buffer_samples and len(self._audio_buffer) > 1:
                dropped_bytes = len(self._audio_buffer.popleft())
                total_samples -= dropped_bytes // 4
                dropped += 1
            _record_dropped_chunks(dropped)
            logger.warning("Dropped %d oldest chunks due to backpressure", dropped)

        # Trim buffer to trailing buffer_seconds
        target_samples = int(self.config.buffer_seconds * self.config.sample_rate)
        while total_samples > target_samples and len(self._audio_buffer) > 1:
            removed_bytes = len(self._audio_buffer.popleft())
            total_samples -= removed_bytes // 4

        # Concatenate buffer into a single numpy array
        audio_np = np.concatenate([
            np.frombuffer(c, dtype=np.float32) for c in self._audio_buffer
        ]) if self._audio_buffer else np.array([], dtype=np.float32)

        if audio_np.size == 0:
            return StreamingSegment(
                segment_id=chunk_id, text="",
                start_time=self._last_decode_time, end_time=buffer_duration,
                is_final=False, msg_type="partial",
            )

        # Transcribe
        t_decode_start = time.time()
        text = self._transcribe_buffer(audio_np)
        t_decode_end = time.time()

        # Track latency
        first_token_ms = (t_decode_start - self._first_chunk_time) * 1000
        partial_ms = (t_decode_end - t_arrival) * 1000
        _record_streaming_latency(first_token_ms, partial_ms)

        self._last_decode_time = buffer_duration

        # Determine stable vs partial
        # The portion before the last step is "stable"; the last step is "partial"
        step_duration = self.config.step_seconds
        stable_end = max(0, buffer_duration - step_duration)

        # Stable segment (older portion)
        stable_text = self._stable_prefix
        if stable_text:
            stable_seg = StreamingSegment(
                segment_id=chunk_id * 2,
                text=stable_text,
                start_time=0.0,
                end_time=stable_end,
                is_final=True,
                msg_type="stable",
            )

        # Update stable prefix with full transcription up to stable boundary
        self._stable_prefix = text

        # Partial segment (latest step)
        partial_seg = StreamingSegment(
            segment_id=chunk_id * 2 + 1,
            text=text,
            start_time=stable_end,
            end_time=buffer_duration,
            is_final=False,
            msg_type="partial",
        )

        if not self._first_partial_emitted:
            self._first_partial_emitted = True

        return partial_seg

    def _transcribe_buffer(self, audio_np: np.ndarray) -> str:
        """Transcribe audio buffer using faster-whisper or fallback."""
        from src.utils.audio_utils import to_mono_1d
        audio_np = to_mono_1d(audio_np)
        if audio_np.size == 0:
            return ""
        fw = self.fw_model
        if fw is not None:
            try:
                segments, info = fw.transcribe(
                    audio_np,
                    language="ar",
                    vad_filter=self.config.vad_filter,
                    vad_parameters=dict(min_silence_duration_ms=500),
                )
                text = " ".join(seg.text.strip() for seg in segments)
                return text
            except Exception as exc:
                logger.warning("faster-whisper transcription failed: %s; falling back", exc)

        # Fallback: write to temp WAV and use standard Transcriber
        import tempfile
        import soundfile as sf
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        tmp_path = tmp.name
        tmp.close()
        try:
            sf.write(tmp_path, audio_np, self.config.sample_rate)
            result = self.transcriber.transcribe(tmp_path)
            return result.text if hasattr(result, "text") else str(result)
        except Exception as exc:
            logger.warning("Fallback transcription failed: %s", exc)
            return ""
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass

    def process_stream(self, audio_stream: bytes) -> StreamingResult:
        """
        Process a complete audio stream by splitting into chunks.

        Parameters
        ----------
        audio_stream : bytes
            Full audio stream (float32 PCM at sample_rate).

        Returns
        -------
        StreamingResult
        """
        t0 = time.time()

        chunks = self._split_stream(audio_stream)
        segments = []

        for i, chunk in enumerate(chunks):
            segment = self.process_chunk(chunk, i)
            segments.append(segment)

        full_transcript = " ".join(s.text for s in segments if s.text)

        return StreamingResult(
            segments=segments,
            full_transcript=full_transcript,
            total_duration=len(chunks) * self.config.step_seconds,
            processing_time=time.time() - t0,
        )

    def _split_stream(self, audio_stream: bytes) -> List[bytes]:
        """Split audio stream into chunks of step_seconds duration."""
        samples_per_chunk = int(self.config.step_seconds * self.config.sample_rate)
        bytes_per_chunk = samples_per_chunk * 4  # float32 = 4 bytes

        if bytes_per_chunk <= 0 or len(audio_stream) == 0:
            return [audio_stream]

        chunks = [
            audio_stream[i : i + bytes_per_chunk]
            for i in range(0, len(audio_stream), bytes_per_chunk)
        ]
        return [c for c in chunks if len(c) >= 4]

    def incremental_summarize(self, transcript: str) -> str:
        """Generate incremental summary of transcript."""
        if not transcript or not transcript.strip():
            return ""
        try:
            from src.summarization.summarizer import Summarizer
            summarizer = Summarizer()
            result = summarizer.summarize(transcript)
            return result.summary
        except Exception as exc:
            logger.warning("Incremental summarize failed (%s); using first-sentence fallback", exc)
            sentences = transcript.split(". ")
            return sentences[0] if sentences else transcript[:100]

    def reset(self) -> None:
        """Reset buffer state for a new streaming session."""
        self._audio_buffer.clear()
        self._chunk_count = 0
        self._last_decode_time = 0.0
        self._stable_prefix = ""
        self._first_chunk_time = None
        self._first_partial_emitted = False


# ── Helpers ──────────────────────────────────────────────────────────────────

def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _record_streaming_latency(first_token_ms: float, partial_ms: float) -> None:
    """Record streaming latency metrics to Prometheus."""
    try:
        from src.utils.observability import (
            ASR_STREAMING_FIRST_TOKEN_MS,
            ASR_STREAMING_PARTIAL_MS,
        )
        ASR_STREAMING_FIRST_TOKEN_MS.observe(first_token_ms)
        ASR_STREAMING_PARTIAL_MS.observe(partial_ms)
    except Exception:
        pass


def _record_dropped_chunks(count: int) -> None:
    """Record dropped chunks counter to Prometheus."""
    try:
        from src.utils.observability import record_asr_streaming_dropped_chunks
        record_asr_streaming_dropped_chunks(count)
    except Exception:
        pass
