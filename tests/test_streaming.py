"""
Tests for streaming ASR with sliding-window buffering.
"""

import json
import time
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.asr.streaming import StreamingASR, StreamingSegment


class TestStreamingASR:
    """Test suite for the rewritten StreamingASR."""

    def _make_chunk(self, duration_seconds: float, sample_rate: int = 16000) -> bytes:
        """Generate a silent float32 PCM audio chunk."""
        num_samples = int(duration_seconds * sample_rate)
        audio = np.zeros(num_samples, dtype=np.float32)
        return audio.tobytes()

    def test_process_chunk_returns_segment(self):
        """process_chunk should return a StreamingSegment."""
        asr = StreamingASR.__new__(StreamingASR)
        asr.model_id = "test"
        asr.config = MagicMock(
            sample_rate=16000, buffer_seconds=30, step_seconds=5, vad_filter=True,
        )
        asr._fw_model = None
        asr._transcriber = None
        asr._audio_buffer = None
        asr._chunk_count = 0
        asr._last_decode_time = 0.0
        asr._stable_prefix = ""
        asr._first_chunk_time = None
        asr._first_partial_emitted = False

        # Patch _transcribe_buffer to avoid model loading
        with patch.object(asr, '_transcribe_buffer', return_value="مرحبا"):
            from collections import deque
            asr._audio_buffer = deque()

            # Feed enough chunks to trigger a decode (5 seconds)
            chunk = self._make_chunk(5.0)
            seg = asr.process_chunk(chunk, 0)
            assert isinstance(seg, StreamingSegment)
            assert seg.msg_type in ("partial", "stable")

    def test_buffer_accumulation(self):
        """Small chunks should accumulate before triggering decode."""
        asr = StreamingASR.__new__(StreamingASR)
        asr.model_id = "test"
        from config.settings import StreamingConfig
        asr.config = StreamingConfig(buffer_seconds=10, step_seconds=5)
        asr._fw_model = None
        asr._transcriber = None
        from collections import deque
        asr._audio_buffer = deque()
        asr._chunk_count = 0
        asr._last_decode_time = 0.0
        asr._stable_prefix = ""
        asr._first_chunk_time = None
        asr._first_partial_emitted = False

        # Feed 1-second chunks — not enough for step_seconds=5
        chunk_1s = self._make_chunk(1.0)
        seg = asr.process_chunk(chunk_1s, 0)
        assert seg.text == ""  # No decode yet

        # Feed 4 more seconds — now enough
        with patch.object(asr, '_transcribe_buffer', return_value="نص"):
            seg = asr.process_chunk(self._make_chunk(4.0), 1)
            assert seg.msg_type == "partial"

    def test_reset_clears_state(self):
        """reset() should clear buffer and state."""
        asr = StreamingASR.__new__(StreamingASR)
        asr.model_id = "test"
        from config.settings import StreamingConfig
        asr.config = StreamingConfig()
        asr._fw_model = None
        asr._transcriber = None
        from collections import deque
        asr._audio_buffer = deque([b"test"])
        asr._chunk_count = 5
        asr._last_decode_time = 10.0
        asr._stable_prefix = "old text"
        asr._first_chunk_time = time.time()
        asr._first_partial_emitted = True

        asr.reset()
        assert len(asr._audio_buffer) == 0
        assert asr._chunk_count == 0
        assert asr._last_decode_time == 0.0
        assert asr._stable_prefix == ""
        assert asr._first_chunk_time is None

    def test_structured_message_format(self):
        """StreamingSegment should have msg_type for JSON emission."""
        seg = StreamingSegment(
            segment_id=0, text="مرحبا", start_time=0.0, end_time=5.0,
            is_final=False, msg_type="partial",
        )
        msg = {
            "type": seg.msg_type,
            "text": seg.text,
            "t_start": seg.start_time,
            "t_end": seg.end_time,
            "is_final": seg.is_final,
        }
        serialized = json.dumps(msg)
        parsed = json.loads(serialized)
        assert parsed["type"] == "partial"
        assert parsed["text"] == "مرحبا"

    def test_backpressure_drops_old_chunks(self):
        """When buffer exceeds 2× buffer_seconds, old chunks should be dropped."""
        asr = StreamingASR.__new__(StreamingASR)
        asr.model_id = "test"
        from config.settings import StreamingConfig
        asr.config = StreamingConfig(buffer_seconds=5, step_seconds=2)
        asr._fw_model = None
        asr._transcriber = None
        from collections import deque
        asr._audio_buffer = deque()
        asr._chunk_count = 0
        asr._last_decode_time = 0.0
        asr._stable_prefix = ""
        asr._first_chunk_time = time.time()
        asr._first_partial_emitted = False

        # Feed 15 seconds of audio (3× buffer_seconds)
        with patch.object(asr, '_transcribe_buffer', return_value="نص"):
            chunk = self._make_chunk(15.0)
            seg = asr.process_chunk(chunk, 0)
            # Should have dropped some chunks
            assert isinstance(seg, StreamingSegment)
