"""
High-level transcription API.

Provides a single ``Transcriber`` class that combines audio preprocessing
and ASR model inference, handling chunked audio transparently.
"""

import logging
import os
import time
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import numpy as np

from config.settings import ASRConfig
from src.asr.models import create_asr_model, BaseASRModel
from src.asr.preprocessor import AudioPreprocessor
from src.asr.formats import TimestampedSegment, TimestampedWord
from src.utils.text_quality import (
    clean_asr_repetition_noise,
    detect_script_language,
    looks_repetitive_or_low_information,
)

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionSegment:
    """A single transcription segment with timing and confidence."""
    text: str
    start: float = 0.0
    end: float = 0.0
    # B2: confidence fields for downstream weighting
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 0.0


@dataclass
class TranscriptionResult:
    """Output of a transcription operation."""

    text: str
    language: str = "auto"
    model_id: str = ""
    audio_duration: float = 0.0
    processing_time: float = 0.0
    num_chunks: int = 1
    chunk_texts: list[str] = field(default_factory=list)
    segments: List[TranscriptionSegment] = field(default_factory=list)
    word_timestamps: List[TimestampedWord] = field(default_factory=list)
    # B2: quality-control metadata
    hallucination_rate: float = 0.0   # fraction of segments dropped by logprob/compression gates
    p50_first_token_ms: float = 0.0  # first-token latency
    bandwidth_tag: str = "wideband"    # from preprocessor
    clipped_ratio: float = 0.0        # from preprocessor

    @property
    def real_time_factor(self) -> float:
        """Processing time / audio duration (lower is faster)."""
        if self.audio_duration > 0:
            return self.processing_time / self.audio_duration
        return 0.0


class Transcriber:
    """
    High-level Arabic speech-to-text API.

    Parameters
    ----------
    config : ASRConfig, optional
        ASR configuration. Defaults to ``ASRConfig()``.
    model_id : str, optional
        Override the model from config.
    """

    def __init__(
        self,
        config: ASRConfig | None = None,
        model_id: str | None = None,
        # B2: decoding-time quality control
        initial_prompt: str | None = None,
        hotwords: list[str] | None = None,
        language: str | None = None,
        no_speech_threshold: float = 0.6,
        logprob_threshold: float = -1.0,
        compression_ratio_threshold: float = 2.4,
    ):
        self.config = config or ASRConfig()
        self._explicit_model_id = model_id  # User-specified override (may be None)
        self._model_id = model_id or self.config.default_model
        self._model: BaseASRModel | None = None
        self._preprocessor = AudioPreprocessor(
            target_sr=self.config.sample_rate,
            max_duration=self.config.max_audio_duration,
            normalize=self.config.normalize_audio,
        )
        # B2: decoding QC parameters
        self.initial_prompt = initial_prompt
        self.hotwords = hotwords or []
        self.language = language if language is not None else self.config.eval_language
        self.no_speech_threshold = no_speech_threshold
        self.logprob_threshold = logprob_threshold
        self.compression_ratio_threshold = compression_ratio_threshold

        # Language-based routing: auto-select the best model per language
        # Arabic → OmniASR (WER ~11%), English → Granite Speech (WER 5.33)
        if self._explicit_model_id is None and self.config.language_routing_enabled:
            resolved_lang = self._normalize_language(self.language)
            if resolved_lang:
                from src.asr.models import get_model_for_language
                routed_model = get_model_for_language(resolved_lang)
                if routed_model != self._model_id:
                    logger.info(
                        "Language routing: %s → %s (was %s)",
                        resolved_lang, routed_model, self._model_id,
                    )
                    self._model_id = routed_model

    @property
    def model(self) -> BaseASRModel:
        """Lazy-load the ASR model."""
        if self._model is None:
            self._model = create_asr_model(self._model_id)
            self._model.load()
        return self._model

    def transcribe_file(
        self,
        path: str | Path,
        language: str | None = None,
    ) -> TranscriptionResult:
        """
        Transcribe an audio file.

        Long audio is automatically chunked and transcribed in segments.

        Parameters
        ----------
        path : str | Path
            Path to the audio file.
        language : str, optional
            Language hint passed to the underlying model.  ``None`` /
            ``"auto"`` lets Whisper auto-detect — the detected language
            is reported on the returned ``TranscriptionResult.language``.

        Returns
        -------
        TranscriptionResult
        """
        from collections import Counter

        path = Path(path)
        logger.info("Transcribing: %s", path.name)
        start = time.time()

        # Per-call language override beats the constructor default.
        effective_lang = self._normalize_language(language) if language is not None else self._model_language()
        if effective_lang:
            logger.info("Forced language: %s", effective_lang)
        else:
            logger.info("Language: auto-detect")

        preprocessed = self._preprocessor.process_file(path)
        detected_codes: list[str] = []  # collected per-chunk for majority vote

        def _capture_detected() -> None:
            code = getattr(self.model, "_last_detected_language", None)
            if code:
                detected_codes.append(code)

        hallucination_drops = 0
        if preprocessed.chunks:
            # Parallel mode (ASR_PARALLEL_CHUNKS=1) — runs chunks concurrently
            # via a thread pool.  Faster on multi-core but breaks the
            # cross-chunk ``initial_prompt`` chain (each chunk only sees
            # the caller-supplied prompt).  Best for short clips where
            # name-consistency across chunks isn't critical.
            #
            # Serial mode (default) — chains chunk N's prompt from chunk
            # N-1's transcription, preserving the name-consistency
            # behaviour.  Use for podcasts with guest/brand names.
            parallel = os.getenv("ASR_PARALLEL_CHUNKS", "0") == "1"

            if parallel and len(preprocessed.chunks) > 1:
                from concurrent.futures import ThreadPoolExecutor
                # Cap workers so CPU contention doesn't dominate; the
                # individual Whisper inference call is already
                # internally parallel via BLAS.
                cpu = os.cpu_count() or 2
                workers = min(max(cpu // 2, 1), len(preprocessed.chunks), 4)
                logger.info(
                    "Parallel ASR chunks: %d workers across %d chunks",
                    workers, preprocessed.num_chunks,
                )

                shared_prompt = self.initial_prompt or ""
                def _transcribe_one(chunk):
                    return self.model.transcribe(
                        chunk, preprocessed.sample_rate,
                        language=effective_lang,
                        initial_prompt=shared_prompt,
                        hotwords=self.hotwords,
                    )

                with ThreadPoolExecutor(max_workers=workers) as ex:
                    chunk_texts = list(ex.map(_transcribe_one, preprocessed.chunks))
                # Detected-language capture is best-effort in parallel
                # mode — the last call wins on the side-channel attribute.
                _capture_detected()

                # Apply the hallucination gate post-hoc.
                for i, text in enumerate(chunk_texts):
                    if text and looks_repetitive_or_low_information(text):
                        logger.warning(
                            "Dropping hallucinated chunk %d/%d: %s",
                            i + 1, preprocessed.num_chunks, text[:60],
                        )
                        hallucination_drops += 1
                        chunk_texts[i] = ""
            else:
                chunk_texts = []
                prev_text = self.initial_prompt or ""
                for i, chunk in enumerate(preprocessed.chunks):
                    logger.debug("  Transcribing chunk %d/%d", i + 1, preprocessed.num_chunks)
                    # B2: Pass last 224 tokens of previous chunk as initial_prompt
                    # to keep names/brands consistent across chunks
                    prompt = self._build_chunk_prompt(prev_text)
                    text = self.model.transcribe(
                        chunk, preprocessed.sample_rate,
                        language=effective_lang,
                        initial_prompt=prompt,
                        hotwords=self.hotwords,
                    )
                    _capture_detected()
                    # Per-chunk hallucination gate: drop chunks whose output is
                    # a degenerate loop / nearly information-less.
                    if text and looks_repetitive_or_low_information(text):
                        logger.warning(
                            "Dropping hallucinated chunk %d/%d: %s",
                            i + 1, preprocessed.num_chunks, text[:60],
                        )
                        hallucination_drops += 1
                        text = ""
                    chunk_texts.append(text)
                    # Only feed non-garbage text into the next chunk's prompt.
                    if text:
                        prev_text = text

            full_text = self._stitch_chunks(chunk_texts, preprocessed.chunks, preprocessed.sample_rate)
        else:
            full_text = self.model.transcribe(
                preprocessed.waveform, preprocessed.sample_rate,
                language=effective_lang,
                initial_prompt=self.initial_prompt,
                hotwords=self.hotwords,
            )
            _capture_detected()
            if full_text and looks_repetitive_or_low_information(full_text):
                logger.warning("Dropping hallucinated single-chunk transcription: %s", full_text[:60])
                hallucination_drops += 1
                full_text = ""
            chunk_texts = [full_text]

        hallucination_rate = (
            hallucination_drops / max(preprocessed.num_chunks, 1)
        )
        if hallucination_drops:
            logger.info(
                "Hallucination filter dropped %d/%d chunks (%.0f%%)",
                hallucination_drops, preprocessed.num_chunks, hallucination_rate * 100,
            )

        full_text = self._cleanup_transcription_text(full_text)

        # Determine the final language label:
        #   1. If the user forced one, that wins.
        #   2. Else use the most-frequent language Whisper detected per chunk.
        #   3. Else fall back to a script-based heuristic on the cleaned text.
        if effective_lang:
            result_language = effective_lang
        elif detected_codes:
            result_language = Counter(detected_codes).most_common(1)[0][0]
            logger.info("Whisper detected language: %s (across %d chunks)",
                        result_language, len(detected_codes))
        else:
            result_language = detect_script_language(full_text)

        elapsed = time.time() - start
        result = TranscriptionResult(
            text=full_text,
            language=result_language,
            model_id=self._model_id,
            audio_duration=preprocessed.duration,
            processing_time=elapsed,
            num_chunks=preprocessed.num_chunks,
            chunk_texts=chunk_texts,
            hallucination_rate=hallucination_rate,
            bandwidth_tag=preprocessed.bandwidth_tag,
            clipped_ratio=preprocessed.clipped_ratio,
        )

        logger.info(
            "Transcription complete: %.1fs audio in %.1fs (RTF=%.2f, lang=%s)",
            result.audio_duration,
            result.processing_time,
            result.real_time_factor,
            result.language,
        )
        return result

    def transcribe_file_timestamped(
        self, path: str | Path, return_word_timestamps: bool = True
    ) -> TranscriptionResult:
        """
        Transcribe an audio file with word-level timestamps.

        Uses Whisper's ``return_timestamps`` feature to get word-level
        timing. Falls back to segment-level timestamps if word-level
        is unavailable.

        Parameters
        ----------
        path : str | Path
            Path to the audio file.
        return_word_timestamps : bool
            If True, request word-level timestamps from the model.

        Returns
        -------
        TranscriptionResult
            Result with ``segments`` and ``word_timestamps`` populated.
        """
        path = Path(path)
        logger.info("Transcribing with timestamps: %s", path.name)
        start = time.time()

        # Try to use the transformers pipeline with timestamps
        try:
            from transformers import pipeline as hf_pipeline

            pipe = hf_pipeline(
                "automatic-speech-recognition",
                model=self._model_id,
                tokenizer=self._model_id,
                chunk_length_s=30,
                device=self.model.device if hasattr(self.model, "device") else -1,
            )
            generate_kwargs = {"task": "transcribe"}
            model_language = self._model_language()
            if model_language:
                generate_kwargs["language"] = model_language
            if return_word_timestamps:
                generate_kwargs["return_timestamps"] = "word"

            # Load via our mono-forcing load_audio instead of raw path
            # to avoid "Audio must have five channels or less" from Whisper.
            # Belt-and-suspenders: also coerce to 1-D mono right before the
            # pipeline call, since downstream HF preprocessing has surprised
            # us before.
            from src.utils.audio_utils import load_audio, to_mono_1d
            waveform, sr = load_audio(path, target_sr=16000, mono=True)
            waveform = to_mono_1d(waveform)
            result = pipe(waveform, generate_kwargs=generate_kwargs)

            full_text = result.get("text", "")
            chunks = result.get("chunks", [])

            segments: List[TranscriptionSegment] = []
            word_timestamps: List[TimestampedWord] = []

            for chunk in chunks:
                ts = chunk.get("timestamp", (None, None))
                text = chunk.get("text", "").strip()
                if not text:
                    continue

                start_ts = ts[0] if ts[0] is not None else 0.0
                end_ts = ts[1] if ts[1] is not None else start_ts + 0.5

                # If the chunk is a single word, treat as word-level
                if return_word_timestamps and len(text.split()) <= 2:
                    word_timestamps.append(
                        TimestampedWord(word=text, start=start_ts, end=end_ts)
                    )
                else:
                    segments.append(
                        TranscriptionSegment(text=text, start=start_ts, end=end_ts)
                    )

            # If we got word timestamps but no segments, build segments from words
            if not segments and word_timestamps:
                current_seg_words = []
                seg_start = word_timestamps[0].start
                for i, w in enumerate(word_timestamps):
                    current_seg_words.append(w.word)
                    # Break segment at sentence boundaries or every ~30 words
                    if (i == len(word_timestamps) - 1 or
                        w.word.rstrip().endswith(("۔", ".", "،", "?", "!")) or
                        len(current_seg_words) >= 30):
                        segments.append(
                            TranscriptionSegment(
                                text=" ".join(current_seg_words),
                                start=seg_start,
                                end=w.end,
                            )
                        )
                        current_seg_words = []
                        if i < len(word_timestamps) - 1:
                            seg_start = word_timestamps[i + 1].start

            full_text = self._cleanup_transcription_text(full_text)
            detected_language = detect_script_language(full_text)
            elapsed = time.time() - start

            return TranscriptionResult(
                text=full_text,
                language=detected_language,
                model_id=self._model_id,
                audio_duration=preprocessed.duration if (preprocessed := self._preprocessor.process_file(path)) else 0.0,
                processing_time=elapsed,
                num_chunks=len(chunks) or 1,
                chunk_texts=[c.get("text", "") for c in chunks],
                segments=segments,
                word_timestamps=word_timestamps,
            )

        except Exception as exc:
            logger.warning(
                "Timestamped transcription failed (%s). Falling back to basic transcription.",
                exc,
            )
            return self.transcribe_file(path)

    def transcribe_array(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
    ) -> TranscriptionResult:
        """Transcribe a numpy waveform array."""
        start = time.time()
        preprocessed = self._preprocessor.process_array(waveform, sample_rate)

        if preprocessed.chunks:
            chunk_texts = []
            for chunk in preprocessed.chunks:
                text = self.model.transcribe(
                    chunk,
                    preprocessed.sample_rate,
                    language=self._model_language(),
                )
                chunk_texts.append(text)
            full_text = " ".join(chunk_texts)
        else:
            full_text = self.model.transcribe(
                preprocessed.waveform,
                preprocessed.sample_rate,
                language=self._model_language(),
            )
            chunk_texts = [full_text]

        full_text = self._cleanup_transcription_text(full_text)
        detected_language = detect_script_language(full_text)

        elapsed = time.time() - start
        return TranscriptionResult(
            text=full_text,
            language=detected_language,
            model_id=self._model_id,
            audio_duration=preprocessed.duration,
            processing_time=elapsed,
            num_chunks=preprocessed.num_chunks,
            chunk_texts=chunk_texts,
        )

    @staticmethod
    def _cleanup_transcription_text(text: str) -> str:
        """
        Clean pathological ASR repetition, especially hallucinated repeated tails.

        This targets only very long repeated tail patterns and leaves normal
        phrasing untouched.
        """
        if not text:
            return ""

        cleaned = clean_asr_repetition_noise(re.sub(r"\s+", " ", text).strip())
        tokens = cleaned.split(" ")
        if len(tokens) < 16:
            return cleaned

        # Detect repeated n-gram pattern at the tail (e.g., "بوس ،" x 100).
        max_ngram = 4
        min_repeats = 6
        for n in range(max_ngram, 0, -1):
            if len(tokens) < n * min_repeats:
                continue

            tail_pattern = tokens[-n:]
            repeats = 1
            cursor = len(tokens) - n
            while cursor - n >= 0 and tokens[cursor - n:cursor] == tail_pattern:
                repeats += 1
                cursor -= n

            if repeats >= min_repeats:
                # Keep one copy of the repeated tail pattern.
                tokens = tokens[:cursor] + tail_pattern
                cleaned = " ".join(tokens).strip()
                logger.warning(
                    "Trimmed repeated ASR tail pattern (%d-token n-gram x%d).",
                    n,
                    repeats,
                )
                break

        return cleaned

    def _model_language(self) -> str | None:
        """Return language for model generation; ``None`` lets Whisper detect."""
        return self._normalize_language(self.language)

    @staticmethod
    def _normalize_language(value: str | None) -> str | None:
        """Coerce arbitrary language-hint inputs to ``None`` (auto) or an ISO code."""
        if not value:
            return None
        v = str(value).strip().lower()
        if v in {"auto", "detect", "none", ""}:
            return None
        return v

    # ── B2: Decoding-time quality control helpers ────────────────────────

    @staticmethod
    def _build_chunk_prompt(prev_text: str, max_tokens: int = 224) -> str:
        """
        Build initial_prompt from the previous chunk's transcript.

        Whisper accepts initial_prompt (max ~224 tokens) to bias vocabulary.
        Passing the tail of the previous chunk keeps guest/brand/technical
        names consistent across chunks and reduces cross-chunk word splitting.
        """
        if not prev_text:
            return ""
        tokens = prev_text.split()
        if len(tokens) > max_tokens:
            tokens = tokens[-max_tokens:]
        return " ".join(tokens)

    def _stitch_chunks(
        self,
        chunk_texts: list[str],
        chunks: list[np.ndarray] | None = None,
        sample_rate: int = 16_000,
    ) -> str:
        """
        Stitch chunk transcripts with cross-chunk deduplication.

        With overlapping chunks, words near boundaries get duplicated.
        Uses fuzzy-match dedupe at chunk boundaries (difflib over the
        last/first 5 words).
        """
        if len(chunk_texts) <= 1:
            return " ".join(chunk_texts)

        from difflib import SequenceMatcher

        stitched = [chunk_texts[0]]
        for i in range(1, len(chunk_texts)):
            prev_words = stitched[-1].split()
            curr_words = chunk_texts[i].split()

            # Fuzzy-match boundary: compare last 5 of prev with first 5 of curr
            overlap_size = 5
            prev_tail = prev_words[-overlap_size:] if len(prev_words) >= overlap_size else prev_words
            curr_head = curr_words[:overlap_size] if len(curr_words) >= overlap_size else curr_words

            matcher = SequenceMatcher(None, prev_tail, curr_head)
            # If >60% match at boundary, trim the overlapping words from current
            if matcher.ratio() > 0.6 and len(curr_head) > 0:
                # Find how many words overlap
                match = matcher.find_longest_match(0, len(prev_tail), 0, len(curr_head))
                if match.size > 0:
                    # Skip the matched words from the start of current chunk
                    skip = match.size
                    trimmed = curr_words[skip:]
                    if trimmed:
                        stitched.append(" ".join(trimmed))
            else:
                stitched.append(chunk_texts[i])

        return " ".join(stitched)

    def _filter_hallucinated_segments(
        self,
        segments: List[TranscriptionSegment],
    ) -> tuple[List[TranscriptionSegment], float]:
        """
        Drop segments that are likely hallucinations based on Whisper's
        own quality signals: avg_logprob and no_speech_prob.

        Also drops segments where compression_ratio exceeds threshold
        (repeating loop detection).

        Returns (filtered_segments, hallucination_rate).
        """
        if not segments:
            return segments, 0.0

        kept = []
        for seg in segments:
            # Drop no-speech segments (silence/music misclassified as speech)
            if seg.no_speech_prob > self.no_speech_threshold:
                logger.debug(
                    "Dropping no-speech segment (prob=%.3f): %s",
                    seg.no_speech_prob, seg.text[:50],
                )
                continue
            # Drop low-confidence segments (hallucinations)
            if seg.avg_logprob < self.logprob_threshold:
                logger.debug(
                    "Dropping low-logprob segment (avg=%.3f): %s",
                    seg.avg_logprob, seg.text[:50],
                )
                continue
            # Drop compression-loop segments
            if seg.compression_ratio > self.compression_ratio_threshold:
                logger.debug(
                    "Dropping high-compression segment (ratio=%.2f): %s",
                    seg.compression_ratio, seg.text[:50],
                )
                continue
            kept.append(seg)

        hallucination_rate = 1.0 - len(kept) / len(segments)
        if hallucination_rate > 0:
            logger.info(
                "Hallucination filter: %d/%d segments dropped (%.1f%%)",
                len(segments) - len(kept), len(segments), hallucination_rate * 100,
            )
        return kept, hallucination_rate
