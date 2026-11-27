"""
Podcast Summarizer with Keyword Spotting.

Specialized module for processing Arabic podcasts:
- Transcribe audio using pretrained Arabic ASR
- Generate concise summary
- Spot keywords (topics, important terms)
- Enable semantic search across podcast content

Pipeline: Audio → ASR → Transcript → Summary + Keywords + Embeddings → Search
"""

import logging
import os
import re
import threading
import time
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

from config.settings import ASRConfig, SearchConfig
from src.asr.transcriber import Transcriber, TranscriptionResult
from src.summarization.summarizer import Summarizer, SummaryResult
from src.embeddings.encoder import SemanticEncoder
from src.advanced.keyword_spotting import KeywordSpotter, KeywordSpottingResult
from src.advanced.diarization import SpeakerDiarizer, DiarizationResult, SpeakerSegment
from src.advanced.speaker_id import SpeakerIdentifier
from src.utils.audio_downloader import AudioDownloader, AudioDownloadError
from src.search.retriever import SemanticRetriever

logger = logging.getLogger(__name__)


@dataclass
class PodcastResult:
    """Result from processing a podcast episode."""

    audio_path: str = ""
    podcast_title: str = ""
    transcription: TranscriptionResult | None = None
    summary: SummaryResult | None = None
    keywords: KeywordSpottingResult | None = None
    diarization: DiarizationResult | None = None
    speaker_names: Dict[str, str] = field(default_factory=dict)  # speaker_id → name
    embedding: np.ndarray | None = None
    indexed: bool = False
    episode_id: str = ""
    submitted_by: str = ""

    # Timing per stage (seconds)
    timings: Dict[str, float] = field(default_factory=dict)

    @property
    def total_time(self) -> float:
        return sum(self.timings.values())

    @property
    def transcript_text(self) -> str:
        return self.transcription.text if self.transcription else ""

    @property
    def summary_text(self) -> str:
        return self.summary.summary if self.summary else ""

    @property
    def keyword_list(self) -> List[str]:
        """Return list of spotted keywords."""
        if self.keywords and self.keywords.has_matches:
            return [m.keyword for m in self.keywords.matches]
        return []


class PodcastSummarizer:
    """
    Specialized podcast processing pipeline for Arabic audio.

    This module combines:
    1. Arabic ASR (Whisper Small Arabic - pretrained)
    2. Text Summarization (AraT5 - pretrained)
    3. Keyword Spotting (semantic + substring matching)
    4. Semantic Embeddings (LaBSE - pretrained)

    Parameters
    ----------
    asr_model : str, optional
        ASR model ID. Default is Whisper Small Arabic.
    summarization_model : str, optional
        Summarization model ID. Default is AraT5.
    embedding_model : str, optional
        Embedding model ID. Default is LaBSE.
    """

    def __init__(
        self,
        asr_model: str | None = None,
        summarization_model: str | None = None,
        embedding_model: str | None = None,
        download_dir: str | Path | None = None,
        auto_index: bool = True,
        enable_diarization: bool = False,
        search_top_k: int = 5,
    ):
        # Use pretrained Arabic models by default
        self._asr_model_id = asr_model or os.getenv("ASR_MODEL", ASRConfig().default_model)
        self._summarization_model_id = summarization_model or "malmarjeh/t5-arabic-text-summarization"
        self._embedding_model_id = embedding_model or "sentence-transformers/LaBSE"

        # Lazy-loaded components
        self._transcriber: Transcriber | None = None
        self._summarizer: Summarizer | None = None
        self._encoder: SemanticEncoder | None = None
        self._keyword_spotter: KeywordSpotter | None = None
        self._audio_downloader: AudioDownloader | None = None
        self._speaker_diarizer: SpeakerDiarizer | None = None
        self._speaker_identifier: SpeakerIdentifier | None = None
        self._known_speakers: Dict[str, np.ndarray] = {}  # name → embedding
        # Locks for the parallel stages 3/4/5 path: enrolled-speaker dict
        # is read by Stage 4 (identification) while Stage 3 keyword spotting
        # may trigger an enroll, and pyannote's Pipeline is not thread-safe
        # so concurrent diarize() calls on the same instance must be serialised.
        self._known_speakers_lock = threading.RLock()
        self._diarizer_lock = threading.Lock()
        self._retriever: SemanticRetriever | None = None
        self._segment_retriever: SemanticRetriever | None = None
        self._episode_counter = 0
        self._download_dir = download_dir
        self._indexed_episodes: Dict[str, Dict] = {}
        self._indexed_segments: Dict[str, Dict] = {}
        self._auto_index = auto_index
        self._enable_diarization = enable_diarization
        self._search_config = SearchConfig(top_k=search_top_k)

    # ── Lazy-loaded components ────────────────────────────────────────────

    @property
    def transcriber(self) -> Transcriber:
        # Default transcriber (used when language is unknown / non-Arabic /
        # non-English).  Language-aware routing lives in
        # ``_pick_transcriber_for_language``.
        if self._transcriber is None:
            self._transcriber = Transcriber(model_id=self._asr_model_id)
        return self._transcriber

    # ── Language-aware ASR routing ─────────────────────────────────────
    # For Arabic, OmniASR (Meta's omnilingual model) consistently
    # transcribes more accurately than Whisper Small Arabic on dialectal
    # speech.  Falls back to Whisper if OmniASR fails to load (e.g. on
    # Windows without WSL, or when fairseq2 import fails).

    _ASR_BY_LANG = {
        "ar": os.getenv("ASR_AR", "openai/whisper-medium"),
        "en": os.getenv("ASR_EN", "openai/whisper-small"),
    }

    def _pick_transcriber_for_language(self, lang: str | None) -> Transcriber:
        """
        Return a Transcriber tuned for the language hint.

        For ``"ar"`` we try OmniASR first; on any failure (missing WSL,
        no fairseq2, model file absent) we silently fall back to the
        default Whisper transcriber so the pipeline still runs.
        """
        code = (lang or "").lower().strip()[:2]
        cache = getattr(self, "_transcribers_by_lang", None)
        if cache is None:
            cache = {}
            self._transcribers_by_lang = cache  # type: ignore[attr-defined]

        # Auto / unknown → default Whisper.
        if code not in self._ASR_BY_LANG:
            return self.transcriber

        if code in cache:
            return cache[code]

        target_model = self._ASR_BY_LANG[code]
        # If the user already configured the same model as default, reuse.
        if target_model == self._asr_model_id:
            cache[code] = self.transcriber
            return self.transcriber

        try:
            logger.info("Loading ASR for lang=%s → %s", code, target_model)
            tx = Transcriber(model_id=target_model)
            # Force a load so OmniASR's WSL/fairseq2 init failures surface
            # NOW instead of mid-podcast.  Touching the .model property
            # triggers create_asr_model + load.
            _ = tx.model  # may raise
            cache[code] = tx
            return tx
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "ASR for lang=%s (%s) unavailable: %s — falling back to %s",
                code, target_model, exc, self._asr_model_id,
            )
            cache[code] = self.transcriber
            return self.transcriber

    @property
    def summarizer(self) -> Summarizer:
        # Default Arabic summarizer; for language-aware routing use
        # ``_pick_summarizer_for_language``.
        if self._summarizer is None:
            self._summarizer = Summarizer(model_id=self._summarization_model_id)
        return self._summarizer

    # ── Language-aware summarizer routing ───────────────────────────────
    # Three lazy-loaded summarizers; each instantiated on first request
    # for its language family.  Memory-cheap because Summarizer itself
    # lazy-loads the underlying transformer on first .summarize() call.

    _SUMMARIZER_BY_LANG = {
        # AraBART produces noticeably more coherent multi-sentence Arabic
        # summaries than AraT5 in our podcast tests; AraT5 stays available
        # via SUMMARIZER_AR override for users who prefer it.
        "ar": os.getenv("SUMMARIZER_AR", "abdalrahmanshahrour/arabartsummarization"),
        "en": os.getenv("SUMMARIZER_EN", "facebook/bart-large-cnn"),
        # Multilingual fallback — mT5 handles ~100 languages.
        "multi": "ahmed0189/mT5-Arabic-text-summarization",
    }

    @staticmethod
    def _strip_transcript_markers(text: str) -> str:
        """
        Remove timestamp / speaker prefixes like ``[0:12] speaker_0:`` so the
        summarizer sees natural prose, not structured metadata.  Whisper
        sometimes emits these inline; the diarizer adds them too.
        """
        if not text:
            return text
        # ``[mm:ss]`` or ``[m:ss]`` prefixes anywhere in a line
        text = re.sub(r"\[\d{1,3}:\d{2}\]\s*", "", text)
        # ``speaker_0:`` / ``Speaker 1:`` / ``SPEAKER_2 :`` prefixes
        text = re.sub(r"(?im)^\s*speaker[_\s]?\d+\s*:\s*", "", text)
        text = re.sub(r"(?im)\bspeaker[_\s]?\d+\s*:\s*", "", text)
        return re.sub(r"\s+", " ", text).strip()

    def _pick_summarizer_for_language(self, lang: str | None) -> Summarizer:
        """Return a Summarizer instance tuned for the detected/forced language."""
        code = (lang or "").lower().strip()[:2]
        if code == "ar":
            family = "ar"
        elif code == "en":
            family = "en"
        else:
            family = "multi"

        cache = getattr(self, "_summarizers_by_family", None)
        if cache is None:
            cache = {}
            self._summarizers_by_family = cache  # type: ignore[attr-defined]

        if family not in cache:
            model_id = self._SUMMARIZER_BY_LANG[family]
            logger.info("Loading summarizer for lang=%s → %s", family, model_id)
            cache[family] = Summarizer(model_id=model_id)
        return cache[family]

    @staticmethod
    def _transcript_is_summarizable(text: str) -> bool:
        """Quality gate — refuse to summarize garbage to avoid garbage-in-garbage-out."""
        if not text:
            return False
        tokens = text.split()
        if len(tokens) < 30:
            return False
        unique_ratio = len(set(tokens)) / max(len(tokens), 1)
        return unique_ratio >= 0.20

    @property
    def encoder(self) -> SemanticEncoder:
        if self._encoder is None:
            self._encoder = SemanticEncoder(model_id=self._embedding_model_id)
        return self._encoder

    @property
    def keyword_spotter(self) -> KeywordSpotter:
        if self._keyword_spotter is None:
            self._keyword_spotter = KeywordSpotter()
        return self._keyword_spotter

    @property
    def audio_downloader(self) -> AudioDownloader:
        if self._audio_downloader is None:
            self._audio_downloader = AudioDownloader(output_dir=self._download_dir)
        return self._audio_downloader

    @property
    def speaker_diarizer(self) -> SpeakerDiarizer:
        if self._speaker_diarizer is None:
            self._speaker_diarizer = SpeakerDiarizer()
        return self._speaker_diarizer

    @property
    def speaker_identifier(self) -> SpeakerIdentifier:
        if self._speaker_identifier is None:
            self._speaker_identifier = SpeakerIdentifier()
        return self._speaker_identifier

    def _release_model(self, attr_name: str) -> None:
        """Aggressively free a lazy-loaded model to prevent OOM on Windows."""
        import gc
        import time

        obj = getattr(self, attr_name, None)
        if obj is not None:
            # Drop the instance reference so the property recreates on next access
            setattr(self, attr_name, None)
            # Explicitly delete the local reference
            del obj
            # Multiple GC passes + generation collection
            gc.collect()
            gc.collect()
            gc.collect()
            # Empty PyTorch caches if available
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                    torch.mps.empty_cache()
            except Exception:
                pass
            # Brief sleep lets the OS paging subsystem reclaim committed pages
            time.sleep(1.5)
            logger.info("Released %s — memory freed", attr_name)

    # Persistent enrolled-speaker store on disk.  Survives API restarts.
    ENROLLED_SPEAKERS_PATH = Path("outputs/speakers/enrolled.json")

    def _ensure_enrolled_loaded(self) -> None:
        """Lazy-load enrolled speakers from disk on first identification call."""
        if getattr(self, "_enrolled_loaded", False):
            return
        try:
            count = self.speaker_identifier.load_enrolled(self.ENROLLED_SPEAKERS_PATH)
            # Mirror into _known_speakers for back-compat with anything that
            # still reads that dict directly.
            with self._known_speakers_lock:
                self._known_speakers.update(self.speaker_identifier.enrolled_speakers)
            if count:
                logger.info("Auto-loaded %d enrolled speaker(s).", count)
        except Exception:
            logger.exception("Could not auto-load enrolled speakers from %s",
                             self.ENROLLED_SPEAKERS_PATH)
        self._enrolled_loaded = True  # type: ignore[attr-defined]

    def enroll_speaker(self, name: str, audio_path: str | Path) -> None:
        """
        Enroll a known speaker by extracting and storing their voice embedding.

        Delegates to ``SpeakerIdentifier.enroll_speaker`` so the canonical
        enrollment store lives on the identifier itself; mirrors into
        ``self._known_speakers`` for back-compat.  Persists to disk so the
        enrollment survives a process restart.
        """
        self.speaker_identifier.enroll_speaker(name, audio_path)
        # Mirror into the local dict (other callers read it directly).
        with self._known_speakers_lock:
            self._known_speakers[name] = self.speaker_identifier.enrolled_speakers[name]
        # Persist immediately — atomic write, safe to call repeatedly.
        try:
            self.speaker_identifier.save_enrolled(self.ENROLLED_SPEAKERS_PATH)
        except Exception:
            logger.exception("Failed to persist enrolled speakers to %s",
                             self.ENROLLED_SPEAKERS_PATH)
        logger.info("Enrolled speaker '%s' from %s", name, audio_path)

    @property
    def retriever(self) -> SemanticRetriever:
        if self._retriever is None:
            self._retriever = SemanticRetriever(
                encoder=self.encoder,
                config=self._search_config,
            )
        return self._retriever

    @property
    def segment_retriever(self) -> SemanticRetriever:
        if self._segment_retriever is None:
            self._segment_retriever = SemanticRetriever(
                encoder=self.encoder,
                config=self._search_config,
            )
        return self._segment_retriever

    @property
    def indexed_count(self) -> int:
        """Number of episodes currently indexed for semantic search."""
        return len(self._indexed_episodes)

    @property
    def indexed_segment_count(self) -> int:
        """Number of timestamped segments indexed for segment-level search."""
        return len(self._indexed_segments)

    # ── Core Pipeline ─────────────────────────────────────────────────────

    @staticmethod
    def _ensure_mono_wav(audio_path: str | Path) -> Path:
        """
        Convert audio to mono 16kHz WAV if needed.

        Whisper's feature extractor rejects multi-channel audio on Windows
        where soundfile may not downmix correctly. This pre-conversion
        guarantees a clean mono signal.
        """
        import subprocess
        import tempfile
        from src.utils.audio_utils import _detect_ffmpeg_executable

        audio_path = Path(audio_path)
        if audio_path.suffix.lower() == ".wav":
            # Check if already mono 16kHz
            try:
                import soundfile as sf
                info = sf.info(str(audio_path))
                if info.channels == 1 and info.samplerate == 16000:
                    return audio_path
            except Exception:
                pass

        ffmpeg_exe = _detect_ffmpeg_executable()
        if ffmpeg_exe is None:
            # No ffmpeg — return as-is and hope load_audio handles it
            return audio_path

        tmp_wav = Path(tempfile.mktemp(suffix="_mono16k.wav"))
        try:
            cmd = [
                str(ffmpeg_exe), "-y", "-i", str(audio_path),
                "-ac", "1", "-ar", "16000", str(tmp_wav),
            ]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            logger.info("Pre-converted to mono 16kHz WAV: %s → %s", audio_path.name, tmp_wav.name)
            return tmp_wav
        except Exception as exc:
            logger.warning("Mono WAV pre-conversion failed: %s; using original", exc)
            try:
                tmp_wav.unlink(missing_ok=True)
            except Exception:
                pass
            return audio_path

    def process_podcast(
        self,
        audio_path: str | Path,
        podcast_title: str = "",
        episode_id: str | None = None,
        custom_keywords: List[str] | None = None,
        submitted_by: str = "",
        job_id: str | None = None,
        language: str | None = None,
    ) -> PodcastResult:
        """
        Process a podcast episode through the full pipeline.

        Pipeline steps:
        1. Transcribe audio to Arabic text
        2. Summarize the transcript
        3. Spot keywords in the transcript
        4. Generate semantic embeddings
        5. (Optional) Index for search

        Parameters
        ----------
        audio_path : str | Path
            Path to podcast audio file.
        podcast_title : str
            Title of the podcast episode.
        episode_id : str, optional
            Unique identifier for the episode.
        custom_keywords : list[str], optional
            Custom keywords to spot (in addition to default keywords).

        Returns
        -------
        PodcastResult
        Complete result with transcript, summary, keywords, and metadata.
        """
        audio_path = Path(audio_path)
        if episode_id is None:
            self._episode_counter += 1
            episode_id = f"episode_{self._episode_counter:04d}"

        result = PodcastResult(
            audio_path=str(audio_path),
            podcast_title=podcast_title or audio_path.stem,
            episode_id=episode_id,
            submitted_by=submitted_by,
        )

        # Progress helper — updates job store for SSE streaming
        # Accumulated outputs are sent with each update so the frontend
        # can render completed stages progressively.
        _stage_outputs: Dict = {}

        def _progress(stage: str, pct: int, detail: str = "", output: Dict | None = None):
            if output:
                _stage_outputs.update(output)
            if job_id:
                try:
                    from src.api.jobs import update_job
                    update_job(job_id, status="processing", result={
                        "stage": stage, "percent": pct, "detail": detail,
                        "episode_id": episode_id,
                        "outputs": _stage_outputs,
                    })
                except Exception:
                    pass

        logger.info("=" * 60)
        logger.info("Processing Podcast: %s", result.podcast_title)
        logger.info("=" * 60)

        # Pre-convert audio to mono WAV to avoid multi-channel Whisper errors
        audio_path = self._ensure_mono_wav(audio_path)

        # Stage 1: ASR (Transcription) — language-routed when forced
        chosen_transcriber = self._pick_transcriber_for_language(language)
        chosen_asr_model = chosen_transcriber._model_id  # noqa: SLF001
        _progress("transcription", 10, f"Transcribing with {chosen_asr_model}")
        logger.info(
            "Stage 1: Transcribing audio with %s (language=%s)",
            chosen_asr_model, language or "auto",
        )
        t0 = time.time()
        try:
            result.transcription = chosen_transcriber.transcribe_file(audio_path, language=language)
        except Exception as exc:
            # Runtime fallback: some backends (notably OmniASR via WSL) only
            # surface "model not found" failures when transcribe is invoked,
            # not at load time, so the picker's load-time fallback can't
            # catch them.  Retry on the default Whisper transcriber.
            if chosen_transcriber is self.transcriber:
                raise
            logger.warning(
                "ASR backend %s failed at transcribe-time (%s) — "
                "falling back to default %s.",
                chosen_asr_model, exc, self._asr_model_id,
            )
            # Drop the broken transcriber from the cache so subsequent
            # episodes don't re-try it.
            cache = getattr(self, "_transcribers_by_lang", {})
            for k, v in list(cache.items()):
                if v is chosen_transcriber:
                    cache[k] = self.transcriber
            chosen_transcriber = self.transcriber
            chosen_asr_model = chosen_transcriber._model_id  # noqa: SLF001
            result.transcription = chosen_transcriber.transcribe_file(audio_path, language=language)
        result.timings["asr"] = time.time() - t0

        if not result.transcript_text:
            logger.warning("Empty transcription for %s", audio_path)
            _progress("failed", 0, "Empty transcription")
            return result

        logger.info(
            "✓ Transcription: %d characters in %.1fs (RTF=%.2f)",
            len(result.transcript_text),
            result.timings["asr"],
            result.transcription.real_time_factor,
        )
        _progress("transcription_done", 30, "Transcription complete", output={
            "transcription": {
                "text": result.transcript_text,
                "duration": round(result.transcription.audio_duration, 1),
                "time": round(result.timings["asr"], 1),
            }
        })
        # Free ASR models (default + any language-routed cache) to save RAM
        # before loading the summarizer.
        self._release_model("_transcriber")
        tx_cache = getattr(self, "_transcribers_by_lang", None)
        if tx_cache:
            tx_cache.clear()
            import gc
            gc.collect()

        # Stage 2: Summarization (language-routed; quality-gated)
        detected_lang = (
            getattr(result.transcription, "language", None) or language or "auto"
        )
        # Strip ``[0:12] speaker_0:`` markers — the summarizer should see
        # prose, not metadata.  Hallucination cleanup already ran inside
        # the transcriber.
        clean_for_summary = self._strip_transcript_markers(result.transcript_text)
        if not self._transcript_is_summarizable(clean_for_summary):
            logger.warning(
                "Skipping summarization — transcript too short or low-information "
                "(likely silence / music / hallucination). lang=%s, chars=%d",
                detected_lang, len(clean_for_summary),
            )
            from src.summarization.summarizer import SummaryResult as _SR
            result.summary = _SR(
                summary="",
                original_length=len(clean_for_summary),
                summary_length=0,
                model_id="skipped:audio_quality_too_low",
            )
            result.timings["summarization"] = 0.0
            _progress("summarization_done", 48, "Skipped: audio quality too low", output={
                "summarization": {
                    "text": "",
                    "warning": "audio_quality_too_low",
                    "compression": 0.0,
                    "time": 0.0,
                }
            })
        else:
            chosen_summarizer = self._pick_summarizer_for_language(detected_lang)
            chosen_model_id = chosen_summarizer._model_id  # noqa: SLF001
            _progress("summarization", 35, f"Summarizing with {chosen_model_id}")
            logger.info(
                "Stage 2: Summarizing with %s (lang=%s, %d chars input)",
                chosen_model_id, detected_lang, len(clean_for_summary),
            )
            t0 = time.time()
            result.summary = chosen_summarizer.summarize(clean_for_summary)
            result.timings["summarization"] = time.time() - t0

            logger.info(
                "✓ Summary: %d characters (%.1f%% compression) in %.1fs",
                result.summary.summary_length,
                result.summary.compression_ratio * 100,
                result.timings["summarization"],
            )
            _progress("summarization_done", 48, "Summarization complete", output={
                "summarization": {
                    "text": result.summary_text,
                    "compression": round(result.summary.compression_ratio * 100, 1),
                    "time": round(result.timings["summarization"], 1),
                }
            })

        # Free summarizers (all language families) to save RAM before encoder
        self._release_model("_summarizer")
        cache = getattr(self, "_summarizers_by_family", None)
        if cache:
            cache.clear()

        # Stages 3, 4, 5 are independent given the transcript + audio
        # path produced by Stage 1.  Run them in parallel via a tiny
        # thread pool — wall-clock time is ≈ max(t3, t4, t5) instead
        # of t3 + t4 + t5 (typically a 2-3× pipeline speedup).
        # Disable with PARALLEL_PIPELINE_STAGES=0 for debugging.
        from concurrent.futures import ThreadPoolExecutor

        parallel_stages = os.getenv("PARALLEL_PIPELINE_STAGES", "1") == "1"
        _progress("keywords", 50, "Stages 3-5 running in parallel"
                                  if parallel_stages else "Spotting keywords")

        def _stage_keywords():
            t = time.time()
            res = self.keyword_spotter.spot(
                result.transcript_text, custom_keywords=custom_keywords
            )
            return res, time.time() - t

        def _stage_diarization():
            t = time.time()
            dia = self._run_diarization(
                audio_path, result.transcript_text,
                result.transcription.audio_duration,
            )
            return dia, time.time() - t

        def _stage_embedding():
            t = time.time()
            emb = self.encoder.encode_text(result.transcript_text)
            return emb, time.time() - t

        if parallel_stages:
            logger.info("Stages 3-5 (keywords / diarization / embedding) — parallel")
            with ThreadPoolExecutor(max_workers=3) as ex:
                fut_kw = ex.submit(_stage_keywords)
                fut_dia = ex.submit(_stage_diarization)
                fut_emb = ex.submit(_stage_embedding)
                result.keywords, result.timings["keyword_spotting"] = fut_kw.result()
                result.diarization, result.timings["diarization"] = fut_dia.result()
                result.embedding, result.timings["embedding"] = fut_emb.result()
        else:
            logger.info("Stage 3: Spotting keywords")
            result.keywords, result.timings["keyword_spotting"] = _stage_keywords()
            logger.info("Stage 4: Speaker Diarization")
            result.diarization, result.timings["diarization"] = _stage_diarization()
            logger.info("Stage 5: Generating embeddings with %s",
                        self._embedding_model_id)
            result.embedding, result.timings["embedding"] = _stage_embedding()

        # Per-stage logging + progress events (keep the rich UI data).
        if result.keywords.has_matches:
            logger.info(
                "✓ Keywords: %d matches in %.1fs",
                result.keywords.num_matches,
                result.timings["keyword_spotting"],
            )
            for match in result.keywords.matches[:5]:
                logger.debug("  - %s (score=%.2f)", match.keyword, match.score)
        else:
            logger.info("✓ No keywords found")
        kw_list = [
            {"keyword": m.keyword, "score": round(m.score, 2)}
            for m in (result.keywords.matches or [])[:20]
        ]
        _progress("keywords_done", 55, "Keywords complete", output={
            "keywords": {
                "matches": kw_list,
                "count": result.keywords.num_matches,
                "time": round(result.timings["keyword_spotting"], 1),
            }
        })

        logger.info(
            "✓ Diarization: %d speakers detected in %.1fs",
            result.diarization.num_speakers,
            result.timings["diarization"],
        )

        # Stage 4b: Speaker Identification (match diarized speakers to enrolled names)
        # Auto-load enrolled speakers from disk on first use so persisted
        # enrollments survive API restarts.  This must run after diarization,
        # serially, since it depends on diarization segments.
        self._ensure_enrolled_loaded()
        with self._known_speakers_lock:
            has_enrolled = bool(self._known_speakers)
        if has_enrolled and result.diarization and result.diarization.segments:
            result.speaker_names = self._identify_speakers(
                audio_path, result.diarization.segments
            )
            if result.speaker_names:
                logger.info(
                    "✓ Speaker ID: identified %d/%d speakers",
                    len(result.speaker_names),
                    result.diarization.num_speakers,
                )
        _progress("diarization_done", 70, "Diarization complete", output={
            "diarization": {
                "num_speakers": result.diarization.num_speakers if result.diarization else 0,
                "speakers": list(getattr(result, 'speaker_names', {}).values()) or [],
                "time": round(result.timings["diarization"], 1),
            }
        })

        logger.info("✓ Embeddings generated in %.1fs", result.timings["embedding"])
        _progress("embedding_done", 85, "Embeddings generated", output={
            "embedding": {
                "dimensions": len(result.embedding) if result.embedding is not None else 0,
                "time": round(result.timings["embedding"], 1),
            }
        })
        # Free encoder to save RAM before indexing
        self._release_model("_encoder")

        # Stage 6: Indexing (optional)
        if self._auto_index:
            _progress("indexing", 90, "Indexing episode")
            logger.info("Stage 6: Indexing episode for semantic search")
            t0 = time.time()
            self._index_episode(result)
            result.timings["indexing"] = time.time() - t0
            logger.info("✓ Episode indexed in %.1fs", result.timings["indexing"])

            # Persist to DB so the REST API can serve the episode detail page
            self._persist_episode_to_db(result)

        # Summary
        _progress("complete", 100, episode_id)
        logger.info("=" * 60)
        logger.info("Podcast Processing Complete")
        logger.info("  Total time: %.1fs", result.total_time)
        logger.info("  Transcript: %d chars", len(result.transcript_text))
        logger.info("  Summary: %d chars", result.summary.summary_length)
        logger.info("  Keywords: %d found", result.keywords.num_matches)
        logger.info("  Speakers: %d detected", result.diarization.num_speakers if result.diarization else 0)
        logger.info("=" * 60)

        return result

    def _persist_episode_to_db(self, result: PodcastResult) -> None:
        """Persist a processed episode and its segments to the SQLAlchemy DB."""
        try:
            from src.storage.models import Episode, Segment, get_session

            session = get_session()
            try:
                ep = session.query(Episode).filter_by(episode_id=result.episode_id).first()
                if ep is None:
                    ep = Episode(episode_id=result.episode_id)
                    session.add(ep)

                ep.title = result.podcast_title
                ep.audio_path = result.audio_path
                ep.transcript_text = result.transcript_text
                ep.summary_text = result.summary_text
                ep.duration_seconds = result.transcription.audio_duration if result.transcription else 0.0
                ep.language = "ar"
                ep.is_indexed = True
                ep.num_speakers = result.diarization.num_speakers if result.diarization else 1
                ep.keywords = ",".join(result.keyword_list) if result.keywords else ""
                ep.total_processing_time = result.total_time
                ep.timings = result.timings
                ep.submitted_by = result.submitted_by or None

                # Persist segments if available
                if result.diarization and result.diarization.segments:
                    for i, seg in enumerate(result.diarization.segments):
                        seg_id = f"{result.episode_id}::seg_{i:04d}"
                        db_seg = session.query(Segment).filter_by(segment_id=seg_id).first()
                        if db_seg is None:
                            db_seg = Segment(segment_id=seg_id)
                            session.add(db_seg)
                        db_seg.episode_id = result.episode_id
                        db_seg.speaker_id = getattr(seg, "speaker", "speaker_0")
                        db_seg.start_time = getattr(seg, "start_time", 0.0)
                        db_seg.end_time = getattr(seg, "end_time", 0.0)
                        db_seg.text = getattr(seg, "text", "")
                        db_seg.is_indexed = True

                session.commit()
                logger.info("Persisted episode %s to DB", result.episode_id)
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()
        except Exception as exc:
            logger.warning("Failed to persist episode %s to DB: %s", result.episode_id, exc)

    def _run_diarization(
        self,
        audio_path: Path,
        transcript_text: str,
        audio_duration: float,
    ) -> DiarizationResult:
        """Run diarization when enabled; otherwise return a safe one-speaker fallback."""
        if not self._enable_diarization:
            return self._build_fallback_diarization(transcript_text, audio_duration)

        try:
            # pyannote's Pipeline holds non-thread-safe internal state; the
            # podcast pipeline now runs Stages 3/4/5 in parallel, so we have
            # to serialise diarization calls on the same instance.
            with self._diarizer_lock:
                return self.speaker_diarizer.diarize(audio_path)
        except Exception as exc:
            logger.warning(
                "Diarization unavailable (%s). Falling back to single-speaker mode.",
                exc,
            )
            return self._build_fallback_diarization(transcript_text, audio_duration)

    def _build_fallback_diarization(
        self,
        transcript_text: str,
        audio_duration: float,
    ) -> DiarizationResult:
        """Fallback diarization output that keeps core pipeline functional."""
        duration = max(audio_duration, 0.0)
        return DiarizationResult(
            segments=[
                SpeakerSegment(
                    speaker_id="speaker_0",
                    start_time=0.0,
                    end_time=duration,
                    text=transcript_text,
                    confidence=1.0,
                )
            ],
            num_speakers=1,
            total_duration=duration,
            processing_time=0.0,
            speaker_stats={"speaker_0": duration},
        )

    def _identify_speakers(
        self,
        audio_path: str | Path,
        segments: List[SpeakerSegment],
    ) -> Dict[str, str]:
        """
        Match diarized speaker IDs to enrolled speaker names.

        Uses cosine similarity between segment embeddings and enrolled
        speaker embeddings.  Only assigns a name when similarity exceeds
        a threshold (0.7).
        """
        speaker_names: Dict[str, str] = {}
        # Collect unique speaker IDs from segments
        speaker_ids = sorted({seg.speaker_id for seg in segments})

        # Snapshot the enrollment dict under the lock so we can iterate it
        # without holding the lock during the (slow) embedding extraction.
        with self._known_speakers_lock:
            enrolled_snapshot = dict(self._known_speakers)

        for sid in speaker_ids:
            best_name = None
            best_score = 0.0
            try:
                seg = next(s for s in segments if s.speaker_id == sid)
                seg_embedding = self.speaker_identifier.get_embedding(audio_path).embedding
                for name, enrolled_emb in enrolled_snapshot.items():
                    score = float(np.dot(seg_embedding, enrolled_emb) / (
                        np.linalg.norm(seg_embedding) * np.linalg.norm(enrolled_emb) + 1e-8
                    ))
                    if score > best_score:
                        best_score = score
                        best_name = name
                if best_score >= 0.7 and best_name:
                    speaker_names[sid] = best_name
                    logger.debug("Speaker %s → %s (score=%.2f)", sid, best_name, best_score)
            except Exception as exc:
                logger.debug("Speaker identification failed for %s: %s", sid, exc)

        return speaker_names

    def _index_episode(self, result: PodcastResult) -> None:
        """Index a processed episode and cache metadata for search formatting."""
        search_text = f"{result.podcast_title}\n{result.summary_text}\n{result.transcript_text}".strip()
        self.retriever.index_single(
            doc_id=result.episode_id,
            text=search_text,
            source=result.audio_path,
        )
        self._indexed_episodes[result.episode_id] = {
            "episode_id": result.episode_id,
            "title": result.podcast_title,
            "audio_path": result.audio_path,
            "summary": result.summary_text,
            "transcript": result.transcript_text,
        }

        # Index diarization segments for timestamped search mode.
        segments = result.diarization.segments if result.diarization and result.diarization.segments else []
        for i, segment in enumerate(segments):
            seg_text = (segment.text or "").strip()
            if not seg_text:
                continue
            seg_doc_id = f"{result.episode_id}::seg_{i:04d}"
            seg_search_text = f"{result.podcast_title}\n{seg_text}".strip()
            self.segment_retriever.index_single(
                doc_id=seg_doc_id,
                text=seg_search_text,
                source=result.audio_path,
            )
            self._indexed_segments[seg_doc_id] = {
                "segment_id": seg_doc_id,
                "episode_id": result.episode_id,
                "title": result.podcast_title,
                "start_time": float(segment.start_time),
                "end_time": float(segment.end_time),
                "speaker_id": segment.speaker_id,
                "text": seg_text,
            }
        result.indexed = True

    @staticmethod
    def _derive_episode_counter(indexed_episodes: Dict[str, Dict]) -> int:
        """
        Derive max episode counter from IDs like ``episode_0007``.

        Falls back to 0 when IDs do not follow the expected pattern.
        """
        max_id = 0
        for episode_id in indexed_episodes.keys():
            if not episode_id.startswith("episode_"):
                continue
            try:
                max_id = max(max_id, int(episode_id.split("_", 1)[1]))
            except Exception:
                continue
        return max_id

    def save_runtime_state(self, directory: str | Path) -> Dict[str, str | int]:
        """
        Persist podcast metadata to SQLAlchemy and FAISS indexes to disk.

        Migrated from JSON state.json to the Episode/Segment ORM tables
        for concurrency safety and queryability.
        """
        base_dir = Path(directory)
        base_dir.mkdir(parents=True, exist_ok=True)

        # Persist episode + segment metadata via SQLAlchemy
        saved_episodes = 0
        saved_segments = 0
        try:
            from src.storage.models import Episode, Segment, get_session
            session = get_session()
            try:
                for eid, meta in self._indexed_episodes.items():
                    ep = session.query(Episode).filter_by(episode_id=eid).first()
                    if ep is None:
                        ep = Episode(episode_id=eid)
                        session.add(ep)
                    ep.title = meta.get("title", "")
                    ep.audio_path = meta.get("audio_path", "")
                    ep.transcript_text = meta.get("transcript", "")
                    ep.summary_text = meta.get("summary", "")
                    ep.is_indexed = True
                    saved_episodes += 1

                for seg_id, seg_meta in self._indexed_segments.items():
                    seg = session.query(Segment).filter_by(segment_id=seg_id).first()
                    if seg is None:
                        seg = Segment(segment_id=seg_id)
                        session.add(seg)
                    seg.episode_id = seg_meta.get("episode_id", "")
                    seg.speaker_id = seg_meta.get("speaker_id", "speaker_0")
                    seg.start_time = seg_meta.get("start_time", 0.0)
                    seg.end_time = seg_meta.get("end_time", 0.0)
                    seg.text = seg_meta.get("text", "")
                    seg.is_indexed = True
                    saved_segments += 1

                session.commit()
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()
        except Exception as exc:
            logger.warning("SQLAlchemy state save failed (%s); falling back to JSON", exc)
            # Fallback: write state.json for backward compatibility
            state_path = base_dir / "state.json"
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "episode_counter": self._episode_counter,
                        "indexed_episodes": self._indexed_episodes,
                        "indexed_segments": self._indexed_segments,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

        # Save FAISS indexes to disk (unchanged)
        episodes_index_dir = ""
        segments_index_dir = ""

        if self._retriever is not None and self._retriever._indexer is not None and self._retriever.indexer.size > 0:
            episodes_index_dir = str(
                self._retriever.indexer.save(
                    name="episodes_index",
                    directory=str(base_dir),
                )
            )

        if (
            self._segment_retriever is not None
            and self._segment_retriever._indexer is not None
            and self._segment_retriever.indexer.size > 0
        ):
            segments_index_dir = str(
                self._segment_retriever.indexer.save(
                    name="segments_index",
                    directory=str(base_dir),
                )
            )

        return {
            "episodes_index_dir": episodes_index_dir,
            "segments_index_dir": segments_index_dir,
            "saved_episodes": saved_episodes,
            "saved_segments": saved_segments,
        }

    def load_runtime_state(self, directory: str | Path) -> Dict[str, int | str]:
        """
        Load podcast metadata from SQLAlchemy (primary) or state.json (fallback)
        and FAISS indexes from disk.
        """
        base_dir = Path(directory)
        episodes_index_path = base_dir / "episodes_index"
        segments_index_path = base_dir / "segments_index"

        loaded_episodes = 0
        loaded_segments = 0

        # Try SQLAlchemy first
        try:
            from src.storage.models import Episode, Segment, get_session
            session = get_session()
            try:
                for ep in session.query(Episode).all():
                    self._indexed_episodes[ep.episode_id] = {
                        "episode_id": ep.episode_id,
                        "title": ep.title or "",
                        "audio_path": ep.audio_path or "",
                        "summary": ep.summary_text or "",
                        "transcript": ep.transcript_text or "",
                    }
                    loaded_episodes += 1

                for seg in session.query(Segment).all():
                    self._indexed_segments[seg.segment_id] = {
                        "segment_id": seg.segment_id,
                        "episode_id": seg.episode_id,
                        "title": "",
                        "start_time": seg.start_time,
                        "end_time": seg.end_time,
                        "speaker_id": seg.speaker_id,
                        "text": seg.text or "",
                    }
                    loaded_segments += 1

                counter_from_ids = self._derive_episode_counter(self._indexed_episodes)
                self._episode_counter = max(self._episode_counter, counter_from_ids)
            finally:
                session.close()
        except Exception as exc:
            logger.debug("SQLAlchemy load failed (%s); trying state.json", exc)

        # Fallback: load from state.json if DB was empty or unavailable
        state_path = base_dir / "state.json"
        if loaded_episodes == 0 and state_path.exists():
            with open(state_path, "r", encoding="utf-8") as f:
                payload = json.load(f)

            self._indexed_episodes = payload.get("indexed_episodes", {}) or {}
            self._indexed_segments = payload.get("indexed_segments", {}) or {}

            counter_from_state = int(payload.get("episode_counter", 0) or 0)
            counter_from_ids = self._derive_episode_counter(self._indexed_episodes)
            self._episode_counter = max(counter_from_state, counter_from_ids)

            loaded_episodes = len(self._indexed_episodes)
            loaded_segments = len(self._indexed_segments)

        # Load FAISS indexes
        if (episodes_index_path / "index.faiss").exists():
            self.retriever.load_index(episodes_index_path)

        if (segments_index_path / "index.faiss").exists():
            self.segment_retriever.load_index(segments_index_path)

        return {
            "loaded_episodes": loaded_episodes,
            "loaded_segments": loaded_segments,
            "episode_counter": self._episode_counter,
        }

    def process_podcast_from_url(
        self,
        url: str,
        podcast_title: str = "",
        episode_id: str | None = None,
        custom_keywords: List[str] | None = None,
        max_duration: int = 3600,
        submitted_by: str = "",
        job_id: str | None = None,
        language: str | None = None,
    ) -> PodcastResult:
        """
        Download audio from URL and process through the pipeline.

        Supports YouTube, Anghami, Apple Music, and any platform supported by yt-dlp.

        Parameters
        ----------
        url : str
            URL of the podcast (YouTube, Anghami, Apple Music, etc.).
        podcast_title : str
            Title of the podcast episode.
        episode_id : str, optional
            Unique identifier for the episode.
        custom_keywords : list[str], optional
            Custom keywords to spot.
        max_duration : int
            Maximum audio duration in seconds (default: 1 hour).

        Returns
        -------
        PodcastResult
            Complete result with transcript, summary, keywords, and metadata.
        """
        logger.info("=" * 60)
        logger.info("Processing Podcast from URL")
        logger.info("=" * 60)
        logger.info("URL: %s", url)
        logger.info("Platform: %s", self.audio_downloader.detect_platform(url))

        # Download audio
        try:
            logger.info("Downloading audio...")
            audio_path = self.audio_downloader.download_from_url(
                url, title=podcast_title or None, max_duration=max_duration
            )
            logger.info("✓ Downloaded to: %s", audio_path)
        except AudioDownloadError as e:
            logger.error("Download failed: %s", e)
            raise

        # Use downloaded title if not provided
        if not podcast_title:
            podcast_title = audio_path.stem

        # Process the downloaded audio
        return self.process_podcast(
            audio_path,
            podcast_title=podcast_title,
            episode_id=episode_id,
            custom_keywords=custom_keywords,
            submitted_by=submitted_by,
            job_id=job_id,
            language=language,
        )

    def process_podcast_batch(
        self,
        audio_dir: str | Path,
        custom_keywords: List[str] | None = None,
    ) -> List[PodcastResult]:
        """
        Process all audio files in a directory.

        Parameters
        ----------
        audio_dir : str | Path
            Directory containing podcast audio files.
        custom_keywords : list[str], optional
            Custom keywords to spot.

        Returns
        -------
        list[PodcastResult]
            Results for all processed episodes.
        """
        audio_dir = Path(audio_dir)
        audio_files = list(audio_dir.glob("*.wav")) + list(audio_dir.glob("*.mp3"))

        if not audio_files:
            logger.warning("No audio files found in %s", audio_dir)
            return []

        logger.info("Found %d audio files in %s", len(audio_files), audio_dir)

        results = []
        for audio_file in audio_files:
            try:
                result = self.process_podcast(
                    audio_file,
                    podcast_title=audio_file.stem,
                    custom_keywords=custom_keywords,
                )
                results.append(result)
            except Exception as e:
                logger.error("Failed to process %s: %s", audio_file, e)

        return results

    def search_podcasts(
        self,
        query: str,
        indexed_embeddings: np.ndarray | None = None,
        indexed_metadata: List[Dict] | None = None,
        top_k: int = 5,
    ) -> List[Dict]:
        """
        Search across processed podcasts by semantic similarity.

        Parameters
        ----------
        query : str
            Search query (Arabic text).
        indexed_embeddings : np.ndarray, optional
            Backward-compatible path: pre-computed embeddings for all podcasts.
            If omitted, the internal FAISS index built during processing is used.
        indexed_metadata : list[dict], optional
            Metadata matching ``indexed_embeddings`` entries.
        top_k : int
            Number of results to return.

        Returns
        -------
        list[dict]
            Ranked search results with scores and metadata.
        """
        if indexed_embeddings is None or indexed_metadata is None:
            if self.indexed_count == 0:
                return []

            search_results = self.retriever.search(query, top_k=top_k)
            formatted = []
            for hit in search_results.results:
                meta = self._indexed_episodes.get(hit.doc_id, {})
                transcript = meta.get("transcript", hit.text)
                formatted.append(
                    {
                        "rank": hit.rank,
                        "score": hit.score,
                        "episode_id": hit.doc_id,
                        "title": meta.get("title", "Untitled Episode"),
                        "snippet": transcript[:200] + ("..." if len(transcript) > 200 else ""),
                    }
                )
            return formatted

        query_embedding = self.encoder.encode_text(query)

        # Compute cosine similarity
        similarities = np.dot(indexed_embeddings, query_embedding)

        # Get top-k indices
        top_indices = np.argsort(-similarities)[:top_k]

        results = []
        for idx in top_indices:
            results.append(
                {
                    "rank": len(results) + 1,
                    "score": float(similarities[idx]),
                    "episode_id": indexed_metadata[idx]["episode_id"],
                    "title": indexed_metadata[idx]["title"],
                    "snippet": indexed_metadata[idx]["transcript"][:200] + "...",
                }
            )

        return results

    def search_podcast_segments(
        self,
        query: str,
        top_k: int = 5,
        episode_id: str | None = None,
    ) -> List[Dict]:
        """
        Search timestamped podcast segments and return start/end times.

        Parameters
        ----------
        query : str
            Search query (Arabic text).
        top_k : int
            Number of segment hits to return.
        episode_id : str, optional
            Restrict to segments from a specific episode.
        """
        if self.indexed_segment_count == 0:
            return []

        raw = self.segment_retriever.search(query, top_k=max(top_k * 3, top_k))
        hits: List[Dict] = []
        for hit in raw.results:
            meta = self._indexed_segments.get(hit.doc_id)
            if not meta:
                continue
            if episode_id and meta["episode_id"] != episode_id:
                continue
            hits.append(
                {
                    "rank": len(hits) + 1,
                    "score": hit.score,
                    "segment_id": hit.doc_id,
                    "episode_id": meta["episode_id"],
                    "title": meta["title"],
                    "start_time": meta["start_time"],
                    "end_time": meta["end_time"],
                    "speaker_id": meta["speaker_id"],
                    "text": meta["text"],
                    "snippet": meta["text"][:200] + ("..." if len(meta["text"]) > 200 else ""),
                }
            )
            if len(hits) >= top_k:
                break
        return hits


def get_podcast_keywords() -> List[str]:
    """
    Return default keywords for podcast content.

    These are common topics and terms in Arabic podcasts.
    """
    return [
        # Technology
        "تكنولوجيا",
        "ذكاء اصطناعي",
        "برمجة",
        "تطبيقات",
        # Business
        "اقتصاد",
        "استثمار",
        "ريادة أعمال",
        "شركات",
        # Education
        "تعليم",
        "جامعة",
        "طلاب",
        "بحث",
        # Health
        "صحة",
        "طب",
        "علاج",
        "أمراض",
        # Society
        "مجتمع",
        "ثقافة",
        "فن",
        "رياضة",
        # General
        "أخبار",
        "سياسة",
        "حكومة",
        "قانون",
    ]
