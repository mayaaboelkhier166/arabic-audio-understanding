"""
Speaker Diarization Module.

Supports two backends:
- **pyannote** (recommended for production): pyannote.audio 3.x neural
  diarization pipeline. Requires a HuggingFace token with pyannote/speaker-diarization-3.1 access.
- **speechbrain** (fallback): SpeechBrain ECAPA-TDNN embeddings + AHC clustering.

The pyannote backend replaces the previous text-length clustering placeholder
and provides real audio-based speaker segmentation with SOTA DER on common
benchmarks.
"""

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.asr.transcriber import Transcriber, TranscriptionResult

logger = logging.getLogger(__name__)

# ── Backend availability checks ─────────────────────────────────────────────

PYANNOTE_AVAILABLE = False
try:
    from pyannote.audio import Pipeline as PyanPipeline  # type: ignore
    PYANNOTE_AVAILABLE = True
except Exception:
    pass

SPEECHBRAIN_AVAILABLE = False
try:
    from speechbrain.inference import SpeakerRecognition  # type: ignore
    SPEECHBRAIN_AVAILABLE = True
except Exception:
    try:
        from speechbrain.pretrained import SpeakerRecognition  # type: ignore
        SPEECHBRAIN_AVAILABLE = True
    except Exception:
        pass


@dataclass
class SpeakerSegment:
    """Represents a segment of audio with speaker information."""

    speaker_id: str
    start_time: float
    end_time: float
    text: str
    confidence: float = 1.0


@dataclass
class DiarizationResult:
    """Result from speaker diarization."""

    segments: List[SpeakerSegment]
    num_speakers: int
    total_duration: float
    processing_time: float
    speaker_stats: Dict[str, float]  # speaker_id → total_duration


class SpeakerDiarizer:
    """
    Speaker diarization with pluggable backends.

    **Backends** (selected via ``backend`` parameter or env var):
    - ``pyannote`` (recommended): Uses pyannote.audio 3.x neural pipeline.
      Requires ``HF_TOKEN`` with access to ``pyannote/speaker-diarization-3.1``.
    - ``speechbrain`` (fallback): ECAPA-TDNN embeddings + AHC clustering.

    **Parameters**
    ----------
    backend : str
        ``"pyannote"`` or ``"speechbrain"``. Default auto-selects pyannote if
        available, else falls back to speechbrain.
    min_speakers : int
        Minimum number of speakers to detect.
    max_speakers : int
        Maximum number of speakers to detect.
    pyannote_model_id : str
        pyannote.audio pipeline model ID.
    speechbrain_model_id : str
        SpeechBrain speaker recognition model ID.
    window_duration : float
        (speechbrain only) Duration of each analysis window (seconds).
    window_shift : float
        (speechbrain only) Shift between windows (seconds).
    threshold : float
        (speechbrain only) Distance threshold for AHC clustering.
    """

    def __init__(
        self,
        backend: str = "auto",
        min_speakers: int = 1,
        max_speakers: int = 5,
        pyannote_model_id: str = "pyannote/speaker-diarization-3.1",
        speechbrain_model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
        window_duration: float = 1.5,
        window_shift: float = 0.75,
        threshold: float = 0.8,
    ):
        self.min_speakers = min_speakers
        self.max_speakers = max_speakers
        self.pyannote_model_id = pyannote_model_id
        self.speechbrain_model_id = speechbrain_model_id
        self.window_duration = window_duration
        self.window_shift = window_shift
        self.threshold = threshold
        self._transcriber: Optional[Transcriber] = None
        self._pyannote_pipeline = None
        self._speaker_model = None

        # Resolve backend
        if backend == "auto":
            self.backend = "pyannote" if PYANNOTE_AVAILABLE else "speechbrain"
        else:
            self.backend = backend

        if self.backend == "pyannote" and not PYANNOTE_AVAILABLE:
            logger.warning("pyannote.audio not available; falling back to speechbrain")
            self.backend = "speechbrain"

    @property
    def transcriber(self) -> Transcriber:
        """Lazily load transcriber."""
        if self._transcriber is None:
            self._transcriber = Transcriber()
        return self._transcriber

    @property
    def pyannote_pipeline(self):
        """Lazily load pyannote.audio diarization pipeline."""
        if self._pyannote_pipeline is None and PYANNOTE_AVAILABLE:
            hf_token = os.getenv("HF_TOKEN")
            if not hf_token:
                raise RuntimeError(
                    "pyannote.audio requires HF_TOKEN env var. "
                    "Get one at https://huggingface.co/settings/tokens and "
                    "accept the user agreement for pyannote/speaker-diarization-3.1."
                )
            try:
                logger.info("Loading pyannote pipeline: %s", self.pyannote_model_id)
                self._pyannote_pipeline = PyanPipeline.from_pretrained(
                    self.pyannote_model_id,
                    use_auth_token=hf_token,
                )
                logger.info("pyannote pipeline loaded")
            except Exception as e:
                logger.error("Failed to load pyannote pipeline: %s", e)
                raise RuntimeError(
                    f"Could not load pyannote pipeline '{self.pyannote_model_id}'. "
                    f"Ensure HF_TOKEN is set and you accepted the model agreement. "
                    f"Error: {e}"
                ) from e
        return self._pyannote_pipeline

    @property
    def speaker_model(self):
        """Lazily load SpeechBrain speaker recognition model (fallback backend)."""
        if self._speaker_model is None and SPEECHBRAIN_AVAILABLE:
            try:
                from speechbrain.inference import SpeakerRecognition  # type: ignore
            except ImportError:
                from speechbrain.pretrained import SpeakerRecognition  # type: ignore

            try:
                logger.info("Loading SpeechBrain model: %s", self.speechbrain_model_id)
                self._speaker_model = SpeakerRecognition.from_hparams(
                    source=self.speechbrain_model_id,
                    savedir="outputs/models/speechbrain",
                    run_opts={"device": "cuda:0" if self._try_cuda() else "cpu"},
                )
                logger.info("SpeechBrain model loaded")
            except Exception as e:
                logger.error("Failed to load SpeechBrain model: %s", e)
                raise RuntimeError(
                    f"Could not load SpeechBrain model. "
                    f"Install with: pip install speechbrain. Error: {e}"
                ) from e
        return self._speaker_model

    @staticmethod
    def _try_cuda() -> bool:
        """Check if CUDA is available."""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    # ── Public API ────────────────────────────────────────────────────────────

    def diarize(
        self,
        audio_path: str | Path,
        num_speakers: Optional[int] = None,
    ) -> DiarizationResult:
        """
        Perform speaker diarization on audio.

        Dispatches to the configured backend (pyannote or speechbrain).

        Parameters
        ----------
        audio_path : str | Path
            Path to audio file.
        num_speakers : int, optional
            If specified, force this number of speakers. Otherwise, auto-detect.

        Returns
        -------
        DiarizationResult
            Segments with speaker labels, timings, and statistics.
        """
        if self.backend == "pyannote":
            return self._diarize_pyannote(audio_path, num_speakers)
        return self._diarize_speechbrain(audio_path, num_speakers)

    # ── pyannote backend ─────────────────────────────────────────────────────

    def _diarize_pyannote(
        self,
        audio_path: str | Path,
        num_speakers: Optional[int] = None,
    ) -> DiarizationResult:
        """Diarize using pyannote.audio 3.x neural pipeline."""
        import time

        t0 = time.time()
        audio_path = Path(audio_path)

        pipeline = self.pyannote_pipeline
        if pipeline is None:
            raise RuntimeError("pyannote pipeline could not be loaded")

        # Run diarization
        diarization_kwargs = {}
        if num_speakers is not None:
            diarization_kwargs["num_speakers"] = num_speakers

        logger.info("Running pyannote diarization on: %s", audio_path)
        diarization = pipeline(str(audio_path), **diarization_kwargs)

        # Convert pyannote Annotation to our SpeakerSegment list
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append(
                SpeakerSegment(
                    speaker_id=str(speaker),
                    start_time=turn.start,
                    end_time=turn.end,
                    text="",
                    confidence=1.0,
                )
            )

        # Sort by start time
        speaker_segments.sort(key=lambda s: s.start_time)

        # Align transcript text into segments
        total_duration = speaker_segments[-1].end_time if speaker_segments else 0.0
        try:
            transcription = self.transcriber.transcribe_file(audio_path)
            speaker_segments = self._align_transcript_to_diarization(
                speaker_segments, transcription
            )
        except Exception as exc:
            logger.warning("Transcript alignment failed: %s", exc)

        n_speakers = len({s.speaker_id for s in speaker_segments}) if speaker_segments else 1
        speaker_stats = self._compute_speaker_stats(speaker_segments)
        processing_time = time.time() - t0

        logger.info(
            "pyannote diarization complete: %d speakers, %.1fs audio, %.1fs processing",
            n_speakers, total_duration, processing_time,
        )

        return DiarizationResult(
            segments=speaker_segments,
            num_speakers=n_speakers,
            total_duration=total_duration,
            processing_time=processing_time,
            speaker_stats=speaker_stats,
        )

    def _align_transcript_to_diarization(
        self,
        speaker_segments: List[SpeakerSegment],
        transcription: TranscriptionResult,
    ) -> List[SpeakerSegment]:
        """Fill .text on diarization segments from transcription segments."""
        if not transcription.segments:
            full_text = transcription.text
            # Distribute text proportionally
            total_dur = sum(s.end_time - s.start_time for s in speaker_segments) or 1.0
            remaining = full_text
            for seg in speaker_segments:
                frac = (seg.end_time - seg.start_time) / total_dur
                chars = max(1, int(len(full_text) * frac))
                seg.text = remaining[:chars].strip()
                remaining = remaining[chars:]
            return speaker_segments

        # Match transcription segments to speaker segments by time overlap
        for sp_seg in speaker_segments:
            overlapping_texts = []
            for tr_seg in transcription.segments:
                tr_start = getattr(tr_seg, "start", 0.0)
                tr_end = getattr(tr_seg, "end", 0.0)
                if tr_start < sp_seg.end_time and tr_end > sp_seg.start_time:
                    overlapping_texts.append(getattr(tr_seg, "text", ""))
            sp_seg.text = " ".join(overlapping_texts).strip()

        return speaker_segments

    # ── SpeechBrain fallback backend ─────────────────────────────────────────

    def _diarize_speechbrain(
        self,
        audio_path: str | Path,
        num_speakers: Optional[int] = None,
    ) -> DiarizationResult:
        """Diarize using SpeechBrain ECAPA-TDNN + AHC clustering."""
        import time

        if not SPEECHBRAIN_AVAILABLE:
            raise RuntimeError(
                "SpeechBrain is required for speaker diarization. "
                "Install with: pip install speechbrain"
            )

        t0 = time.time()
        import librosa

        audio_path = Path(audio_path)
        waveform, sample_rate = librosa.load(str(audio_path), sr=None)
        total_duration = len(waveform) / sample_rate

        transcription_result = self.transcriber.transcribe_file(audio_path)

        logger.info("Extracting speaker embeddings from: %s", audio_path)
        embeddings, window_times = self._extract_speaker_embeddings(waveform, sample_rate)

        if len(embeddings) == 0:
            logger.warning("No embeddings extracted. Returning single speaker.")
            return DiarizationResult(
                segments=[
                    SpeakerSegment(
                        speaker_id="speaker_0",
                        start_time=0.0,
                        end_time=total_duration,
                        text=transcription_result.text,
                    )
                ],
                num_speakers=1,
                total_duration=total_duration,
                processing_time=time.time() - t0,
                speaker_stats={"speaker_0": total_duration},
            )

        logger.info("Clustering embeddings (%d windows)", len(embeddings))
        cluster_labels = self._cluster_embeddings(embeddings, num_speakers=num_speakers)
        n_speakers = len(set(cluster_labels))

        logger.info("Aligning %d speakers to %d transcription segments",
                    n_speakers, len(transcription_result.segments))
        speaker_segments = self._align_labels_to_segments(
            transcription_result.segments, cluster_labels, window_times,
        )

        speaker_stats = self._compute_speaker_stats(speaker_segments)
        processing_time = time.time() - t0

        logger.info(
            "SpeechBrain diarization complete: %d speakers, %.1fs, %.1fs processing",
            n_speakers, total_duration, processing_time,
        )

        return DiarizationResult(
            segments=speaker_segments,
            num_speakers=n_speakers,
            total_duration=total_duration,
            processing_time=processing_time,
            speaker_stats=speaker_stats,
        )

    # ── SpeechBrain helpers ──────────────────────────────────────────────────

    def _extract_speaker_embeddings(
        self, waveform: np.ndarray, sample_rate: int
    ) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
        """Extract speaker embeddings for each window (SpeechBrain backend)."""
        if self.speaker_model is None:
            raise RuntimeError("Speaker model not available")

        embeddings = []
        window_times = []

        window_samples = int(self.window_duration * sample_rate)
        shift_samples = int(self.window_shift * sample_rate)

        for start_sample in range(0, len(waveform) - window_samples + 1, shift_samples):
            end_sample = start_sample + window_samples
            window = waveform[start_sample:end_sample]

            try:
                window_tensor = window.reshape(1, -1)
                embedding = self.speaker_model.encode_batch(window_tensor)
                embeddings.append(embedding[0].detach().cpu().numpy())
                start_time = start_sample / sample_rate
                end_time = end_sample / sample_rate
                window_times.append((start_time, end_time))
            except Exception as e:
                logger.warning("Embedding extraction failed at %.1f s: %s",
                             start_sample / sample_rate, e)
                continue

        return embeddings, window_times

    def _cluster_embeddings(
        self, embeddings: List[np.ndarray], num_speakers: Optional[int] = None
    ) -> List[int]:
        """Cluster speaker embeddings using AHC (SpeechBrain backend)."""
        from sklearn.cluster import AgglomerativeClustering

        if len(embeddings) == 0:
            return []
        if len(embeddings) == 1:
            return [0]

        X = np.vstack(embeddings)

        if num_speakers is not None:
            n_clusters = max(self.min_speakers, min(num_speakers, self.max_speakers))
        else:
            n_clusters = max(
                self.min_speakers,
                min(int(len(embeddings) / 3), self.max_speakers),
            )

        # Speaker embeddings live on a hypersphere — cosine distance is the
        # natural metric. ``ward`` requires euclidean and was an awkward
        # workaround for that constraint; ``average`` linkage is the
        # standard pairing with cosine for speaker AHC.
        clustering = AgglomerativeClustering(
            n_clusters=n_clusters, linkage="average", metric="cosine",
        )
        labels = clustering.fit_predict(X)

        logger.info("Clustered %d embeddings into %d speaker clusters", len(embeddings), n_clusters)
        return labels.tolist()

    def _align_labels_to_segments(
        self,
        segments: List,
        cluster_labels: List[int],
        window_times: List[Tuple[float, float]],
    ) -> List[SpeakerSegment]:
        """Align cluster labels to transcription segments via majority voting."""
        from collections import Counter

        speaker_segments = []
        for segment in segments:
            seg_start = getattr(segment, "start", 0.0)
            seg_end = getattr(segment, "end", 0.0)

            overlapping_labels = [
                label for label, (ws, we) in zip(cluster_labels, window_times)
                if ws < seg_end and we > seg_start
            ]

            if overlapping_labels:
                speaker_id = Counter(overlapping_labels).most_common(1)[0][0]
                confidence = min(1.0, len(overlapping_labels) / max(len(cluster_labels), 1))
            else:
                speaker_id = cluster_labels[0] if cluster_labels else 0
                confidence = 0.5

            speaker_segments.append(
                SpeakerSegment(
                    speaker_id=f"speaker_{speaker_id}",
                    start_time=seg_start,
                    end_time=seg_end,
                    text=getattr(segment, "text", ""),
                    confidence=confidence,
                )
            )
        return speaker_segments

    # ── Shared helpers ────────────────────────────────────────────────────────

    def _compute_speaker_stats(self, segments: List[SpeakerSegment]) -> Dict[str, float]:
        """Compute speaker_id → total_duration mapping."""
        speaker_durations: Dict[str, float] = {}
        for segment in segments:
            duration = segment.end_time - segment.start_time
            speaker_durations[segment.speaker_id] = speaker_durations.get(segment.speaker_id, 0.0) + duration
        return speaker_durations

    def get_speaker_statistics(self, result: DiarizationResult) -> Dict[str, float]:
        """Get statistics about speaker distribution."""
        return result.speaker_stats
