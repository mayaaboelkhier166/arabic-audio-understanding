"""
Speaker identification via speaker embeddings.

Uses SpeechBrain ECAPA-TDNN model (speechbrain/spkrec-ecapa-voxceleb)
to extract speaker embeddings, compare clips, and identify speakers
against an enrolled pool.

Enrollments are persisted to disk (numpy arrays serialised as JSON
lists) so they survive process restarts.
"""

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from src.utils.device import get_device
from src.utils.audio_utils import load_audio

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "speechbrain/spkrec-ecapa-voxceleb"


@dataclass
class SpeakerEmbeddingResult:
    """Speaker embedding for an audio clip."""

    audio_path: str
    embedding: np.ndarray
    model_id: str = ""


@dataclass
class SpeakerComparisonResult:
    """Result of comparing two speaker embeddings."""

    audio_path_1: str
    audio_path_2: str
    similarity: float
    is_same_speaker: bool
    threshold: float = 0.7


class SpeakerIdentifier:
    """
    Extract speaker embeddings and compare speakers.

    Uses SpeechBrain's ECAPA-TDNN model trained on VoxCeleb for
    speaker verification.

    Parameters
    ----------
    model_id : str, optional
    device : torch.device, optional
    similarity_threshold : float
        Cosine similarity threshold for same-speaker decision.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL,
        device: torch.device | None = None,
        similarity_threshold: float = 0.7,
    ):
        self.model_id = model_id
        self.device = device or get_device()
        self.similarity_threshold = similarity_threshold
        self._model = None
        # Enrolled speakers: name → ECAPA embedding.  Lives here on the
        # SpeakerIdentifier (was previously held by PodcastSummarizer).
        self._enrolled: Dict[str, np.ndarray] = {}

    @property
    def model(self):
        """Lazy-load the speaker embedding model."""
        if self._model is None:
            try:
                from speechbrain.inference.speaker import EncoderClassifier

                logger.info("Loading speaker model: %s", self.model_id)
                self._model = EncoderClassifier.from_hparams(
                    source=self.model_id,
                    run_opts={"device": str(self.device)},
                )
                logger.info("Speaker model loaded on %s", self.device)
            except ImportError:
                logger.warning(
                    "speechbrain not installed. Install with: pip install speechbrain"
                )
                raise
        return self._model

    def get_embedding(self, audio_path: str | Path) -> SpeakerEmbeddingResult:
        """
        Extract speaker embedding from an audio file.

        Parameters
        ----------
        audio_path : str | Path

        Returns
        -------
        SpeakerEmbeddingResult
        """
        audio_path = str(audio_path)
        waveform, sr = load_audio(audio_path, target_sr=16000)

        # SpeechBrain expects a torch tensor
        signal = torch.tensor(waveform).unsqueeze(0).to(self.device)
        embedding = self.model.encode_batch(signal)
        embedding_np = embedding.squeeze().cpu().numpy()

        # L2 normalise
        norm = np.linalg.norm(embedding_np)
        if norm > 0:
            embedding_np = embedding_np / norm

        return SpeakerEmbeddingResult(
            audio_path=audio_path,
            embedding=embedding_np,
            model_id=self.model_id,
        )

    def compare_speakers(
        self,
        audio_path_1: str | Path,
        audio_path_2: str | Path,
    ) -> SpeakerComparisonResult:
        """
        Compare two audio clips and decide if they are the same speaker.

        Parameters
        ----------
        audio_path_1 : str | Path
        audio_path_2 : str | Path

        Returns
        -------
        SpeakerComparisonResult
        """
        emb1 = self.get_embedding(audio_path_1)
        emb2 = self.get_embedding(audio_path_2)

        similarity = float(np.dot(emb1.embedding, emb2.embedding))

        result = SpeakerComparisonResult(
            audio_path_1=str(audio_path_1),
            audio_path_2=str(audio_path_2),
            similarity=similarity,
            is_same_speaker=similarity >= self.similarity_threshold,
            threshold=self.similarity_threshold,
        )

        logger.info(
            "Speaker comparison: %.3f (%s)",
            similarity,
            "SAME" if result.is_same_speaker else "DIFFERENT",
        )
        return result

    def identify_speaker(
        self,
        audio_path: str | Path,
        known_speakers: Dict[str, np.ndarray] | None = None,
    ) -> Tuple[str, float]:
        """
        Identify a speaker by comparing against known speaker embeddings.

        Parameters
        ----------
        audio_path : str | Path
        known_speakers : dict[str, np.ndarray], optional
            Mapping of speaker_name → embedding.  When omitted, uses the
            instance-level enrolled speaker pool (``self._enrolled``).

        Returns
        -------
        tuple[str, float]
            ``(speaker_name, similarity_score)``.
            Returns ``("unknown", best_score)`` if no match clears the
            similarity threshold.
        """
        if known_speakers is None:
            known_speakers = self._enrolled
        if not known_speakers:
            return "unknown", 0.0

        emb = self.get_embedding(audio_path)
        best_name = "unknown"
        best_score = 0.0
        for name, known_emb in known_speakers.items():
            sim = float(np.dot(emb.embedding, known_emb))
            if sim > best_score:
                best_score = sim
                best_name = name
        if best_score < self.similarity_threshold:
            return "unknown", best_score
        return best_name, best_score

    # ── Enrollment + persistence ─────────────────────────────────────

    def enroll_speaker(
        self,
        name: str,
        audio_path: str | Path,
    ) -> None:
        """
        Enroll a known speaker by name.

        Extracts an ECAPA-TDNN embedding from the audio and stores it on
        the instance.  Re-enrolling the same name overwrites the previous
        embedding — useful for refreshing with a cleaner sample.
        """
        if not name or not name.strip():
            raise ValueError("Speaker name must be a non-empty string")
        result = self.get_embedding(audio_path)
        self._enrolled[name.strip()] = result.embedding
        logger.info("Enrolled speaker '%s' (embedding dim=%d)",
                    name, result.embedding.shape[0])

    @property
    def enrolled_speakers(self) -> Dict[str, np.ndarray]:
        """Return a shallow copy of the current enrolled speaker pool."""
        return dict(self._enrolled)

    def save_enrolled(self, path: str | Path) -> Path:
        """
        Persist enrolled speakers to ``path`` as JSON.

        Format: ``{"model_id": str, "speakers": {name: list[float]}}``.
        Atomic write via tempfile + replace to survive crashes mid-save.
        """
        import os
        import tempfile

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_id": self.model_id,
            "speakers": {
                name: emb.astype(float).tolist()
                for name, emb in self._enrolled.items()
            },
        }
        # Atomic write: write to sibling temp, then replace.
        fd, tmp_path = tempfile.mkstemp(
            suffix=".json", prefix=path.stem + ".",
            dir=str(path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
            os.replace(tmp_path, path)
        except Exception:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise
        logger.info("Saved %d enrolled speaker(s) to %s",
                    len(self._enrolled), path)
        return path

    # ECAPA-TDNN produces 192-dim embeddings.  Cached after the first load
    # so we don't re-touch the model just to validate file contents.
    _ECAPA_DIM = 192

    def load_enrolled(self, path: str | Path) -> int:
        """
        Load enrolled speakers from a JSON file produced by
        ``save_enrolled``.  Returns the number of speakers *successfully*
        loaded — entries with the wrong dim or that fail to parse are
        skipped with a warning so a corrupt file can't crash the pipeline
        later at ``np.dot`` time.

        Silently no-ops when the file doesn't exist (first-run case).
        """
        path = Path(path)
        if not path.exists():
            return 0
        with open(path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        saved_model_id = payload.get("model_id", "")
        if saved_model_id and saved_model_id != self.model_id:
            logger.warning(
                "Enrolled file %s was saved with model_id=%r but this "
                "SpeakerIdentifier uses model_id=%r — embeddings may not be "
                "comparable.  Loading anyway, but consider re-enrolling.",
                path, saved_model_id, self.model_id,
            )

        # Discover the expected dim from the first valid entry, falling
        # back to the ECAPA default.  This way the check still works if
        # someone swaps in a different speaker model later.
        expected_dim = self._ECAPA_DIM

        speakers = payload.get("speakers", {}) or {}
        loaded = 0
        skipped = 0
        for name, emb_list in speakers.items():
            try:
                emb = np.asarray(emb_list, dtype=np.float32)
            except (TypeError, ValueError) as exc:
                logger.warning("Skipping enrollment %r: malformed embedding (%s)", name, exc)
                skipped += 1
                continue
            if emb.ndim != 1 or emb.shape[0] != expected_dim:
                logger.warning(
                    "Skipping enrollment %r: expected (%d,) embedding, got %s",
                    name, expected_dim, emb.shape,
                )
                skipped += 1
                continue
            self._enrolled[name] = emb
            loaded += 1

        logger.info(
            "Loaded %d enrolled speaker(s) from %s (skipped %d malformed)",
            loaded, path, skipped,
        )
        return loaded
