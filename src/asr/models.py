"""
ASR model wrappers with a factory pattern.

Provides a unified interface for Whisper, Wav2Vec2, and OmniASR models.
Each wrapper handles its own processor / tokenizer and decoding logic.
"""

import logging
import os
import re
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.utils.device import get_device
from src.utils.audio_utils import to_mono_1d

# Whisper emits a language token like ``<|ar|>`` / ``<|en|>`` as the second
# generated token (after BOS).  Used to recover the auto-detected language.
_LANG_TOKEN_RE = re.compile(r"<\|([a-z]{2,3})\|>")

logger = logging.getLogger(__name__)

# Backwards-compatible alias for any code that still imports the underscored name
_to_mono_1d = to_mono_1d


def _to_device_tensor(value, device: torch.device) -> torch.Tensor:
    """Coerce processor outputs to a torch tensor on the target device."""
    if isinstance(value, torch.Tensor):
        return value.to(device)
    return torch.as_tensor(value).to(device)


class BaseASRModel(ABC):
    """Base class for ASR model wrappers."""

    def __init__(self, model_id: str, device: torch.device | None = None):
        self.model_id = model_id
        self.device = device or get_device()
        self.model = None
        self.processor = None

    @abstractmethod
    def load(self) -> "BaseASRModel":
        """Load model and processor from HuggingFace."""
        ...

    @abstractmethod
    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str | None = None,
        initial_prompt: str | None = None,
        hotwords: list[str] | None = None,
    ) -> str:
        """
        Transcribe a single waveform chunk → text.

        ``initial_prompt`` and ``hotwords`` are honoured by Whisper-family
        backends (``WhisperASR``, ``FasterWhisperASR``, Granite Speech) and
        ignored by backends that don't expose a vocabulary-bias hook
        (``OmniASRModel``, ``Wav2Vec2ASR``).  Always-passing them keeps the
        transcriber loop in ``src/asr/transcriber.py`` backend-agnostic.
        """
        ...

    def is_loaded(self) -> bool:
        return self.model is not None and self.processor is not None


class WhisperASR(BaseASRModel):
    """
    Whisper-based ASR model.

    Uses ``WhisperForConditionalGeneration``.  When ``language`` is ``None``
    (or ``"auto"``) the model auto-detects the spoken language; the detected
    ISO code is exposed afterwards via ``self._last_detected_language``.

    The transcribe call applies the Whisper paper's inference recipe to
    suppress degenerate decoder loops (``"هُهُهُهُ..."`` style hallucinations).
    """

    def __init__(self, model_id: str, device: torch.device | None = None):
        super().__init__(model_id=model_id, device=device)
        # Side-channel: caller can read this after each transcribe() call to
        # learn what language Whisper actually detected (e.g. "ar", "en").
        self._last_detected_language: str | None = None

    def load(self) -> "WhisperASR":
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        logger.info("Loading Whisper model: %s", self.model_id)
        self.processor = WhisperProcessor.from_pretrained(self.model_id)
        self.model = WhisperForConditionalGeneration.from_pretrained(self.model_id)
        # Use language/task flags at generation time instead of legacy forced decoder IDs.
        if hasattr(self.model, "generation_config"):
            self.model.generation_config.forced_decoder_ids = None
        self.model.to(self.device)
        self.model.eval()
        logger.info("Whisper model loaded on %s", self.device)
        return self

    @torch.no_grad()
    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str | None = None,
        initial_prompt: str | None = None,
        hotwords: list[str] | None = None,
    ) -> str:
        if not self.is_loaded():
            self.load()

        # Bulletproof mono coercion — Whisper's feature extractor rejects
        # arrays with >5 channels (and we've seen 6-channel surround M4As
        # arrive here despite upstream pre-conversion).
        waveform = _to_mono_1d(waveform)
        if waveform.size == 0:
            self._last_detected_language = None
            return ""

        model_inputs = self.processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
            return_attention_mask=True,
        )
        input_features = _to_device_tensor(model_inputs.input_features, self.device)
        attention_mask = None
        if hasattr(model_inputs, "attention_mask") and model_inputs.attention_mask is not None:
            attention_mask = _to_device_tensor(model_inputs.attention_mask, self.device)

        # Whisper paper inference recipe — suppresses degenerate decoder loops
        # (the source of "هُهُهُهُ..." / "تناتناتنا..." hallucinations on
        # silence / music / low-confidence audio).
        generate_kwargs = {
            "task": "transcribe",
            "max_length": 448,
            "do_sample": False,            # greedy — deterministic
            "temperature": 0.0,
            "repetition_penalty": 1.2,     # discourage re-emitting the same token
            "no_repeat_ngram_size": 3,     # forbid trigram loops
            "return_dict_in_generate": True,  # expose .sequences for lang-token decoding
        }
        # Empty / "auto" / None → omit kwarg → Whisper auto-detects language.
        if language and str(language).strip().lower() not in {"auto", "detect", "none", ""}:
            generate_kwargs["language"] = language
        # B2: Pass initial_prompt as forced decoder IDs if provided
        if initial_prompt:
            prompt_ids = self.processor.get_prompt_ids(initial_prompt)
            generate_kwargs["prompt_ids"] = _to_device_tensor(prompt_ids, self.device)
        if attention_mask is not None:
            generate_kwargs["attention_mask"] = attention_mask

        output = self.model.generate(input_features, **generate_kwargs)
        # ``return_dict_in_generate=True`` wraps the ids in .sequences;
        # older versions / fallbacks may still hand back the raw tensor.
        predicted_ids = output.sequences if hasattr(output, "sequences") else output

        # Recover Whisper's detected language from the generated token stream.
        # Layout: <|startoftranscript|> <|lang|> <|task|> ... — the language
        # token is the first ``<|xx|>`` after BOS (within the first few tokens).
        self._last_detected_language = None
        try:
            tokens = predicted_ids[0].tolist()
            for tok_id in tokens[: min(5, len(tokens))]:
                decoded = self.processor.tokenizer.decode([int(tok_id)])
                m = _LANG_TOKEN_RE.match(decoded)
                if m:
                    self._last_detected_language = m.group(1)
                    break
        except Exception:  # noqa: BLE001
            pass

        text = self.processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]
        return text.strip()


class Wav2Vec2ASR(BaseASRModel):
    """
    Wav2Vec2-based ASR model with CTC decoding.

    Uses ``Wav2Vec2ForCTC`` with greedy argmax decoding.
    """

    def load(self) -> "Wav2Vec2ASR":
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        logger.info("Loading Wav2Vec2 model: %s", self.model_id)
        self.processor = Wav2Vec2Processor.from_pretrained(self.model_id)
        self.model = Wav2Vec2ForCTC.from_pretrained(self.model_id)
        self.model.to(self.device)
        self.model.eval()
        logger.info("Wav2Vec2 model loaded on %s", self.device)
        return self

    @torch.no_grad()
    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str | None = None,
        initial_prompt: str | None = None,  # accepted for API parity; Wav2Vec2 ignores
        hotwords: list[str] | None = None,  # accepted for API parity; Wav2Vec2 ignores
    ) -> str:
        if not self.is_loaded():
            self.load()

        waveform = _to_mono_1d(waveform)
        if waveform.size == 0:
            return ""

        inputs = self.processor(
            waveform,
            sampling_rate=sample_rate,
            return_tensors="pt",
            padding=True,
        ).input_values
        inputs = _to_device_tensor(inputs, self.device)

        logits = self.model(inputs).logits
        predicted_ids = torch.argmax(logits, dim=-1)
        text = self.processor.batch_decode(predicted_ids)[0]
        return text.strip()


class OmniASRModel(BaseASRModel):
    """
    Meta AI Omnilingual ASR model (LLM-based decoder).

    Uses ``omnilingual_asr.models.inference.pipeline.ASRInferencePipeline``
    from the ``omnilingual-asr`` package.  Supports unlimited audio length
    and 1 600+ languages including Arabic (``arb_Arab``).

    On Windows, delegates inference to WSL via a subprocess call.

    Note
    ----
    - **Platform support**: Native on Linux/macOS. On Windows, requires WSL
      with ``omnilingual-asr`` installed (run ``scripts/setup_omniasr_wsl.ps1``).
    - The model is **inference-only** (LoRA fine-tuning not supported for
      the Unlimited variant).
    - Output is in spoken form without punctuation.
    - The pipeline handles resampling internally (to 16 kHz mono).
    """

    # OmniASR language codes differ from ISO — Arabic is "arb_Arab"
    _LANG_MAP = {"ar": "arb_Arab", "arb_Arab": "arb_Arab"}

    # WSL distro name (configurable via OMNIASR_WSL_DISTRO env var)
    _WSL_DISTRO = os.getenv("OMNIASR_WSL_DISTRO", "Ubuntu-24.04")

    def load(self) -> "OmniASRModel":
        if sys.platform == "win32":
            # On Windows, use WSL subprocess — no native fairseq2 needed
            self._use_wsl = True
            self.model = True  # sentinel
            self.processor = True  # sentinel
            logger.info("OmniASR: using WSL subprocess (distro=%s)", self._WSL_DISTRO)
            return self

        if sys.platform not in ("linux", "darwin"):
            logger.warning(
                "OmniASR on platform '%s' is untested. "
                "Officially supported on Linux (linux) and macOS (darwin).",
                sys.platform,
            )

        try:
            from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

            logger.info("Loading OmniASR model: %s", self.model_id)
            self.model = ASRInferencePipeline(model_card=self.model_id)
            # OmniASR does not use a separate processor object
            self.processor = True  # sentinel so is_loaded() returns True
            self._use_wsl = False
            logger.info("OmniASR model loaded")
            return self
        except ImportError as e:
            raise ImportError(
                f"Could not import omnilingual_asr package: {e}. "
                "Install with: pip install omnilingual-asr. "
                "Note: only works on Linux and macOS."
            ) from e

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str | None = None,
        initial_prompt: str | None = None,  # accepted for API parity; OmniASR ignores
        hotwords: list[str] | None = None,  # accepted for API parity; OmniASR ignores
    ) -> str:
        if not self.is_loaded():
            self.load()

        waveform = to_mono_1d(waveform)
        if waveform.size == 0:
            return ""

        lang_code = self._LANG_MAP.get(language or "ar", language or "arb_Arab")

        if getattr(self, "_use_wsl", False):
            return self._transcribe_via_wsl(waveform, sample_rate, lang_code)

        # Native path (Linux/macOS)
        audio_input = [{"waveform": waveform, "sample_rate": sample_rate}]
        transcriptions = self.model.transcribe(
            audio_input, lang=[lang_code], batch_size=1
        )

        text = transcriptions[0] if transcriptions else ""
        return text.strip()

    def _transcribe_via_wsl(
        self, waveform: np.ndarray, sample_rate: int, lang_code: str
    ) -> str:
        """Delegate OmniASR inference to WSL via subprocess."""
        import subprocess
        import tempfile
        import json

        # Write waveform as WAV to a temp file that WSL can access
        tmp_wav = Path(tempfile.mktemp(suffix="_omniasr.wav"))
        try:
            import soundfile as sf
            sf.write(str(tmp_wav), waveform, sample_rate)

            # Convert Windows path to WSL path
            win_path = str(tmp_wav).replace("\\", "/")
            if len(win_path) >= 2 and win_path[1] == ":":
                wsl_path = f"/mnt/{win_path[0].lower()}/{win_path[3:]}"
            else:
                wsl_path = win_path

            # Find the project root (where scripts/ lives)
            project_root = Path(__file__).resolve().parent.parent.parent
            wsl_project = str(project_root).replace("\\", "/")
            if len(wsl_project) >= 2 and wsl_project[1] == ":":
                wsl_project = f"/mnt/{wsl_project[0].lower()}/{wsl_project[3:]}"

            wsl_script = f"{wsl_project}/scripts/omniasr_infer_wsl.sh"

            cmd = [
                "wsl", "-d", self._WSL_DISTRO, "--",
                "bash", wsl_script,
                wsl_path, lang_code, self.model_id,
            ]

            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=300,
            )
            if result.returncode != 0:
                logger.error("OmniASR WSL failed: %s", result.stderr.strip())
                raise RuntimeError(
                    f"OmniASR WSL inference failed: {result.stderr.strip()}"
                )

            text = result.stdout.strip()
            return text

        except ImportError:
            raise RuntimeError("soundfile required for OmniASR WSL bridge")
        finally:
            try:
                tmp_wav.unlink(missing_ok=True)
            except Exception:
                pass


class FasterWhisperASR(BaseASRModel):
    """
    faster-whisper (CTranslate2) backend for Whisper models.

    Same WER as HuggingFace Whisper but 2-4x faster on CPU/CUDA.
    Uses int8 quantization by default for large models.
    """

    def __init__(self, model_id: str, device: torch.device | None = None,
                 compute_type: str = "int8"):
        super().__init__(model_id=model_id, device=device)
        self.compute_type = compute_type
        self._ct_model = None

    def load(self) -> "FasterWhisperASR":
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise ImportError(
                "faster-whisper not installed. "
                "Install with: pip install faster-whisper"
            )

        logger.info("Loading faster-whisper model: %s (compute_type=%s)", self.model_id, self.compute_type)
        device_str = "cuda" if str(self.device) == "cuda" else "cpu"
        self._ct_model = WhisperModel(
            self.model_id,
            device=device_str,
            compute_type=self.compute_type,
        )
        # Sentinel so is_loaded() returns True
        self.model = self._ct_model
        self.processor = True
        logger.info("faster-whisper model loaded on %s", device_str)
        return self

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str | None = None,
        initial_prompt: str | None = None,
        hotwords: list[str] | None = None,
    ) -> str:
        if not self.is_loaded():
            self.load()

        waveform = to_mono_1d(waveform)
        if waveform.size == 0:
            return ""

        # B2: Temperature fallback ladder (Whisper reference recipe)
        # Try temp=0 first; retry at higher temps if segment fails
        # logprob/compression-ratio gates.
        hotwords_str = ", ".join(hotwords) if hotwords else None

        # Greedy decoding by default (beam_size=1) — 3-5× faster than the
        # original beam_size=5 with effectively the same WER on Whisper.
        # Override via ``ASR_BEAM_SIZE`` env var when quality > latency.
        beam_size = int(os.getenv("ASR_BEAM_SIZE", "1"))

        transcribe_kwargs = {
            "task": "transcribe",
            "beam_size": beam_size,
            "initial_prompt": initial_prompt or "",
            "hotwords": hotwords_str,
            "vad_filter": True,
            "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "compression_ratio_threshold": 2.4,
            "no_speech_threshold": 0.6,
            "log_prob_threshold": -1.0,
        }
        if language:
            transcribe_kwargs["language"] = language

        segments, info = self._ct_model.transcribe(
            waveform,
            **transcribe_kwargs,
        )
        text = " ".join(seg.text for seg in segments).strip()
        return text


class GraniteSpeechASR(BaseASRModel):
    """
    IBM Granite Speech 4.1 2B ASR model.

    Supports: English, French, German, Spanish, Portuguese, Japanese.
    Does NOT support Arabic — use Whisper/OmniASR for Arabic.

    Architecture: Conformer CTC encoder + Q-Former projector + Granite LLM decoder.
    Mean WER: 5.33 on Open ASR Leaderboard (English benchmarks).

    Requires: ``transformers>=4.52.1``, ``torchaudio``, ``soundfile``
    """

    SUPPORTED_LANGUAGES = {"en", "fr", "de", "es", "pt", "ja"}

    # Language-specific prompts (from model card)
    LANGUAGE_PROMPTS = {
        "en": "transcribe the speech with proper punctuation and capitalization.",
        "fr": "Pouvez‑vous reconnaître le contenu de la parole ?",
        "de": "transcribe the speech with proper punctuation and capitalization.",
        "es": "transcribe the speech with proper punctuation and capitalization.",
        "pt": "transcribe the speech with proper punctuation and capitalization.",
        "ja": "transcribe the speech with proper punctuation and capitalization.",
    }

    def __init__(self, model_id: str = "ibm-granite/granite-speech-4.1-2b",
                 device: torch.device | None = None):
        super().__init__(model_id=model_id, device=device)
        self._tokenizer = None

    def load(self) -> "GraniteSpeechASR":
        from transformers import AutoProcessor, AutoModelForSpeechSeq2Seq

        logger.info("Loading Granite Speech model: %s", self.model_id)
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self._tokenizer = self.processor.tokenizer
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_id,
            device_map=str(self.device),
            torch_dtype=torch.bfloat16,
        )
        logger.info("Granite Speech model loaded on %s", self.device)
        return self

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int = 16_000,
        language: str | None = None,
        initial_prompt: str | None = None,
        hotwords: list[str] | None = None,
    ) -> str:
        if not self.is_loaded():
            self.load()

        waveform = to_mono_1d(waveform)
        if waveform.size == 0:
            return ""

        # Validate language
        lang = (language or "en").lower()[:2]
        if lang not in self.SUPPORTED_LANGUAGES:
            logger.warning(
                "Granite Speech does not support '%s'. Supported: %s. Defaulting to 'en'.",
                lang, self.SUPPORTED_LANGUAGES,
            )
            lang = "en"

        # Build prompt
        prompt_text = self.LANGUAGE_PROMPTS.get(lang, self.LANGUAGE_PROMPTS["en"])
        if hotwords:
            kw_str = ", ".join(hotwords)
            prompt_text = f"transcribe the speech to text. Keywords: {kw_str}"

        user_prompt = f"<|audio|>{prompt_text}"
        chat = [{"role": "user", "content": user_prompt}]
        prompt = self._tokenizer.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True,
        )

        # Ensure waveform is the right shape: (1, N)
        if waveform.ndim == 1:
            waveform_tensor = torch.from_numpy(waveform).unsqueeze(0)
        else:
            waveform_tensor = torch.from_numpy(waveform)

        model_inputs = self.processor(
            prompt, waveform_tensor,
            device=str(self.device),
            return_tensors="pt",
        ).to(self.device)

        model_outputs = self.model.generate(
            **model_inputs,
            max_new_tokens=500,
            do_sample=False,
            num_beams=1,
        )

        num_input_tokens = model_inputs["input_ids"].shape[-1]
        new_tokens = model_outputs[0, num_input_tokens:].unsqueeze(0)
        output_text = self._tokenizer.batch_decode(
            new_tokens, add_special_tokens=False, skip_special_tokens=True,
        )
        return output_text[0].strip() if output_text else ""


# ── Factory ──────────────────────────────────────────────────────────────────

_MODEL_REGISTRY = {
    "openai/whisper-large-v3": WhisperASR,
    "ayoubkirouane/whisper-small-ar": WhisperASR,
    "jonatasgrosman/wav2vec2-large-xlsr-53-arabic": Wav2Vec2ASR,
    "omniASR_LLM_Unlimited_1B_v2": OmniASRModel,
    "ibm-granite/granite-speech-4.1-2b": GraniteSpeechASR,
}

# Backend selection: ``faster-whisper`` (CTranslate2) is 2-4× faster
# than the HuggingFace transformers backend at the same WER.  We pick
# faster-whisper by default whenever it can be imported, falling back
# to the transformers backend otherwise.  Override explicitly via
# ``ASR_BACKEND=transformers`` if you need the HF path.
import os as _os


def _detect_default_asr_backend() -> str:
    explicit = _os.getenv("ASR_BACKEND")
    if explicit:
        return explicit
    try:
        import faster_whisper  # noqa: F401  — import-only probe
        return "faster-whisper"
    except Exception:  # noqa: BLE001
        return "transformers"


_ASR_BACKEND = _detect_default_asr_backend()

# Language-based model routing defaults
LANGUAGE_MODEL_MAP = {
    "ar": "openai/whisper-medium",  # Whisper Medium — good Arabic incl. dialect at ~750 MB via Systran CT2 mirror (factory auto-rewrites)
    "en": "ibm-granite/granite-speech-4.1-2b", # English → Granite Speech (WER 5.33)
    "fr": "ibm-granite/granite-speech-4.1-2b",
    "de": "ibm-granite/granite-speech-4.1-2b",
    "es": "ibm-granite/granite-speech-4.1-2b",
    "pt": "ibm-granite/granite-speech-4.1-2b",
    "ja": "ibm-granite/granite-speech-4.1-2b",
}


def get_model_for_language(language: str) -> str:
    """Return the recommended ASR model ID for a given language code.

    Honours per-language env-var overrides so a broken backend (e.g. an
    OmniASR WSL install with a stale model card) can be swapped without
    a code change.  Set ``ASR_MODEL_AR`` / ``ASR_MODEL_EN`` / ... to a
    HuggingFace model id to override.

    Parameters
    ----------
    language : str
        ISO 639-1 language code (e.g. ``"ar"``, ``"en"``).

    Returns
    -------
    str
        Model ID suitable for :func:`create_asr_model`.
    """
    lang = (language or "").lower().strip()[:2]

    override = os.getenv(f"ASR_MODEL_{lang.upper()}")
    if override:
        return override

    if lang in LANGUAGE_MODEL_MAP:
        return LANGUAGE_MODEL_MAP[lang]
    # Default: Whisper Large V3 handles 90+ languages
    return "openai/whisper-large-v3"


def create_asr_model(
    model_id: str,
    device: torch.device | None = None,
) -> BaseASRModel:
    """
    Factory function: create an ASR model wrapper by model ID.

    Parameters
    ----------
    model_id : str
        HuggingFace model identifier or OmniASR model card name.
    device : torch.device, optional
        Target device.

    Returns
    -------
    BaseASRModel
        Configured (but not yet loaded) model wrapper.
    """
    # Auto-detect model type from ID
    model_id_lower = model_id.lower()
    if "granite-speech" in model_id_lower or "granite_speech" in model_id_lower:
        cls = GraniteSpeechASR
    elif "whisper" in model_id_lower:
        # Use faster-whisper backend if requested
        if _ASR_BACKEND == "faster-whisper":
            # faster-whisper needs CT2-converted weights.  The official
            # ``openai/whisper-*`` IDs are HF Transformers checkpoints
            # without ``model.bin``; rewrite to the Systran CT2 mirrors.
            ct2_mirrors = {
                "openai/whisper-tiny":      "Systran/faster-whisper-tiny",
                "openai/whisper-base":      "Systran/faster-whisper-base",
                "openai/whisper-small":     "Systran/faster-whisper-small",
                "openai/whisper-medium":    "Systran/faster-whisper-medium",
                "openai/whisper-large":     "Systran/faster-whisper-large-v1",
                "openai/whisper-large-v2":  "Systran/faster-whisper-large-v2",
                "openai/whisper-large-v3":  "Systran/faster-whisper-large-v3",
            }
            mapped = ct2_mirrors.get(model_id)
            if mapped:
                logger.info(
                    "faster-whisper backend: rewriting %s → %s (CT2 mirror)",
                    model_id, mapped,
                )
                return FasterWhisperASR(model_id=mapped, device=device)
            # Fine-tuned HF Whisper checkpoints (e.g. ayoubkirouane/whisper-small-ar)
            # have no CT2 mirror — fall back to the transformers backend
            # so they can still load.
            if model_id.startswith(("openai/", "Systran/", "guillaumekln/")):
                return FasterWhisperASR(model_id=model_id, device=device)
            logger.info(
                "faster-whisper backend requested for %s, but it is not a "
                "CT2-converted model — falling back to transformers Whisper.",
                model_id,
            )
            cls = WhisperASR
        else:
            cls = WhisperASR
    elif "wav2vec2" in model_id_lower:
        cls = Wav2Vec2ASR
    elif "omniasr" in model_id_lower:
        cls = OmniASRModel
    else:
        cls = _MODEL_REGISTRY.get(model_id)
        if cls is None:
            raise ValueError(
                f"Unknown ASR model: {model_id}. "
                f"Supported: {list(_MODEL_REGISTRY.keys())}"
            )

    return cls(model_id=model_id, device=device)

