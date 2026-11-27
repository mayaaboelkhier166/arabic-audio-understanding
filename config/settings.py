"""
Central configuration for the Arabic Audio Understanding system.

All model names, hyperparameters, paths, and runtime settings are
defined here as frozen dataclasses so they are typed, immutable,
and self-documenting.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
import os

from dotenv import load_dotenv

load_dotenv()


def _set_deterministic_seeds() -> None:
    """Set seeds for reproducible evaluation runs."""
    import numpy as np
    try:
        import torch
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    except ImportError:
        pass
    try:
        from transformers import set_seed
        set_seed(42)
    except ImportError:
        pass


if os.getenv("DETERMINISTIC", "0") == "1":
    _set_deterministic_seeds()

# ── Project root ──────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ── Directories ───────────────────────────────────────────────────────────────
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUTS_DIR / "models"
INDEXES_DIR = OUTPUTS_DIR / "indexes"
RESULTS_DIR = OUTPUTS_DIR / "results"
TRANSCRIPTIONS_DIR = OUTPUTS_DIR / "transcriptions"
SUMMARIES_DIR = OUTPUTS_DIR / "summaries"


# ── ASR Configuration ────────────────────────────────────────────────────────
@dataclass
class ASRConfig:
    """Configuration for Automatic Speech Recognition models."""

    # Available models
    WHISPER_LARGE_V3: str = "openai/whisper-large-v3"
    WHISPER_SMALL_AR: str = "ayoubkirouane/whisper-small-ar"
    WAV2VEC2_XLSR_AR: str = "jonatasgrosman/wav2vec2-large-xlsr-53-arabic"
    OMNIASR_LLM_1B: str = "omniASR_LLM_Unlimited_1B_v2"
    GRANITE_SPEECH: str = "ibm-granite/granite-speech-4.1-2b"

    # OmniASR language code for Arabic
    omniasr_language: str = "arb_Arab"

    # Language-based routing: auto-select best model per language
    # Arabic → OmniASR (WER ~11%), English → Granite Speech (WER 5.33)
    language_routing_enabled: bool = os.getenv("ASR_LANGUAGE_ROUTING", "1") == "1"

    # Default model for inference (auto-selected by GPU availability)
    default_model_cpu: str = os.getenv("ASR_MODEL_CPU", "openai/whisper-small")
    default_model_gpu: str = os.getenv("ASR_MODEL_GPU", "openai/whisper-large-v3")
    default_model: str = ""  # resolved at runtime; see _resolve_default_model()

    # Generation kwargs for evaluation (beam search for accuracy)
    eval_num_beams: int = 5
    eval_language: str = os.getenv("ASR_LANGUAGE", "auto")
    eval_task: str = "transcribe"

    # Audio preprocessing
    sample_rate: int = 16_000
    max_audio_duration: float = 30.0  # seconds per chunk
    normalize_audio: bool = True
    chunking_mode: str = "vad"  # "vad" or "fixed"

    # Fine-tuning hyperparameters (LoRA)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )
    learning_rate: float = 1e-4
    train_batch_size: int = 2
    eval_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    num_train_epochs: int = 3
    warmup_steps: int = 500
    max_steps: int = -1  # -1 means use num_train_epochs
    fp16: bool = False  # CPU-only

    # Dataset - using versioned Common Voice (generic ID was removed from HF Hub)
    dataset_name: str = "mozilla-foundation/common_voice_14_0"
    dataset_language: str = "ar"
    dataset_config_name: str = "ar"  # For loading specific language config
    max_train_samples: Optional[int] = None  # None = use all
    max_eval_samples: Optional[int] = None

    # Output
    output_dir: str = str(MODELS_DIR / "asr")
    logging_steps: int = 25
    save_steps: int = 500
    eval_steps: int = 500

    def __post_init__(self):
        if not self.default_model:
            self.default_model = self._resolve_default_model()

    @staticmethod
    def _resolve_default_model() -> str:
        """Pick Whisper Large v3 when GPU available; Small AR as CPU fallback."""
        env_model = os.getenv("ASR_MODEL")
        if env_model:
            return env_model
        try:
            import torch
            if torch.cuda.is_available():
                return os.getenv("ASR_MODEL_GPU", "openai/whisper-large-v3")
        except ImportError:
            pass
        return os.getenv("ASR_MODEL_CPU", "openai/whisper-small")


# ── Summarization Configuration ──────────────────────────────────────────────
@dataclass
class SummarizationConfig:
    """Configuration for Arabic text summarization models."""

    # Available models
    FAST_EXTRACTIVE: str = "fast-extractive-ar"
    ARAT5: str = "malmarjeh/t5-arabic-text-summarization"
    MT5: str = "ahmed0189/mT5-Arabic-text-summarization"
    ARABART: str = "abdalrahmanshahrour/arabartsummarization"
    # mT5 fine-tuned directly on XL-Sum (44 languages including Arabic).
    # Strong default for the XL-Sum eval since it matches the training
    # distribution.  Larger than the Arabic-only summarizers (~2.4 GB on
    # disk) so swap in only when RAM permits.
    XLSUM_MT5: str = "csebuetnlp/mT5_multilingual_XLSum"

    # Default model
    default_model: str = "malmarjeh/t5-arabic-text-summarization"

    # Generation parameters — tuned for podcast/long-form summaries.
    # 80-300 token range produces 3–6 sentence summaries that actually
    # reflect the episode instead of one-liners.
    max_input_length: int = 1024
    max_output_length: int = 300
    min_output_length: int = 80
    # Production: greedy decoding (num_beams=1).  Beam search at width 6
    # is 4-5× slower per call without measurable ROUGE gain on our
    # podcast inputs.  Eval scripts can override via ``eval_num_beams``
    # to compare model quality with deeper search.
    num_beams: int = 1
    eval_num_beams: int = 4
    no_repeat_ngram_size: int = 4
    length_penalty: float = 1.0  # 2.0 biases too short; 1.0 is neutral
    early_stopping: bool = True

    # LLM summarizer backend (gated behind SUMMARIZER_BACKEND env var)
    llm_backend: str = os.getenv("SUMMARIZER_BACKEND", "transformers")  # transformers | llm

    # Hierarchical summarization
    chunk_size: int = 512  # tokens per chunk for long texts
    chunk_overlap: int = 50

    # Fine-tuning hyperparameters (LoRA)
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.1
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q", "v"]
    )
    learning_rate: float = 3e-4
    train_batch_size: int = 4
    eval_batch_size: int = 8
    gradient_accumulation_steps: int = 4
    num_train_epochs: int = 3
    warmup_steps: int = 200
    max_steps: int = -1
    fp16: bool = False

    # Dataset
    dataset_name: str = "csebuetnlp/xlsum"
    dataset_language: str = "arabic"
    max_train_samples: Optional[int] = None
    max_eval_samples: Optional[int] = None

    # Output
    output_dir: str = str(MODELS_DIR / "summarization")
    logging_steps: int = 25
    save_steps: int = 500
    eval_steps: int = 500

    def __post_init__(self) -> None:
        if self.max_output_length <= 0:
            raise ValueError(f"SummarizationConfig.max_output_length must be > 0, got {self.max_output_length}")
        if self.min_output_length < 0:
            raise ValueError(f"SummarizationConfig.min_output_length must be >= 0, got {self.min_output_length}")
        if self.min_output_length >= self.max_output_length:
            raise ValueError(
                f"SummarizationConfig.min_output_length ({self.min_output_length}) "
                f"must be < max_output_length ({self.max_output_length})"
            )
        if self.max_input_length <= 0:
            raise ValueError(f"SummarizationConfig.max_input_length must be > 0, got {self.max_input_length}")
        if self.chunk_size <= 0:
            raise ValueError(f"SummarizationConfig.chunk_size must be > 0, got {self.chunk_size}")
        if self.chunk_overlap < 0:
            raise ValueError(f"SummarizationConfig.chunk_overlap must be >= 0, got {self.chunk_overlap}")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"SummarizationConfig.chunk_overlap ({self.chunk_overlap}) "
                f"must be < chunk_size ({self.chunk_size})"
            )
        if not (0.0 < self.length_penalty <= 5.0):
            raise ValueError(f"SummarizationConfig.length_penalty must be in (0, 5], got {self.length_penalty}")


# ── Embedding Configuration ──────────────────────────────────────────────────
@dataclass
class EmbeddingConfig:
    """Configuration for semantic embedding models."""

    # Available models
    LABSE: str = "sentence-transformers/LaBSE"
    ARAGEMMA: str = "Omartificial-Intelligence-Space/AraGemma-Embedding-300m"
    MPNET: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    # E5 family — auto-applies "query: " / "passage: " prefixes via encoder.py
    E5_SMALL: str = "intfloat/multilingual-e5-small"   # 384-dim, ~470 MB, RAM-friendly
    E5_BASE: str = "intfloat/multilingual-e5-base"     # 768-dim, ~1.1 GB
    E5_LARGE: str = "intfloat/multilingual-e5-large"   # 1024-dim, ~2.2 GB, best quality
    BGE_M3: str = "BAAI/bge-m3"

    # Model dimensions
    MODEL_DIMS: dict = field(
        default_factory=lambda: {
            "sentence-transformers/LaBSE": 768,
            "Omartificial-Intelligence-Space/AraGemma-Embedding-300m": 300,
            "sentence-transformers/paraphrase-multilingual-mpnet-base-v2": 768,
            "intfloat/multilingual-e5-small": 384,
            "intfloat/multilingual-e5-base": 768,
            "intfloat/multilingual-e5-large": 1024,
            "BAAI/bge-m3": 1024,
        }
    )

    # Default model (e5-large outperforms LaBSE on Arabic IR)
    default_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-large")

    # E5-style query/passage prefixes
    use_e5_prefixes: bool = True  # auto-enabled for e5/bge models

    # Encoding parameters
    batch_size: int = 32
    normalize_embeddings: bool = True
    show_progress_bar: bool = True

    def __post_init__(self) -> None:
        if self.batch_size <= 0:
            raise ValueError(f"EmbeddingConfig.batch_size must be > 0, got {self.batch_size}")


# ── Search Configuration ─────────────────────────────────────────────────────
@dataclass
class SearchConfig:
    """Configuration for FAISS search engine."""

    # Index type
    index_type: str = "IndexFlatIP"  # Inner product (cosine after normalization)

    # Search parameters
    top_k: int = 5
    score_threshold: float = 0.0  # Minimum similarity to return

    # Paths
    index_dir: str = str(INDEXES_DIR)
    default_index_name: str = "arabic_audio_index"

    # Dataset for evaluation
    eval_dataset: str = "hsseinmz/arcd"

    def __post_init__(self) -> None:
        if self.top_k <= 0:
            raise ValueError(f"SearchConfig.top_k must be > 0, got {self.top_k}")
        if not (0.0 <= self.score_threshold <= 1.0):
            raise ValueError(f"SearchConfig.score_threshold must be in [0, 1], got {self.score_threshold}")


# ── QA Configuration ──────────────────────────────────────────────────────────
@dataclass
class QAConfig:
    """Configuration for Question Answering module."""

    qa_backend: str = os.getenv("QA_BACKEND", "hybrid")  # extractive | rag | hybrid
    extractive_model: str = "ZeyadAhmed/AraElectra-Arabic-SQuADv2-QA"
    rag_top_k: int = 5
    min_extractive_confidence: float = 0.3
    faithfulness_threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.qa_backend not in ("extractive", "rag", "hybrid"):
            raise ValueError(f"QAConfig.qa_backend must be extractive|rag|hybrid, got '{self.qa_backend}'")
        if self.rag_top_k <= 0:
            raise ValueError(f"QAConfig.rag_top_k must be > 0, got {self.rag_top_k}")
        if not (0.0 <= self.min_extractive_confidence <= 1.0):
            raise ValueError(f"QAConfig.min_extractive_confidence must be in [0,1], got {self.min_extractive_confidence}")


# ── Streaming ASR Configuration ───────────────────────────────────────────────
@dataclass
class StreamingConfig:
    """Configuration for streaming ASR module."""

    buffer_seconds: float = float(os.getenv("STREAMING_BUFFER_SECONDS", "30"))
    step_seconds: float = float(os.getenv("STREAMING_STEP_SECONDS", "5"))
    sample_rate: int = 16000
    vad_filter: bool = True

    def __post_init__(self) -> None:
        if self.buffer_seconds <= 0:
            raise ValueError(f"StreamingConfig.buffer_seconds must be > 0, got {self.buffer_seconds}")
        if self.step_seconds <= 0:
            raise ValueError(f"StreamingConfig.step_seconds must be > 0, got {self.step_seconds}")
        if self.step_seconds >= self.buffer_seconds:
            raise ValueError(
                f"StreamingConfig.step_seconds ({self.step_seconds}) "
                f"must be < buffer_seconds ({self.buffer_seconds})"
            )


# ── Feature Flags ────────────────────────────────────────────────────────────
@dataclass
class FeatureFlagsConfig:
    """Feature flags for gating experimental / placeholder modules.

    When a flag is False, the corresponding API endpoint returns 501 and the
    Gradio tab is hidden or shows a disabled message.  This prevents production
    users from hitting placeholder implementations.
    """

    enable_diarization: bool = os.getenv("FEATURE_DIARIZATION", "0") == "1"
    enable_sentiment: bool = os.getenv("FEATURE_SENTIMENT", "1") == "1"
    enable_topic_modeling: bool = os.getenv("FEATURE_TOPIC_MODELING", "1") == "1"
    enable_qa: bool = os.getenv("FEATURE_QA", "1") == "1"
    enable_knowledge_graph: bool = os.getenv("FEATURE_KG", "0") == "1"
    enable_ensemble: bool = os.getenv("FEATURE_ENSEMBLE", "0") == "1"
    enable_streaming: bool = os.getenv("FEATURE_STREAMING", "0") == "1"
    enable_chapters: bool = os.getenv("FEATURE_CHAPTERS", "0") == "1"
    enable_faithfulness: bool = os.getenv("FEATURE_FAITHFULNESS", "0") == "1"
    enable_feeds: bool = os.getenv("FEATURE_FEEDS", "0") == "1"
    enable_dialect: bool = os.getenv("FEATURE_DIALECT", "0") == "1"


# ── Storage Configuration ────────────────────────────────────────────────────
@dataclass
class StorageConfig:
    """Configuration for object storage backend."""

    backend: str = os.getenv("STORAGE_BACKEND", "local")  # local | s3 | gcs
    bucket_name: str = os.getenv("STORAGE_BUCKET", "")
    endpoint_url: str = os.getenv("STORAGE_ENDPOINT_URL", "")
    region: str = os.getenv("STORAGE_REGION", "")
    access_key: str = os.getenv("STORAGE_ACCESS_KEY", "")
    secret_key: str = os.getenv("STORAGE_SECRET_KEY", "")
    local_base_path: str = str(OUTPUTS_DIR)


# ── Job Queue Configuration ──────────────────────────────────────────────────
@dataclass
class JobQueueConfig:
    """Configuration for async job processing (Celery + Redis)."""

    broker_url: str = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
    result_backend: str = os.getenv("CELERY_RESULT_BACKEND", "redis://localhost:6379/1")
    task_serializer: str = "json"
    result_serializer: str = "json"
    task_track_started: bool = True
    task_time_limit: int = 3600  # 1 hour hard limit
    task_soft_time_limit: int = 3300  # 55 min soft limit
    worker_concurrency: int = int(os.getenv("CELERY_CONCURRENCY", "2"))
    poll_interval_ms: int = 2000


# ── Auth Configuration ───────────────────────────────────────────────────────
@dataclass
class AuthConfig:
    """Configuration for JWT authentication and authorization."""

    secret_key: str = os.getenv("AUTH_SECRET_KEY", "change-me-in-production")
    algorithm: str = os.getenv("AUTH_ALGORITHM", "HS256")
    access_token_expire_minutes: int = int(os.getenv("AUTH_TOKEN_EXPIRE_MIN", "60"))
    enabled: bool = os.getenv("AUTH_ENABLED", "0") == "1"
    default_quota_episodes_per_day: int = int(os.getenv("AUTH_QUOTA_EPISODES_DAY", "10"))
    default_quota_seconds_per_day: int = int(os.getenv("AUTH_QUOTA_SECONDS_DAY", "3600"))


# ── Database Configuration ───────────────────────────────────────────────────
@dataclass
class DatabaseConfig:
    """Configuration for persistent metadata store."""

    url: str = os.getenv("DATABASE_URL", "sqlite:///outputs/metadata.db")
    echo: bool = os.getenv("DATABASE_ECHO", "0") == "1"
    pool_size: int = int(os.getenv("DATABASE_POOL_SIZE", "5"))
    max_overflow: int = int(os.getenv("DATABASE_MAX_OVERFLOW", "10"))


# ── Pipeline Configuration ───────────────────────────────────────────────────
@dataclass
class PipelineConfig:
    """Configuration for the end-to-end pipeline."""

    asr: ASRConfig = field(default_factory=ASRConfig)
    summarization: SummarizationConfig = field(default_factory=SummarizationConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    search: SearchConfig = field(default_factory=SearchConfig)
    features: FeatureFlagsConfig = field(default_factory=FeatureFlagsConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    job_queue: JobQueueConfig = field(default_factory=JobQueueConfig)
    auth: AuthConfig = field(default_factory=AuthConfig)
    database: DatabaseConfig = field(default_factory=DatabaseConfig)

    # Pipeline behaviour
    device: str = os.getenv("DEVICE", "cpu")
    enable_summarization: bool = True
    enable_search_indexing: bool = True
    verbose: bool = True

    # Output
    output_dir: str = str(OUTPUTS_DIR)


def get_config() -> PipelineConfig:
    """Return a default PipelineConfig, reading overrides from .env."""
    return PipelineConfig()
