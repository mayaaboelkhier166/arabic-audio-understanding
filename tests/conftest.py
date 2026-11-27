"""
Shared test fixtures and configuration.
"""

import sys
import pytest
import numpy as np
from pathlib import Path


# ── Paths ─────────────────────────────────────────────────────────────────────

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

# Make ``src.*`` importable from every test, regardless of how pytest is invoked.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Text Fixtures ─────────────────────────────────────────────────────────────

@pytest.fixture
def arabic_text() -> str:
    """Sample Arabic paragraph for testing."""
    return (
        "الذكاء الاصطناعي هو فرع من فروع علم الحاسوب يهتم بإنشاء أنظمة "
        "ذكية قادرة على أداء مهام تتطلب ذكاءً بشرياً مثل التعلم والتفكير "
        "وحل المشكلات واتخاذ القرارات. يعتمد الذكاء الاصطناعي على خوارزميات "
        "معقدة وكميات كبيرة من البيانات لتدريب النماذج."
    )


@pytest.fixture
def arabic_text_with_diacritics() -> str:
    """Arabic text with tashkeel for normalisation testing."""
    return "بِسْمِ اللَّهِ الرَّحْمَنِ الرَّحِيمِ"


@pytest.fixture
def arabic_texts() -> list[str]:
    """Multiple Arabic texts for batch testing."""
    return [
        "تعد مصر من أقدم الحضارات في العالم",
        "يعتبر النيل أطول أنهار العالم",
        "القاهرة هي عاصمة جمهورية مصر العربية",
        "الأهرامات من عجائب الدنيا السبع القديمة",
        "اللغة العربية هي لغة القرآن الكريم",
    ]


# ── Audio Fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def sample_waveform() -> np.ndarray:
    """1-second sine wave at 440 Hz (A4 note), 16kHz sample rate."""
    sr = 16_000
    duration = 1.0
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    waveform = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return waveform


@pytest.fixture
def sample_rate() -> int:
    return 16_000


@pytest.fixture
def short_waveform() -> np.ndarray:
    """0.5-second waveform."""
    sr = 16_000
    return np.random.randn(sr // 2).astype(np.float32)


@pytest.fixture
def long_waveform() -> np.ndarray:
    """60-second waveform (needs chunking)."""
    sr = 16_000
    return np.random.randn(sr * 60).astype(np.float32)


# ── Embedding Fixtures ────────────────────────────────────────────────────────

@pytest.fixture
def sample_embeddings() -> np.ndarray:
    """10 random L2-normalised 768-dim embeddings."""
    rng = np.random.default_rng(42)
    embs = rng.standard_normal((10, 768)).astype(np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    return embs / norms


@pytest.fixture
def query_embedding() -> np.ndarray:
    """Single random L2-normalised 768-dim embedding."""
    rng = np.random.default_rng(99)
    emb = rng.standard_normal(768).astype(np.float32)
    return emb / np.linalg.norm(emb)
