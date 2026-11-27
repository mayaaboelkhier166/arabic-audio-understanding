"""Shared utility functions."""

from src.utils.device import get_device
from src.utils.audio_utils import load_audio, chunk_audio, get_audio_duration
from src.utils.arabic_text_utils import normalize_arabic, remove_diacritics
from src.utils.metrics import compute_wer, compute_rouge, compute_precision_at_k, compute_recall_at_k, compute_mrr
