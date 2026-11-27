"""
Summarization model wrappers with factory pattern.

Includes both transformer-based summarizers and a lightweight
extractive fallback for speed-sensitive scenarios.
"""

import logging
from abc import ABC, abstractmethod

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from config.settings import SummarizationConfig
from src.summarization.efficient_summarizer import EfficientArabicExtractiveSummarizer
from src.utils.device import get_device

logger = logging.getLogger(__name__)


class BaseSummarizer(ABC):
    """Base class for summarization model wrappers."""

    def __init__(
        self,
        model_id: str,
        device: torch.device | None = None,
        config: SummarizationConfig | None = None,
    ):
        self.model_id = model_id
        self.device = device or get_device()
        self.config = config or SummarizationConfig()
        self.model = None
        self.tokenizer = None

    @abstractmethod
    def load(self) -> "BaseSummarizer":
        """Load model and tokenizer."""
        ...

    def is_loaded(self) -> bool:
        return self.model is not None and self.tokenizer is not None

    def _load_tokenizer_with_fallback(self, model_id: str):
        """Prefer fast tokenizer; fallback to slow tokenizer if needed."""
        try:
            return AutoTokenizer.from_pretrained(model_id, use_fast=True, trust_remote_code=True)
        except Exception as exc_fast:
            logger.warning(
                "Fast tokenizer load failed for %s (%s). Retrying with slow tokenizer.",
                model_id,
                exc_fast,
            )
            return AutoTokenizer.from_pretrained(model_id, use_fast=False, trust_remote_code=True)

    @torch.no_grad()
    def summarize(self, text: str) -> str:
        """Generate a summary for the given text."""
        if not self.is_loaded():
            self.load()

        inputs = self.tokenizer(
            text,
            max_length=self.config.max_input_length,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        # Dynamic generation lengths prevent pathological behavior on short inputs.
        input_tokens = int(inputs["attention_mask"].sum().item())
        dynamic_max = min(
            self.config.max_output_length,
            max(16, int(input_tokens * 0.75)),
        )
        dynamic_min = min(
            self.config.min_output_length,
            max(6, int(dynamic_max * 0.35)),
            max(5, dynamic_max - 1),
        )

        summary_ids = self.model.generate(
            inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=dynamic_max,
            min_length=dynamic_min,
            num_beams=self.config.num_beams,
            no_repeat_ngram_size=self.config.no_repeat_ngram_size,
            length_penalty=self.config.length_penalty,
            early_stopping=self.config.early_stopping,
        )

        summary = self.tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        return summary.strip()


class AraT5Summarizer(BaseSummarizer):
    """AraT5 Arabic text summarization model."""

    def load(self) -> "AraT5Summarizer":
        logger.info("Loading AraT5: %s", self.model_id)
        self.tokenizer = self._load_tokenizer_with_fallback(self.model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        logger.info("AraT5 loaded on %s", self.device)
        return self


class MT5Summarizer(BaseSummarizer):
    """mT5 Arabic summarization model."""

    def load(self) -> "MT5Summarizer":
        logger.info("Loading mT5: %s", self.model_id)
        self.tokenizer = self._load_tokenizer_with_fallback(self.model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        logger.info("mT5 loaded on %s", self.device)
        return self


class AraBARTSummarizer(BaseSummarizer):
    """AraBART summarization model."""

    def load(self) -> "AraBARTSummarizer":
        logger.info("Loading AraBART: %s", self.model_id)
        self.tokenizer = self._load_tokenizer_with_fallback(self.model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        logger.info("AraBART loaded on %s", self.device)
        return self


class BartCNNSummarizer(BaseSummarizer):
    """English summarization via ``facebook/bart-large-cnn`` (or any BART-CNN variant)."""

    def load(self) -> "BartCNNSummarizer":
        logger.info("Loading BART-CNN (English): %s", self.model_id)
        self.tokenizer = self._load_tokenizer_with_fallback(self.model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id, trust_remote_code=True)
        self.model.to(self.device)
        self.model.eval()
        logger.info("BART-CNN loaded on %s", self.device)
        return self


class EfficientExtractiveSummarizer(BaseSummarizer):
    """Lightweight extractive summarizer for fast CPU usage."""

    def __init__(
        self,
        model_id: str,
        device: torch.device | None = None,
        config: SummarizationConfig | None = None,
    ):
        super().__init__(model_id=model_id, device=device, config=config)
        self._engine: EfficientArabicExtractiveSummarizer | None = None

    def load(self) -> "EfficientExtractiveSummarizer":
        logger.info("Loading efficient extractive summarizer: %s", self.model_id)
        self._engine = EfficientArabicExtractiveSummarizer(
            target_ratio=0.35,
            max_sentences=4,
        )
        # Satisfy BaseSummarizer.is_loaded contract.
        self.model = self._engine
        self.tokenizer = self._engine
        return self

    def summarize(self, text: str) -> str:
        if not self.is_loaded():
            self.load()
        return self._engine.summarize(text)


_MODEL_REGISTRY = {
    "malmarjeh/t5-arabic-text-summarization": AraT5Summarizer,
    "ahmed0189/mT5-Arabic-text-summarization": MT5Summarizer,
    "abdalrahmanshahrour/arabartsummarization": AraBARTSummarizer,
    # mT5 fine-tuned on XL-Sum — best ROUGE on the XL-Sum eval set
    # because it matches the training distribution exactly.
    "csebuetnlp/mT5_multilingual_XLSum": MT5Summarizer,
    "facebook/bart-large-cnn": BartCNNSummarizer,
    "sshleifer/distilbart-cnn-12-6": BartCNNSummarizer,
    "fast-extractive-ar": EfficientExtractiveSummarizer,
}


def create_summarizer(
    model_id: str,
    device: torch.device | None = None,
    config: SummarizationConfig | None = None,
) -> BaseSummarizer:
    """
    Factory: create a summarization model wrapper by model ID.
    """
    cls = _MODEL_REGISTRY.get(model_id)
    if cls is None:
        model_lower = model_id.lower()
        if "t5" in model_lower and "mt5" not in model_lower:
            cls = AraT5Summarizer
        elif "mt5" in model_lower:
            cls = MT5Summarizer
        elif "bart-large-cnn" in model_lower or "distilbart-cnn" in model_lower:
            cls = BartCNNSummarizer
        elif "bart" in model_lower:
            cls = AraBARTSummarizer
        elif "fast-extractive" in model_lower:
            cls = EfficientExtractiveSummarizer
        else:
            logger.warning("Unknown model %s, using AraT5Summarizer wrapper", model_id)
            cls = AraT5Summarizer

    return cls(model_id=model_id, device=device, config=config)
