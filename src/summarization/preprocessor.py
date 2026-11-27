"""
Arabic text preprocessing for summarization.

Handles text cleaning, length-based truncation, and chunk splitting
for hierarchical summarization of long documents.
"""

import logging
import re
from typing import List

from src.utils.arabic_text_utils import normalize_arabic
from src.utils.text_quality import clean_asr_repetition_noise

logger = logging.getLogger(__name__)


class TextPreprocessor:
    """
    Preprocess Arabic text before feeding it to a summarization model.

    Parameters
    ----------
    max_input_length : int
        Maximum number of tokens (approximate, by whitespace) before
        the text is truncated or chunked.
    chunk_size : int
        Number of tokens per chunk for hierarchical summarization.
    chunk_overlap : int
        Overlap in tokens between consecutive chunks.
    """

    def __init__(
        self,
        max_input_length: int = 512,
        chunk_size: int = 512,
        chunk_overlap: int = 50,
    ):
        self.max_input_length = max_input_length
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def clean(self, text: str) -> str:
        """Apply basic Arabic text cleaning."""
        # Normalize Arabic characters and strip ASR decoder loops before
        # they reach the summarizer.
        text = normalize_arabic(text)
        text = clean_asr_repetition_noise(text)
        # Remove URLs
        text = re.sub(r"https?://\S+", "", text)
        # Remove extra punctuation repetitions
        text = re.sub(r"([.!?،؟]){2,}", r"\1", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def truncate(self, text: str, max_length: int | None = None) -> str:
        """Truncate text to approximately *max_length* whitespace tokens."""
        max_length = max_length or self.max_input_length
        words = text.split()
        if len(words) <= max_length:
            return text
        logger.debug("Truncating text from %d to %d tokens", len(words), max_length)
        return " ".join(words[:max_length])

    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks for hierarchical summarization.

        Returns
        -------
        list[str]
            Chunks of text, each approximately ``chunk_size`` tokens long.
        """
        words = text.split()
        if len(words) <= self.chunk_size:
            return [text]

        chunks = []
        step = self.chunk_size - self.chunk_overlap
        for i in range(0, len(words), step):
            chunk = " ".join(words[i : i + self.chunk_size])
            chunks.append(chunk)
            if i + self.chunk_size >= len(words):
                break

        logger.debug(
            "Split text into %d chunks (%d tokens each, %d overlap)",
            len(chunks),
            self.chunk_size,
            self.chunk_overlap,
        )
        return chunks

    def preprocess(self, text: str) -> str:
        """Clean + truncate a single text."""
        text = self.clean(text)
        text = self.truncate(text)
        return text
