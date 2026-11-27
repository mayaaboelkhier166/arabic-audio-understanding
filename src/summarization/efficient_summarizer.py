"""
Lightweight Arabic extractive summarizer.

Designed for fast CPU inference without downloading large seq2seq models.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import List


_SENT_SPLIT_RE = re.compile(r"(?<=[\.\!\?\u061f])\s+|\n+")
_TOKEN_RE = re.compile(r"[\u0600-\u06FFA-Za-z0-9]+")


@dataclass
class ScoredSentence:
    idx: int
    text: str
    score: float


class EfficientArabicExtractiveSummarizer:
    """Fast extractive summarizer using sentence scoring."""

    def __init__(self, target_ratio: float = 0.35, max_sentences: int = 4):
        self.target_ratio = max(0.15, min(0.7, target_ratio))
        self.max_sentences = max(1, max_sentences)

    def summarize(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""

        sentences = self._split_sentences(text)
        if len(sentences) <= 2:
            return " ".join(sentences).strip()

        # Token frequencies over whole document.
        tokens = self._tokenize(text)
        if not tokens:
            return " ".join(sentences[:2]).strip()
        freq = Counter(tokens)
        max_freq = max(freq.values()) or 1
        for k in list(freq.keys()):
            freq[k] = freq[k] / max_freq

        scored = []
        for idx, sent in enumerate(sentences):
            sent_tokens = self._tokenize(sent)
            if not sent_tokens:
                continue
            # Combine term salience + slight positional prior.
            token_score = sum(freq.get(tok, 0.0) for tok in sent_tokens) / (len(sent_tokens) ** 0.8)
            position_bonus = 0.08 if idx == 0 else (0.03 if idx == len(sentences) - 1 else 0.0)
            scored.append(ScoredSentence(idx=idx, text=sent, score=token_score + position_bonus))

        if not scored:
            return " ".join(sentences[:2]).strip()

        # Select top sentences by target length ratio, capped by max_sentences.
        target_chars = max(80, int(len(text) * self.target_ratio))
        top = sorted(scored, key=lambda s: s.score, reverse=True)
        selected: List[ScoredSentence] = []
        total_chars = 0
        for item in top:
            selected.append(item)
            total_chars += len(item.text)
            if len(selected) >= self.max_sentences or total_chars >= target_chars:
                break

        selected_sorted = sorted(selected, key=lambda s: s.idx)
        return " ".join(s.text.strip() for s in selected_sorted if s.text.strip()).strip()

    def _split_sentences(self, text: str) -> List[str]:
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s and s.strip()]
        if len(sents) <= 1:
            # Fallback for text without explicit punctuation.
            parts = [p.strip() for p in text.split("،") if p and p.strip()]
            return parts if parts else [text]
        return sents

    def _tokenize(self, text: str) -> List[str]:
        return _TOKEN_RE.findall(text)
