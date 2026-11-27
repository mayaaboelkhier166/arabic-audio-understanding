"""
Keyword spotting in Arabic transcriptions.

Two strategies:
  1. Substring / regex matching for exact keywords (diacritic-normalised)
  2. Embedding similarity for semantic matching

Both haystack and keyword list are pre-normalised with
``normalize_arabic_for_wer`` so that fully-diacritised ASR output
(``"تِكْنُولُوجْيَا"``) still matches a user-supplied keyword
(``"تكنولوجيا"``).  The original (un-normalised) keyword text is what's
returned in the match list, so callers always see the input word
exactly as they supplied it.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import List

import numpy as np

from src.utils.arabic_text_utils import normalize_arabic_for_wer

logger = logging.getLogger(__name__)

# Default Arabic keywords to spot (emergency, deadline, exam, meeting, urgent)
DEFAULT_KEYWORDS = [
    "طوارئ",        # emergency
    "موعد نهائي",   # deadline
    "امتحان",       # exam
    "اجتماع",       # meeting
    "عاجل",         # urgent
    "مهم",          # important
    "تحذير",        # warning
    "خطر",          # danger
    "مساعدة",       # help
    "إنذار",        # alert
]


@dataclass
class KeywordMatch:
    """A detected keyword occurrence."""

    keyword: str
    method: str  # "substring" or "semantic"
    position: int = -1  # character offset, -1 for semantic
    score: float = 1.0  # 1.0 for exact match, cosine for semantic


@dataclass
class KeywordSpottingResult:
    """Result of keyword spotting on a text."""

    text: str
    matches: List[KeywordMatch] = field(default_factory=list)
    keywords_found: List[str] = field(default_factory=list)

    @property
    def num_matches(self) -> int:
        return len(self.matches)

    @property
    def has_matches(self) -> bool:
        return len(self.matches) > 0


class KeywordSpotter:
    """
    Spot keywords in Arabic text using substring and/or semantic matching.

    Parameters
    ----------
    keywords : list[str], optional
        Keywords to search for. Defaults to ``DEFAULT_KEYWORDS``.
    use_semantic : bool
        If True, also use embedding similarity for semantic matching.
    semantic_threshold : float
        Minimum cosine similarity for a semantic match.
    """

    def __init__(
        self,
        keywords: List[str] | None = None,
        use_semantic: bool = False,
        semantic_threshold: float = 0.7,
    ):
        self.keywords = keywords or DEFAULT_KEYWORDS
        self.use_semantic = use_semantic
        self.semantic_threshold = semantic_threshold
        self._encoder = None

    @property
    def encoder(self):
        if self._encoder is None:
            from src.embeddings.encoder import SemanticEncoder
            self._encoder = SemanticEncoder()
        return self._encoder

    def spot(
        self,
        text: str,
        custom_keywords: List[str] | None = None,
    ) -> KeywordSpottingResult:
        """
        Find keyword occurrences in the given text.

        Parameters
        ----------
        text : str
            Arabic text to search.
        custom_keywords : list[str], optional
            Additional keywords to merge with the default keyword list.

        Returns
        -------
        KeywordSpottingResult
        """
        result = KeywordSpottingResult(text=text)
        active_keywords = self._resolve_keywords(custom_keywords)

        # Strategy 1: Substring matching with Arabic normalisation.
        # Whisper often emits fully-diacritised text ("تِكْنُولُوجْيَا"),
        # but users supply un-vocalised keywords ("تكنولوجيا").  Strip
        # diacritics + normalise alef/ya variants on BOTH sides so the
        # match succeeds regardless of which form the model produced.
        norm_text = normalize_arabic_for_wer(text)
        for keyword in active_keywords:
            norm_keyword = normalize_arabic_for_wer(keyword)
            if not norm_keyword:
                continue
            pattern = re.compile(re.escape(norm_keyword))
            for match in pattern.finditer(norm_text):
                km = KeywordMatch(
                    keyword=keyword,  # original (un-normalised) form
                    method="substring",
                    position=match.start(),
                    score=1.0,
                )
                result.matches.append(km)
                if keyword not in result.keywords_found:
                    result.keywords_found.append(keyword)

        # Strategy 2: Semantic matching
        if self.use_semantic:
            self._semantic_spot(text, result, active_keywords)

        logger.info(
            "Keyword spotting: %d matches for %d keywords",
            result.num_matches,
            len(result.keywords_found),
        )
        return result

    def _resolve_keywords(self, custom_keywords: List[str] | None = None) -> List[str]:
        """Return de-duplicated keywords from defaults + optional custom list."""
        if not custom_keywords:
            return list(self.keywords)

        merged = []
        seen = set()
        for keyword in list(self.keywords) + list(custom_keywords):
            key = keyword.strip()
            if not key:
                continue
            if key in seen:
                continue
            seen.add(key)
            merged.append(key)
        return merged

    def _semantic_spot(
        self,
        text: str,
        result: KeywordSpottingResult,
        keywords: List[str],
    ) -> None:
        """Add semantic matches based on embedding similarity."""
        # Split text into sentences/phrases
        sentences = re.split(r"[.!?،؟\n]+", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        if not sentences:
            return

        # Normalise both sides before encoding so vocalised/diacritised
        # Arabic from ASR doesn't get a different embedding from the
        # un-vocalised keyword the user typed in.  Mirrors the substring
        # path's normalisation.
        norm_sentences = [normalize_arabic_for_wer(s) for s in sentences]
        norm_keywords = [normalize_arabic_for_wer(k) for k in keywords]

        # Encode sentences and keywords
        sent_embeddings = self.encoder.encode_texts(norm_sentences)
        kw_embeddings = self.encoder.encode_texts(norm_keywords)

        # Compute pairwise similarities
        for k_idx, keyword in enumerate(keywords):
            for s_idx, sentence in enumerate(sentences):
                sim = float(np.dot(sent_embeddings[s_idx], kw_embeddings[k_idx]))
                if sim >= self.semantic_threshold:
                    km = KeywordMatch(
                        keyword=keyword,
                        method="semantic",
                        position=-1,
                        score=sim,
                    )
                    result.matches.append(km)
                    if keyword not in result.keywords_found:
                        result.keywords_found.append(keyword)
