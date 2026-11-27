"""
Entity Linker Module.

Resolves entity mentions from NER to canonical Wikidata QIDs using:
1. mGENRE (multilingual GENRE) — primary, supports Arabic
2. Fuzzy match against a Wikidata Arabic alias dump — fallback

Each linked entity carries (qid, canonical_name, mention_count, avg_confidence).
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


@dataclass
class LinkedEntity:
    """An entity mention resolved to a Wikidata QID."""

    mention: str
    qid: str
    canonical_name: str
    entity_type: str
    confidence: float
    mention_count: int = 1


class EntityLinker:
    """
    Link Arabic entity mentions to Wikidata QIDs.

    Parameters
    ----------
    genre_model : str
        mGENRE model ID for entity linking.
    alias_dump_path : str
        Path to Wikidata Arabic alias dump (JSON).
    min_confidence : float
        Minimum confidence to accept a link.
    """

    def __init__(
        self,
        genre_model: str = "facebook/mGENRE",
        alias_dump_path: str = "",
        min_confidence: float = 0.3,
    ):
        self.genre_model = genre_model
        self.alias_dump_path = alias_dump_path
        self.min_confidence = min_confidence
        self._model = None
        self._alias_index: Dict[str, str] = {}  # lowercase name → qid

    @property
    def model(self):
        if self._model is None:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.genre_model)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.genre_model)
                logger.info("Loaded mGENRE entity linker: %s", self.genre_model)
            except Exception as exc:
                logger.warning("mGENRE unavailable (%s); using alias fallback", exc)
                self._model = None
        return self._model

    def link_entities(
        self,
        mentions: List[dict],  # Each: {"text": str, "label": str, "confidence": float}
    ) -> List[LinkedEntity]:
        """
        Link entity mentions to Wikidata QIDs.

        Parameters
        ----------
        mentions : list[dict]
            NER output mentions with text, label, confidence.

        Returns
        -------
        list[LinkedEntity]
        """
        if not mentions:
            return []

        linked = []
        for mention in mentions:
            text = mention.get("text", "")
            label = mention.get("label", "MISC")
            conf = mention.get("confidence", 0.5)

            if not text:
                continue

            # Try mGENRE first
            qid, canonical, link_conf = self._link_with_genre(text)
            if qid and link_conf >= self.min_confidence:
                linked.append(LinkedEntity(
                    mention=text, qid=qid, canonical_name=canonical,
                    entity_type=label, confidence=link_conf,
                ))
                continue

            # Fallback: fuzzy alias match
            qid, canonical, link_conf = self._link_with_alias(text)
            if qid and link_conf >= self.min_confidence:
                linked.append(LinkedEntity(
                    mention=text, qid=qid, canonical_name=canonical,
                    entity_type=label, confidence=link_conf,
                ))
                continue

            # No link found — create an unresolved entity
            linked.append(LinkedEntity(
                mention=text, qid="", canonical_name=text,
                entity_type=label, confidence=0.0,
            ))

        # Deduplicate by QID, incrementing mention_count
        deduped: Dict[str, LinkedEntity] = {}
        for e in linked:
            key = e.qid or e.mention
            if key in deduped:
                deduped[key].mention_count += 1
                deduped[key].confidence = max(deduped[key].confidence, e.confidence)
            else:
                deduped[key] = e

        return list(deduped.values())

    def _link_with_genre(self, text: str) -> Tuple[str, str, float]:
        """Link using mGENRE model."""
        model = self.model
        if model is None or self._tokenizer is None:
            return ("", "", 0.0)

        try:
            import torch
            input_text = f"[START] {text} [END]"
            inputs = self._tokenizer(input_text, return_tensors="pt", max_length=128, truncation=True)
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    num_beams=5,
                    num_return_sequences=3,
                    max_length=30,
                )
            candidates = [
                self._tokenizer.decode(o, skip_special_tokens=True).strip()
                for o in outputs
            ]
            # Parse "Q12345 [SEP] Entity Name" format
            for cand in candidates:
                if cand.startswith("Q") and " " in cand:
                    parts = cand.split(" ", 1)
                    qid = parts[0]
                    name = parts[1] if len(parts) > 1 else text
                    return (qid, name, 0.7)
            return ("", "", 0.0)
        except Exception as exc:
            logger.debug("mGENRE linking failed for '%s': %s", text, exc)
            return ("", "", 0.0)

    def _link_with_alias(self, text: str) -> Tuple[str, str, float]:
        """Link using fuzzy match against Wikidata alias dump."""
        if not self._alias_index:
            self._load_alias_dump()

        # Exact match (case-insensitive)
        key = text.strip().lower()
        if key in self._alias_index:
            return (self._alias_index[key], text, 0.5)

        # Simple prefix/contains match
        for alias, qid in self._alias_index.items():
            if alias.startswith(key) or key.startswith(alias):
                return (qid, text, 0.4)

        return ("", "", 0.0)

    def _load_alias_dump(self) -> None:
        """Load Wikidata Arabic alias dump into index."""
        if not self.alias_dump_path or not os.path.exists(self.alias_dump_path):
            return
        try:
            import json
            with open(self.alias_dump_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            # Expected format: {"Q12345": ["الاسم العربي", ...], ...}
            for qid, aliases in data.items():
                for alias in aliases:
                    self._alias_index[alias.strip().lower()] = qid
            logger.info("Loaded %d Wikidata aliases from %s", len(self._alias_index), self.alias_dump_path)
        except Exception as exc:
            logger.warning("Failed to load alias dump: %s", exc)
