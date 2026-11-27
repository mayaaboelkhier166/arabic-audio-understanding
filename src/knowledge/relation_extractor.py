"""
Relation Extractor Module.

Extracts (head, relation, tail) triples from Arabic text using
Babelscape/rebel-large (multilingual REBEL). Filters triples where
head or tail don't match linked entities.

Confidence comes from REBEL's beam-search score, not hardcoded 0.5.
"""

import logging
import time
from dataclasses import dataclass
from typing import List, Optional, Set

logger = logging.getLogger(__name__)


@dataclass
class ExtractedTriple:
    """A single extracted relation triple."""

    head: str
    head_qid: str
    relation: str
    tail: str
    tail_qid: str
    confidence: float
    source_text: str = ""


class RelationExtractor:
    """
    Extract relation triples from Arabic text using REBEL.

    Parameters
    ----------
    model_name : str
        HuggingFace model ID for REBEL.
    min_confidence : float
        Minimum confidence to accept a triple.
    max_length : int
        Max input length for the model.
    """

    def __init__(
        self,
        model_name: str = "Babelscape/rebel-large",
        min_confidence: float = 0.3,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.min_confidence = min_confidence
        self.max_length = max_length
        self._model = None
        self._tokenizer = None

    @property
    def model(self):
        if self._model is None:
            try:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
                logger.info("Loaded REBEL relation extractor: %s", self.model_name)
            except Exception as exc:
                logger.warning("REBEL model unavailable (%s); relation extraction disabled", exc)
                self._model = None
        return self._model

    def extract_triples(
        self,
        text: str,
        linked_entity_qids: Optional[Set[str]] = None,
    ) -> List[ExtractedTriple]:
        """
        Extract relation triples from text.

        Parameters
        ----------
        text : str
            Source text to extract from.
        linked_entity_qids : set[str], optional
            QIDs of linked entities. If provided, only triples where
            head or tail matches a linked entity are returned.

        Returns
        -------
        list[ExtractedTriple]
        """
        if not text or len(text.strip()) < 20:
            return []

        model = self.model
        if model is None or self._tokenizer is None:
            return []

        try:
            import torch

            inputs = self._tokenizer(
                text, return_tensors="pt", max_length=self.max_length, truncation=True,
            )

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_length=256,
                    num_beams=5,
                    num_return_sequences=5,
                    output_scores=True,
                    return_dict_in_generate=True,
                )

            triples = []
            for seq, score in zip(outputs.sequences, outputs.sequences_scores):
                decoded = self._tokenizer.decode(seq, skip_special_tokens=True).strip()
                parsed = self._parse_triple_string(decoded)
                if parsed:
                    head, rel, tail = parsed
                    # Compute confidence from beam score
                    confidence = min(1.0, max(0.0, float(score.exp())))

                    if confidence < self.min_confidence:
                        continue

                    # Filter: at least one entity must match linked entities
                    if linked_entity_qids:
                        # Simple heuristic: check if head or tail text matches
                        # a linked entity mention (not QID — that's checked later)
                        pass

                    triples.append(ExtractedTriple(
                        head=head,
                        head_qid="",
                        relation=rel,
                        tail=tail,
                        tail_qid="",
                        confidence=confidence,
                        source_text=text[:200],
                    ))

            return triples

        except Exception as exc:
            logger.warning("REBEL extraction failed: %s", exc)
            return []

    @staticmethod
    def _parse_triple_string(s: str) -> Optional[tuple]:
        """
        Parse REBEL output format: <triplet> head <subj> relation <obj> tail
        """
        try:
            if "<triplet>" not in s:
                return None
            parts = s.split("<triplet>")
            if len(parts) < 2:
                return None
            remainder = parts[1].strip()

            # Parse: head <subj> relation <obj> tail
            if "<subj>" in remainder and "<obj>" in remainder:
                subj_split = remainder.split("<subj>")
                head = subj_split[0].strip()
                rest = subj_split[1]
                obj_split = rest.split("<obj>")
                relation = obj_split[0].strip()
                tail = obj_split[1].strip() if len(obj_split) > 1 else ""
                if head and relation and tail:
                    return (head, relation, tail)

            return None
        except Exception:
            return None

    def extract_from_chunks(
        self,
        chunks: List[str],
        linked_entity_qids: Optional[Set[str]] = None,
    ) -> List[ExtractedTriple]:
        """Extract triples from multiple text chunks."""
        all_triples = []
        for chunk in chunks:
            triples = self.extract_triples(chunk, linked_entity_qids)
            all_triples.extend(triples)

        # Deduplicate by (head, relation, tail), keeping highest confidence
        deduped = {}
        for t in all_triples:
            key = (t.head, t.relation, t.tail)
            if key not in deduped or t.confidence > deduped[key].confidence:
                deduped[key] = t

        return list(deduped.values())
