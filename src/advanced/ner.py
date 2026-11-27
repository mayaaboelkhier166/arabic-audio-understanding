"""
Named Entity Recognition (NER) Module.

Extracts and highlights entities (people, organizations, locations) from Arabic text.
"""

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Try to import transformers for actual NER model
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not available, using placeholder NER")


@dataclass
class Entity:
    """Represents a named entity."""

    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0


@dataclass
class NERResult:
    """Result from NER processing."""

    entities: List[Entity]
    entity_counts: Dict[str, int]
    processing_time: float


class ArabicNER:
    """
    Arabic Named Entity Recognition using transformers.

    Uses Hugging Face pipeline for token classification with AraBERT models.

    Parameters
    ----------
    model_name : str
        Model name for NER (default: CAMeL-Lab/bert-base-arabic-camelbert-ca-sentiment-AR).
    """

    def __init__(self, model_name: str = "aubmindlab/bert-base-arabertv2"):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None

    def _get_model(self):
        if self._model is not None:
            return self._model
        if not TRANSFORMERS_AVAILABLE:
            return None
        try:
            self._model = pipeline(
                "token-classification",
                model=self.model_name,
                aggregation_strategy="simple",
            )
            logger.info("Loaded NER model: %s", self.model_name)
        except Exception as e:
            logger.warning("Failed to load NER model %s: %s", self.model_name, e)
            self._model = None
        return self._model

    def extract_entities(self, text: str) -> NERResult:
        """
        Extract named entities from text.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        NERResult
            Extracted entities and metadata.
        """
        import time

        t0 = time.time()

        if self._get_model() is not None:
            entities = self._extract_entities_model(text)
        else:
            entities = self._extract_entities_simple(text)

        # Count entities by type
        entity_counts = {}
        for entity in entities:
            if entity.label not in entity_counts:
                entity_counts[entity.label] = 0
            entity_counts[entity.label] += 1

        processing_time = time.time() - t0

        return NERResult(
            entities=entities,
            entity_counts=entity_counts,
            processing_time=processing_time,
        )

    def _extract_entities_model(self, text: str) -> List[Entity]:
        """
        Extract entities using the actual model.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        list[Entity]
            Extracted entities.
        """
        entities = []

        try:
            predictions = self._model(text)

            for pred in predictions:
                entities.append(
                    Entity(
                        text=pred["word"],
                        label=pred["entity_group"],
                        start=pred["start"],
                        end=pred["end"],
                        confidence=pred["score"],
                    )
                )
        except Exception as e:
            logger.error(f"Error during NER prediction: {e}")

        return entities

    def _extract_entities_simple(self, text: str) -> List[Entity]:
        """
        Simple entity extraction using patterns.

        This is a placeholder. In production, use a proper NER model.

        Parameters
        ----------
        text : str
            Input text.

        Returns
        -------
        list[Entity]
            Extracted entities.
        """
        entities = []

        # Simple patterns (placeholder)
        # In production, use AraBERT or similar Arabic NER model
        patterns = {
            "PERSON": [],
            "ORG": [],
            "LOC": [],
        }

        # Extract capitalized words as potential entities (very basic)
        words = text.split()
        for i, word in enumerate(words):
            if word and word[0].isupper():
                # Very basic heuristic
                if len(word) > 3:
                    entities.append(
                        Entity(
                            text=word,
                            label="MISC",  # Miscellaneous
                            start=text.find(word),
                            end=text.find(word) + len(word),
                        )
                    )

        return entities

    def filter_entities(self, entities: List[Entity], labels: List[str]) -> List[Entity]:
        """
        Filter entities by label.

        Parameters
        ----------
        entities : list[Entity]
            List of entities.
        labels : list[str]
            Labels to keep.

        Returns
        -------
        list[Entity]
            Filtered entities.
        """
        return [e for e in entities if e.label in labels]

    def highlight_entities(self, text: str, entities: List[Entity]) -> str:
        """
        Highlight entities in text with HTML-like markup.

        Parameters
        ----------
        text : str
            Original text.
        entities : list[Entity]
            Entities to highlight.

        Returns
        -------
        str
            Text with highlighted entities.
        """
        # Sort entities by position (reverse order to avoid index shifting)
        sorted_entities = sorted(entities, key=lambda e: e.start, reverse=True)

        for entity in sorted_entities:
            text = (
                text[: entity.start]
                + f'<span class="entity-{entity.label.lower()}">{entity.text}</span>'
                + text[entity.end :]
            )

        return text
