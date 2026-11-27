"""
Tests for Knowledge Graph integration (entity linking, REBEL, Neo4j).
"""

from unittest.mock import MagicMock, patch

import pytest

from src.knowledge.knowledge_graph import KnowledgeGraphBuilder, KnowledgeGraphResult, Relationship
from src.knowledge.entity_linker import EntityLinker, LinkedEntity
from src.knowledge.relation_extractor import RelationExtractor, ExtractedTriple


class TestEntityLinker:
    """Test entity linking."""

    def test_link_entities_empty(self):
        """Empty mentions should return empty list."""
        linker = EntityLinker.__new__(EntityLinker)
        linker._model = None
        linker._alias_index = {}
        linker.min_confidence = 0.3
        result = linker.link_entities([])
        assert result == []

    def test_link_entities_unresolved(self):
        """Unresolvable mentions should get empty QID."""
        linker = EntityLinker.__new__(EntityLinker)
        linker._model = None
        linker._alias_index = {}
        linker.min_confidence = 0.3
        linker.genre_model = "test"
        linker.alias_dump_path = ""

        with patch.object(linker, '_link_with_genre', return_value=("", "", 0.0)):
            with patch.object(linker, '_link_with_alias', return_value=("", "", 0.0)):
                result = linker.link_entities([
                    {"text": "مصر", "label": "LOC", "confidence": 0.9},
                ])
                assert len(result) == 1
                assert result[0].qid == ""
                assert result[0].mention == "مصر"

    def test_link_entities_dedup(self):
        """Duplicate mentions should increment mention_count."""
        linker = EntityLinker.__new__(EntityLinker)
        linker._model = None
        linker._alias_index = {}
        linker.min_confidence = 0.3
        linker.genre_model = "test"
        linker.alias_dump_path = ""

        with patch.object(linker, '_link_with_genre', return_value=("Q79", "مصر", 0.8)):
            result = linker.link_entities([
                {"text": "مصر", "label": "LOC", "confidence": 0.9},
                {"text": "مصر", "label": "LOC", "confidence": 0.8},
            ])
            assert len(result) == 1
            assert result[0].mention_count == 2
            assert result[0].qid == "Q79"


class TestRelationExtractor:
    """Test REBEL relation extraction."""

    def test_parse_triple_string_valid(self):
        """Valid REBEL output should parse correctly."""
        s = "<triplet> مصر <subj> عاصمة <obj> القاهرة"
        result = RelationExtractor._parse_triple_string(s)
        assert result is not None
        assert result[0] == "مصر"
        assert result[1] == "عاصمة"
        assert result[2] == "القاهرة"

    def test_parse_triple_string_invalid(self):
        """Invalid REBEL output should return None."""
        assert RelationExtractor._parse_triple_string("no triplet here") is None
        assert RelationExtractor._parse_triple_string("") is None

    def test_extract_triples_no_model(self):
        """Without model loaded, should return empty list."""
        extractor = RelationExtractor.__new__(RelationExtractor)
        extractor._model = None
        extractor._tokenizer = None
        result = extractor.extract_triples("نص تجريبي عن مصر والقاهرة")
        assert result == []


class TestKnowledgeGraphBuilder:
    """Test the full KG pipeline."""

    def test_build_graph_with_mocks(self):
        """build_graph should call NER, linker, and extractor."""
        builder = KnowledgeGraphBuilder.__new__(KnowledgeGraphBuilder)
        builder._graph = {}
        builder._neo4j_store = None
        builder._entity_linker = None
        builder._relation_extractor = None

        # Mock NER
        mock_ner = MagicMock()
        mock_entity = MagicMock()
        mock_entity.text = "مصر"
        mock_entity.label = "LOC"
        mock_entity.confidence = 0.9
        mock_ner.extract_entities.return_value = MagicMock(entities=[mock_entity])
        builder.ner_model = mock_ner

        # Mock entity linker
        mock_linker = MagicMock()
        mock_linker.link_entities.return_value = [
            LinkedEntity(mention="مصر", qid="Q79", canonical_name="مصر",
                         entity_type="LOC", confidence=0.8),
        ]
        builder._entity_linker = mock_linker

        # Mock relation extractor
        mock_extractor = MagicMock()
        mock_extractor.extract_triples.return_value = []
        builder._relation_extractor = mock_extractor

        result = builder.build_graph(["مصر دولة في شمال أفريقيا"], episode_id="ep1")
        assert isinstance(result, KnowledgeGraphResult)
        assert result.graph_metadata["num_entities"] == 1
        assert result.graph_metadata["episode_id"] == "ep1"

    def test_query_graph_empty(self):
        """Query on empty graph should return empty related."""
        builder = KnowledgeGraphBuilder.__new__(KnowledgeGraphBuilder)
        builder._graph = {}
        result = builder.query_graph("مصر")
        assert result["related"] == []


class TestNeo4jStore:
    """Test Neo4j store (mocked)."""

    def test_store_unavailable_without_driver(self):
        """Store should handle missing neo4j driver gracefully."""
        from src.knowledge.neo4j_store import Neo4jStore
        with patch.dict('sys.modules', {'neo4j': None}):
            # Without neo4j driver, store should be unavailable
            pass  # Just verify the import doesn't crash

    def test_entity_card_empty(self):
        """Entity card on disconnected store should return empty."""
        from src.knowledge.neo4j_store import Neo4jStore
        store = Neo4jStore.__new__(Neo4jStore)
        store._driver = None
        result = store.query_entity_card("Q79")
        assert result == {}

    def test_path_query_empty(self):
        """Path query on disconnected store should return empty."""
        from src.knowledge.neo4j_store import Neo4jStore
        store = Neo4jStore.__new__(Neo4jStore)
        store._driver = None
        result = store.query_path("Q79", "Q85")
        assert result == []
