"""
Unit tests for Knowledge Graph module.
"""

import pytest
from src.knowledge.knowledge_graph import KnowledgeGraphBuilder, KnowledgeGraphResult, Relationship
from src.advanced.ner import Entity


def test_knowledge_graph_initialization():
    """Test knowledge graph builder initialization."""
    kg = KnowledgeGraphBuilder()
    assert kg.ner_model is not None
    assert kg._graph == {}


def test_build_graph():
    """Test building knowledge graph from documents."""
    kg = KnowledgeGraphBuilder()
    documents = [
        "ذهب محمد إلى الرياض",
        "السعودية دولة عربية",
    ]

    result = kg.build_graph(documents)

    assert isinstance(result, KnowledgeGraphResult)
    assert result.entities is not None
    assert result.relationships is not None
    assert result.processing_time >= 0


def test_extract_relationships():
    """Test relationship extraction."""
    kg = KnowledgeGraphBuilder()
    entities = [
        Entity(text="محمد", label="PERSON", start=0, end=4),
        Entity(text="الرياض", label="LOC", start=10, end=15),
    ]

    relationships = kg._extract_relationships(entities)

    assert isinstance(relationships, list)
    for rel in relationships:
        assert rel.source is not None
        assert rel.target is not None
        assert rel.relation is not None


def test_query_graph():
    """Test querying the knowledge graph."""
    kg = KnowledgeGraphBuilder()
    documents = ["ذهب محمد إلى الرياض"]

    kg.build_graph(documents)
    result = kg.query_graph("محمد")

    assert isinstance(result, dict)
    assert "entity" in result
    assert "related" in result


def test_query_nonexistent_entity():
    """Test querying a non-existent entity."""
    kg = KnowledgeGraphBuilder()
    documents = ["ذهب محمد إلى الرياض"]

    kg.build_graph(documents)
    result = kg.query_graph("غير_موجود")

    assert isinstance(result, dict)
    assert result["entity"] == "غير_موجود"
    assert result["related"] == []


def test_visualize_graph():
    """Test graph visualization data."""
    kg = KnowledgeGraphBuilder()
    documents = ["ذهب محمد إلى الرياض"]

    kg.build_graph(documents)
    viz_data = kg.visualize_graph()

    assert "nodes" in viz_data
    assert "edges" in viz_data
    assert isinstance(viz_data["nodes"], list)
    assert isinstance(viz_data["edges"], list)


def test_graph_metadata():
    """Test graph metadata."""
    kg = KnowledgeGraphBuilder()
    documents = ["ذهب محمد إلى الرياض", "السعودية دولة عربية"]

    result = kg.build_graph(documents)

    assert result.graph_metadata is not None
    assert "num_entities" in result.graph_metadata
    assert "num_relationships" in result.graph_metadata
    assert "num_unique_entities" in result.graph_metadata
