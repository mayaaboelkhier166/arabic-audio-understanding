"""
Knowledge Graph Module.

Builds knowledge graph from podcast content using:
1. AraBERT NER for entity mentions
2. mGENRE / alias-fallback for entity linking → Wikidata QIDs
3. REBEL for relation extraction with beam-search confidence
4. Neo4j for typed graph persistence and queries

All gated by FEATURE_KNOWLEDGE_GRAPH (default off).
"""

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set

from src.advanced.ner import ArabicNER, Entity

logger = logging.getLogger(__name__)

# Try to import neo4j for graph storage
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    logger.debug("neo4j not available, using in-memory graph")


@dataclass
class Relationship:
    """Represents a relationship between entities."""

    source: str
    source_qid: str
    target: str
    target_qid: str
    relation: str
    confidence: float
    source_episode_id: str = ""
    source_segment_id: str = ""


@dataclass
class KnowledgeGraphResult:
    """Result from knowledge graph construction."""

    entities: List[Entity]
    linked_entities: List[dict]  # LinkedEntity dicts
    relationships: List[Relationship]
    graph_metadata: Dict
    processing_time: float


class KnowledgeGraphBuilder:
    """
    Knowledge graph builder for podcast content.

    Uses NER + entity linking + REBEL relation extraction.
    Supports Neo4j for persistent graph storage.

    Parameters
    ----------
    ner_model : ArabicNER
        NER model for entity extraction.
    neo4j_uri : str, optional
        Neo4j connection URI (e.g., "bolt://localhost:7687").
    neo4j_user : str, optional
        Neo4j username.
    neo4j_password : str, optional
        Neo4j password.
    """

    def __init__(
        self,
        ner_model: ArabicNER | None = None,
        neo4j_uri: str | None = None,
        neo4j_user: str | None = None,
        neo4j_password: str | None = None,
    ):
        self.ner_model = ner_model or ArabicNER()
        self._graph: Dict[str, List[Dict]] = {}
        self._neo4j_driver = None
        self._entity_linker = None
        self._relation_extractor = None
        self._neo4j_store = None

        if NEO4J_AVAILABLE and neo4j_uri:
            try:
                from src.knowledge.neo4j_store import Neo4jStore
                self._neo4j_store = Neo4jStore(
                    uri=neo4j_uri,
                    user=neo4j_user or "neo4j",
                    password=neo4j_password or "password",
                )
                if self._neo4j_store.is_connected:
                    logger.info("Neo4j store connected at %s", neo4j_uri)
                else:
                    self._neo4j_store = None
            except Exception as e:
                logger.warning("Failed to initialize Neo4j store: %s", e)
                self._neo4j_store = None

    @property
    def entity_linker(self):
        if self._entity_linker is None:
            from src.knowledge.entity_linker import EntityLinker
            self._entity_linker = EntityLinker()
        return self._entity_linker

    @property
    def relation_extractor(self):
        if self._relation_extractor is None:
            from src.knowledge.relation_extractor import RelationExtractor
            self._relation_extractor = RelationExtractor()
        return self._relation_extractor

    def build_graph(
        self,
        documents: List[str],
        episode_id: str = "",
    ) -> KnowledgeGraphResult:
        """
        Build knowledge graph from documents.

        Parameters
        ----------
        documents : list[str]
            List of documents (transcript chunks).
        episode_id : str
            Episode ID for provenance tracking.

        Returns
        -------
        KnowledgeGraphResult
        """
        t0 = time.time()

        all_entities = []
        all_linked = []
        all_relationships = []

        for doc_idx, doc in enumerate(documents):
            # Step 1: NER extraction
            ner_result = self.ner_model.extract_entities(doc)
            all_entities.extend(ner_result.entities)

            # Step 2: Entity linking
            mentions = [
                {"text": e.text, "label": e.label, "confidence": e.confidence}
                for e in ner_result.entities
            ]
            linked = self.entity_linker.link_entities(mentions)
            all_linked.extend(linked)

            # Step 3: Relation extraction with REBEL
            linked_qids = {e.qid for e in linked if e.qid}
            triples = self.relation_extractor.extract_triples(doc, linked_qids)

            # Step 4: Match triples to linked entities
            for triple in triples:
                head_qid = self._find_qid(triple.head, linked)
                tail_qid = self._find_qid(triple.tail, linked)
                all_relationships.append(Relationship(
                    source=triple.head,
                    source_qid=head_qid,
                    target=triple.tail,
                    target_qid=tail_qid,
                    relation=triple.relation,
                    confidence=triple.confidence,
                    source_episode_id=episode_id,
                    source_segment_id=str(doc_idx),
                ))

        # Build in-memory graph structure
        self._build_graph_structure(all_entities, all_relationships)

        # Save to Neo4j if available
        if self._neo4j_store and self._neo4j_store.is_connected:
            self._neo4j_store.write_entities(all_linked)
            self._neo4j_store.write_relations(all_relationships, episode_id)

        processing_time = time.time() - t0

        return KnowledgeGraphResult(
            entities=all_entities,
            linked_entities=[
                {"mention": e.mention, "qid": e.qid, "canonical_name": e.canonical_name,
                 "type": e.entity_type, "confidence": e.confidence, "mention_count": e.mention_count}
                for e in all_linked
            ],
            relationships=all_relationships,
            graph_metadata={
                "num_entities": len(all_entities),
                "num_linked_entities": len(all_linked),
                "num_relationships": len(all_relationships),
                "num_unique_entities": len(set(e.text for e in all_entities)),
                "neo4j_storage": self._neo4j_store is not None and self._neo4j_store.is_connected,
                "episode_id": episode_id,
            },
            processing_time=processing_time,
        )

    @staticmethod
    def _find_qid(entity_name: str, linked_entities) -> str:
        """Find QID for an entity name among linked entities."""
        name_lower = entity_name.strip().lower()
        for e in linked_entities:
            if e.mention.strip().lower() == name_lower or e.canonical_name.strip().lower() == name_lower:
                return e.qid
        return ""

    def _build_graph_structure(self, entities: List[Entity], relationships: List[Relationship]):
        """Build internal in-memory graph structure."""
        for entity in entities:
            if entity.text not in self._graph:
                self._graph[entity.text] = {"type": entity.label, "neighbors": []}

        for rel in relationships:
            if rel.source in self._graph and rel.target in self._graph:
                self._graph[rel.source]["neighbors"].append({
                    "target": rel.target,
                    "relation": rel.relation,
                    "confidence": rel.confidence,
                })
                self._graph[rel.target]["neighbors"].append({
                    "target": rel.source,
                    "relation": rel.relation,
                    "confidence": rel.confidence,
                })

    def query_graph(self, entity: str, max_depth: int = 2) -> Dict:
        """Query the knowledge graph for related entities."""
        if entity not in self._graph:
            return {"entity": entity, "related": []}

        visited = set()
        related = []
        self._dfs_search(entity, max_depth, 0, visited, related)
        return {"entity": entity, "related": related}

    def _dfs_search(self, node: str, max_depth: int, current_depth: int, visited: set, related: List):
        if current_depth >= max_depth or node in visited:
            return
        visited.add(node)
        if node in self._graph:
            for neighbor_info in self._graph[node]["neighbors"]:
                target = neighbor_info["target"] if isinstance(neighbor_info, dict) else neighbor_info
                if target not in visited:
                    related.append(neighbor_info)
                    self._dfs_search(target, max_depth, current_depth + 1, visited, related)

    def visualize_graph(self) -> Dict:
        """Get graph visualization data."""
        nodes = []
        edges = []
        for node, data in self._graph.items():
            nodes.append({"id": node, "type": data["type"]})
            for neighbor_info in data["neighbors"]:
                if isinstance(neighbor_info, dict):
                    edges.append({"source": node, "target": neighbor_info["target"],
                                  "relation": neighbor_info.get("relation", ""),
                                  "confidence": neighbor_info.get("confidence", 0.0)})
                else:
                    edges.append({"source": node, "target": neighbor_info})
        return {"nodes": nodes, "edges": edges}

    def close(self):
        """Close Neo4j connection."""
        if self._neo4j_store:
            self._neo4j_store.close()
