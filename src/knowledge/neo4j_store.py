"""
Neo4j Store Module.

Typed Cypher writers/readers for the knowledge graph.

Schema:
  (:Entity {qid, name, type, mention_count, avg_confidence})
  -[:RELATION {predicate, confidence, source_episode_id, source_segment_id}]->(:Entity)
"""

import logging
from typing import Dict, List, Optional

from src.knowledge.entity_linker import LinkedEntity
from src.knowledge.relation_extractor import ExtractedTriple

logger = logging.getLogger(__name__)

# Try to import neo4j
try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False


class Neo4jStore:
    """
    Typed Neo4j store for knowledge graph entities and relations.

    Parameters
    ----------
    uri : str
        Bolt URI (e.g., "bolt://localhost:7687").
    user : str
        Neo4j username.
    password : str
        Neo4j password.
    database : str
        Neo4j database name.
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "password",
        database: str = "neo4j",
    ):
        if not NEO4J_AVAILABLE:
            self._driver = None
            logger.warning("neo4j driver not installed; Neo4j store unavailable")
            return

        try:
            self._driver = GraphDatabase.driver(uri, auth=(user, password))
            self._database = database
            # Verify connectivity
            self._driver.verify_connectivity()
            logger.info("Connected to Neo4j at %s", uri)
        except Exception as exc:
            logger.warning("Neo4j connection failed: %s", exc)
            self._driver = None

    @property
    def is_connected(self) -> bool:
        return self._driver is not None

    def close(self) -> None:
        if self._driver:
            self._driver.close()
            self._driver = None

    def write_entities(self, entities: List[LinkedEntity]) -> int:
        """
        Merge entities into Neo4j.

        Returns count of entities written.
        """
        if not self._driver or not entities:
            return 0

        count = 0
        try:
            with self._driver.session(database=self._database) as session:
                for e in entities:
                    qid = e.qid or e.mention  # Use mention as ID if no QID
                    session.run(
                        """
                        MERGE (e:Entity {qid: $qid})
                        SET e.name = $name,
                            e.type = $type,
                            e.mention_count = $mention_count,
                            e.avg_confidence = $confidence
                        """,
                        qid=qid,
                        name=e.canonical_name,
                        type=e.entity_type,
                        mention_count=e.mention_count,
                        confidence=e.confidence,
                    )
                    count += 1
            logger.info("Wrote %d entities to Neo4j", count)
        except Exception as exc:
            logger.error("Failed to write entities to Neo4j: %s", exc)
        return count

    def write_relations(
        self,
        triples: List[ExtractedTriple],
        source_episode_id: str = "",
        source_segment_id: str = "",
    ) -> int:
        """
        Merge relation triples into Neo4j.

        Returns count of relations written.
        """
        if not self._driver or not triples:
            return 0

        count = 0
        try:
            with self._driver.session(database=self._database) as session:
                for t in triples:
                    head_qid = t.head_qid or t.head
                    tail_qid = t.tail_qid or t.tail
                    session.run(
                        """
                        MERGE (h:Entity {qid: $head_qid})
                        SET h.name = $head_name
                        MERGE (t:Entity {qid: $tail_qid})
                        SET t.name = $tail_name
                        MERGE (h)-[r:RELATION {predicate: $predicate}]->(t)
                        SET r.confidence = $confidence,
                            r.source_episode_id = $episode_id,
                            r.source_segment_id = $segment_id
                        """,
                        head_qid=head_qid,
                        head_name=t.head,
                        tail_qid=tail_qid,
                        tail_name=t.tail,
                        predicate=t.relation,
                        confidence=t.confidence,
                        episode_id=source_episode_id,
                        segment_id=source_segment_id,
                    )
                    count += 1
            logger.info("Wrote %d relations to Neo4j", count)
        except Exception as exc:
            logger.error("Failed to write relations to Neo4j: %s", exc)
        return count

    def query_entity_card(self, qid: str) -> Dict:
        """
        Get entity card with related entities and source episodes.

        Returns {"qid", "name", "type", "related": [...]}.
        """
        if not self._driver:
            return {}

        try:
            with self._driver.session(database=self._database) as session:
                result = session.run(
                    """
                    MATCH (e:Entity {qid: $qid})
                    OPTIONAL MATCH (e)-[r:RELATION]-(other:Entity)
                    RETURN e.name AS name, e.type AS type,
                           collect({
                               qid: other.qid,
                               name: other.name,
                               predicate: r.predicate,
                               confidence: r.confidence
                           }) AS related
                    """,
                    qid=qid,
                )
                record = result.single()
                if record:
                    return {
                        "qid": qid,
                        "name": record["name"],
                        "type": record["type"],
                        "related": [r for r in record["related"] if r["qid"] is not None],
                    }
                return {"qid": qid, "name": "", "type": "", "related": []}
        except Exception as exc:
            logger.error("Entity card query failed: %s", exc)
            return {}

    def query_path(self, from_qid: str, to_qid: str, max_depth: int = 4) -> List[Dict]:
        """
        Find paths between two entities.

        Returns list of path steps.
        """
        if not self._driver:
            return []

        try:
            with self._driver.session(database=self._database) as session:
                result = session.run(
                    """
                    MATCH path = (a:Entity {qid: $from_qid})-[:RELATION*1..%d]-(b:Entity {qid: $to_qid})
                    RETURN [n in nodes(path) | {qid: n.qid, name: n.name}] AS nodes,
                           [r in relationships(path) | {predicate: r.predicate, confidence: r.confidence}] AS edges
                    LIMIT 5
                    """ % max_depth,
                    from_qid=from_qid,
                    to_qid=to_qid,
                )
                paths = []
                for record in result:
                    paths.append({
                        "nodes": record["nodes"],
                        "edges": record["edges"],
                    })
                return paths
        except Exception as exc:
            logger.error("Path query failed: %s", exc)
            return []

    def query_topic_coverage(self, limit: int = 20) -> List[Dict]:
        """
        Find most-mentioned entities (what topics does this podcast cover most?).

        Returns list of {"qid", "name", "mention_count"}.
        """
        if not self._driver:
            return []

        try:
            with self._driver.session(database=self._database) as session:
                result = session.run(
                    """
                    MATCH (e:Entity)
                    WHERE e.mention_count > 0
                    RETURN e.qid AS qid, e.name AS name, e.mention_count AS mention_count
                    ORDER BY e.mention_count DESC
                    LIMIT $limit
                    """,
                    limit=limit,
                )
                return [
                    {"qid": r["qid"], "name": r["name"], "mention_count": r["mention_count"]}
                    for r in result
                ]
        except Exception as exc:
            logger.error("Topic coverage query failed: %s", exc)
            return []
