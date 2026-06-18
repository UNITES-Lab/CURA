"""
Graph Retriever.

Retrieves paths and neighbors from the knowledge graph using Neo4j.
Based on DALK methodology for KG path finding and neighbor retrieval.
"""

import os
from dataclasses import dataclass, field
from typing import Optional

from .kg_config import (
    get_active_kg_config,
    KGConfig,
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD,
    KG_MAX_HOPS,
    KG_TOP_K_PATHS,
    KG_TOP_K_NEIGHBORS,
)


# =============================================================================
# Path and Neighbor Data Structures
# =============================================================================

@dataclass
class KGPath:
    """Represents a path in the knowledge graph."""
    entities: list[str]
    relations: list[str]
    path_length: int = 0

    def __post_init__(self):
        self.path_length = len(self.relations)

    def to_string(self) -> str:
        """Convert path to string format: entity -> relation -> entity -> ..."""
        parts = []
        for i, entity in enumerate(self.entities):
            parts.append(entity.replace("_", " "))
            if i < len(self.relations):
                parts.append(f"->{self.relations[i].replace('_', ' ')}->")
        return "".join(parts)

    def to_triple_list(self) -> list[tuple[str, str, str]]:
        """Convert path to list of triples."""
        triples = []
        for i in range(len(self.relations)):
            triples.append((
                self.entities[i],
                self.relations[i],
                self.entities[i + 1],
            ))
        return triples


@dataclass
class KGNeighbor:
    """Represents neighbor information for an entity."""
    entity: str
    relation: str
    neighbors: list[str] = field(default_factory=list)

    def to_string(self) -> str:
        """Convert to string format: entity -> relation -> [neighbors]."""
        neighbor_str = ", ".join([n.replace("_", " ") for n in self.neighbors[:5]])
        if len(self.neighbors) > 5:
            neighbor_str += f" ... (+{len(self.neighbors) - 5} more)"
        return f"{self.entity.replace('_', ' ')} -> {self.relation.replace('_', ' ')} -> [{neighbor_str}]"

    def to_triple_list(self) -> list[tuple[str, str, str]]:
        """Convert to list of triples."""
        return [(self.entity, self.relation, n) for n in self.neighbors]


# =============================================================================
# Graph Retriever
# =============================================================================

class GraphRetriever:
    """
    Retrieves paths and neighbors from Neo4j knowledge graph.

    Provides methods for:
    - Finding shortest paths between entities
    - Getting neighbor entities with relationships
    """

    def __init__(
        self,
        kg_config: KGConfig | None = None,
        uri: str | None = None,
        username: str | None = None,
        password: str | None = None,
    ):
        """
        Initialize the graph retriever.

        Args:
            kg_config: KG configuration
            uri: Neo4j URI (overrides config)
            username: Neo4j username (overrides config)
            password: Neo4j password (overrides config)
        """
        self.kg_config = kg_config or get_active_kg_config()

        # Neo4j connection settings
        self.uri = uri or NEO4J_URI
        self.username = username or NEO4J_USERNAME
        self.password = password or NEO4J_PASSWORD

        # Lazy driver initialization
        self._driver = None
        self._session = None

    def _get_driver(self):
        """Lazy load Neo4j driver."""
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
                self._driver = GraphDatabase.driver(
                    self.uri,
                    auth=(self.username, self.password),
                )
            except ImportError:
                raise ImportError(
                    "neo4j is required. Install with: pip install neo4j"
                )
            except Exception as e:
                raise ConnectionError(f"Failed to connect to Neo4j: {e}")
        return self._driver

    def _get_session(self):
        """Get Neo4j session."""
        if self._session is None:
            driver = self._get_driver()
            database = self.kg_config.neo4j_database or "neo4j"
            self._session = driver.session(database=database)
        return self._session

    def close(self):
        """Close Neo4j connection."""
        if self._session:
            self._session.close()
            self._session = None
        if self._driver:
            self._driver.close()
            self._driver = None

    def find_shortest_paths(
        self,
        start_entity: str,
        end_entity: str,
        max_hops: int | None = None,
        top_k: int | None = None,
    ) -> list[KGPath]:
        """
        Find shortest paths between two entities.

        Args:
            start_entity: Starting entity name
            end_entity: Ending entity name
            max_hops: Maximum path length
            top_k: Maximum number of paths to return

        Returns:
            List of KGPath objects
        """
        max_hops = max_hops or KG_MAX_HOPS
        top_k = top_k or KG_TOP_K_PATHS

        query = """
        MATCH (start_entity:Entity {name: $start_entity_name}),
              (end_entity:Entity {name: $end_entity_name})
        MATCH p = allShortestPaths((start_entity)-[*..%d]->(end_entity))
        RETURN p
        LIMIT %d
        """ % (max_hops, top_k * 2)  # Get more to filter

        try:
            session = self._get_session()
            result = session.run(
                query,
                start_entity_name=start_entity,
                end_entity_name=end_entity,
            )

            paths = []
            for record in result:
                path = record["p"]

                entities = []
                relations = []

                for i in range(len(path.nodes)):
                    node = path.nodes[i]
                    entity_name = node.get("name", "")
                    entities.append(entity_name)

                    if i < len(path.relationships):
                        rel = path.relationships[i]
                        relations.append(rel.type)

                kg_path = KGPath(
                    entities=entities,
                    relations=relations,
                )
                paths.append(kg_path)

                if len(paths) >= top_k:
                    break

            return paths

        except Exception as e:
            print(f"Path finding failed: {e}")
            return []

    def get_neighbors(
        self,
        entity: str,
        max_neighbors: int | None = None,
        exclude_relations: list[str] | None = None,
    ) -> list[KGNeighbor]:
        """
        Get neighbors of an entity.

        Args:
            entity: Entity name
            max_neighbors: Maximum neighbors per relation type
            exclude_relations: Relations to exclude

        Returns:
            List of KGNeighbor objects
        """
        max_neighbors = max_neighbors or KG_TOP_K_NEIGHBORS
        exclude_relations = exclude_relations or []

        query = """
        MATCH (e:Entity {name: $entity_name})-[r]->(n)
        RETURN type(r) AS relationship_type,
               collect(n.name) AS neighbor_entities
        """

        try:
            session = self._get_session()
            result = session.run(query, entity_name=entity)

            neighbors = []
            for record in result:
                rel_type = record["relationship_type"]

                # Skip excluded relations
                if rel_type in exclude_relations:
                    continue

                neighbor_entities = record["neighbor_entities"]

                # Limit neighbors
                if len(neighbor_entities) > max_neighbors:
                    neighbor_entities = neighbor_entities[:max_neighbors]

                kg_neighbor = KGNeighbor(
                    entity=entity,
                    relation=rel_type,
                    neighbors=neighbor_entities,
                )
                neighbors.append(kg_neighbor)

            return neighbors

        except Exception as e:
            print(f"Neighbor retrieval failed: {e}")
            return []

    def get_entity_relations(self, entity: str) -> list[dict]:
        """
        Get all relations for an entity (both outgoing and incoming).

        Args:
            entity: Entity name

        Returns:
            List of relation info dicts
        """
        query = """
        MATCH (e:Entity {name: $entity_name})-[r]-(n)
        RETURN type(r) AS relation,
               CASE WHEN startNode(r) = e THEN 'outgoing' ELSE 'incoming' END AS direction,
               n.name AS connected_entity
        LIMIT 100
        """

        try:
            session = self._get_session()
            result = session.run(query, entity_name=entity)

            relations = []
            for record in result:
                relations.append({
                    "relation": record["relation"],
                    "direction": record["direction"],
                    "connected_entity": record["connected_entity"],
                })

            return relations

        except Exception as e:
            print(f"Relation retrieval failed: {e}")
            return []

    def entity_exists(self, entity: str) -> bool:
        """Check if entity exists in the KG."""
        query = """
        MATCH (e:Entity {name: $entity_name})
        RETURN COUNT(e) > 0 AS exists
        """

        try:
            session = self._get_session()
            result = session.run(query, entity_name=entity)
            record = result.single()
            return record["exists"] if record else False
        except Exception:
            return False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# =============================================================================
# Convenience Functions
# =============================================================================

def find_paths(
    start_entity: str,
    end_entity: str,
    max_hops: int = 5,
    top_k: int = 5,
) -> list[KGPath]:
    """
    Convenience function to find paths between entities.

    Args:
        start_entity: Starting entity
        end_entity: Ending entity
        max_hops: Maximum path length
        top_k: Maximum number of paths

    Returns:
        List of KGPath objects

    Example:
        >>> paths = find_paths("Alzheimer's disease", "tau")
        >>> for p in paths:
        ...     print(p.to_string())
    """
    with GraphRetriever() as retriever:
        return retriever.find_shortest_paths(
            start_entity, end_entity,
            max_hops=max_hops, top_k=top_k,
        )


def get_neighbors(
    entity: str,
    max_neighbors: int = 10,
) -> list[KGNeighbor]:
    """
    Convenience function to get entity neighbors.

    Args:
        entity: Entity name
        max_neighbors: Maximum neighbors per relation

    Returns:
        List of KGNeighbor objects

    Example:
        >>> neighbors = get_neighbors("Alzheimer's disease")
        >>> for n in neighbors:
        ...     print(n.to_string())
    """
    with GraphRetriever() as retriever:
        return retriever.get_neighbors(entity, max_neighbors=max_neighbors)


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Graph Retriever Test")
    print("=" * 60)

    print("\nNote: This test requires Neo4j to be running.")
    print("Skipping actual Neo4j calls in test mode.")

    # Demo of data structures
    demo_path = KGPath(
        entities=["Alzheimer's disease", "tau", "neurodegeneration"],
        relations=["associated_with", "causes"],
    )
    print(f"\nDemo path: {demo_path.to_string()}")
    print(f"Path length: {demo_path.path_length}")
    print(f"Triples: {demo_path.to_triple_list()}")

    demo_neighbor = KGNeighbor(
        entity="Alzheimer's disease",
        relation="has_symptom",
        neighbors=["memory_loss", "confusion", "disorientation"],
    )
    print(f"\nDemo neighbor: {demo_neighbor.to_string()}")
