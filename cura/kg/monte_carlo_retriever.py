"""
Monte Carlo Path Exploration for Knowledge Graphs.

Implements random walk-based path finding as an alternative to shortest-path
algorithms. Uses weighted transition probabilities based on relation types
and softmax temperature scaling for exploration-exploitation control.

This provides a drop-in replacement for GraphRetriever.find_shortest_paths()
with stochastic exploration that can discover diverse, non-obvious paths.
"""

import math
import random
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .graph_retriever import GraphRetriever, KGPath
from .kg_config import (
    KGConfig,
    KG_TOP_K_PATHS,
)


# =============================================================================
# Configuration
# =============================================================================

# Master switch for Monte Carlo path finding
MC_PATH_FINDING_ENABLED: bool = False  # Off by default; enable to use MC instead of shortest paths

# Monte Carlo parameters
MC_NUM_WALKS: int = 100       # Number of random walks to perform
MC_WALK_LENGTH: int = 6       # Maximum steps per walk
MC_NUM_PATHS: int = 10        # Number of top paths to return
MC_RESTART_PROB: float = 0.1  # Probability of restarting walk from start entity
MC_TEMPERATURE: float = 1.0   # Softmax temperature for transition probabilities


# =============================================================================
# Default Relation Weights
# =============================================================================

DEFAULT_RELATION_WEIGHTS: dict[str, float] = {
    # High importance clinical relations
    "treats": 1.0,
    "causes": 0.95,
    "diagnoses": 0.95,
    "indicates": 0.9,
    "contraindicated": 0.9,
    "has_symptom": 0.9,
    "symptoms_of": 0.9,
    "associated_with": 0.85,

    # Moderate importance
    "interacts_with": 0.8,
    "inhibits": 0.8,
    "induces": 0.8,
    "regulates": 0.75,
    "upregulates": 0.75,
    "downregulates": 0.75,
    "metabolized_by": 0.7,
    "targets": 0.7,
    "mechanism": 0.7,

    # Structural/ontological relations
    "subtype_of": 0.6,
    "part_of": 0.6,
    "located_in": 0.55,
    "produced_by": 0.55,
    "function_of": 0.5,

    # General relations
    "resembles": 0.4,
    "covaries": 0.4,
    "binds": 0.65,
    "palliates": 0.6,
    "affects_pathway": 0.65,
    "has_phenotype": 0.7,
    "associated_gene": 0.7,
    "caused_by": 0.9,
    "encodes": 0.6,
    "requires_test": 0.7,
    "treated_by": 0.95,
    "interacts": 0.7,
}

# Default weight for unknown relation types
DEFAULT_UNKNOWN_RELATION_WEIGHT: float = 0.5


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class ScoredPath:
    """A KG path with exploration score and visit count."""
    path: KGPath
    score: float = 0.0
    visit_count: int = 1


# =============================================================================
# Monte Carlo Retriever
# =============================================================================

class MonteCarloRetriever:
    """
    Monte Carlo random walk-based path finder for knowledge graphs.

    Wraps an existing GraphRetriever and provides stochastic path exploration
    as an alternative to deterministic shortest-path finding.

    The retriever uses weighted random walks where transition probabilities
    are computed via softmax over relation importance weights.
    """

    def __init__(
        self,
        graph_retriever: GraphRetriever,
        kg_config: KGConfig | None = None,
        relation_weights: dict[str, float] | None = None,
        num_walks: int = MC_NUM_WALKS,
        walk_length: int = MC_WALK_LENGTH,
        num_paths: int = MC_NUM_PATHS,
        restart_prob: float = MC_RESTART_PROB,
        temperature: float = MC_TEMPERATURE,
    ):
        """
        Initialize Monte Carlo Retriever.

        Args:
            graph_retriever: Existing GraphRetriever for Neo4j access
            kg_config: KG configuration
            relation_weights: Custom relation type -> importance weight mapping
            num_walks: Number of random walks per query
            walk_length: Maximum steps per walk
            num_paths: Number of top-scored paths to return
            restart_prob: Probability of restarting walk from start node
            temperature: Softmax temperature (higher = more exploration)
        """
        self.graph_retriever = graph_retriever
        self.kg_config = kg_config or graph_retriever.kg_config
        self.relation_weights = relation_weights or DEFAULT_RELATION_WEIGHTS
        self.num_walks = num_walks
        self.walk_length = walk_length
        self.num_paths = num_paths
        self.restart_prob = restart_prob
        self.temperature = temperature

        # In-memory neighbor cache: entity -> list[(neighbor, relation)]
        self._neighbor_cache: dict[str, list[tuple[str, str]]] = {}

    def _get_neighbors_cached(self, entity: str) -> list[tuple[str, str]]:
        """
        Get neighbors of an entity with in-memory caching.

        Uses a Cypher query to retrieve all outgoing neighbors and caches
        the result for subsequent lookups.

        Args:
            entity: Entity name

        Returns:
            List of (neighbor_name, relation_type) tuples
        """
        if entity in self._neighbor_cache:
            return self._neighbor_cache[entity]

        query = """
        MATCH (e:Entity {name: $entity_name})-[r]->(n)
        RETURN n.name AS neighbor, type(r) AS relation
        """

        neighbors = []
        try:
            session = self.graph_retriever._get_session()
            result = session.run(query, entity_name=entity)
            for record in result:
                neighbor_name = record["neighbor"]
                relation_type = record["relation"]
                if neighbor_name:
                    neighbors.append((neighbor_name, relation_type))
        except Exception as e:
            print(f"  [MC] Neighbor query failed for '{entity}': {e}")

        self._neighbor_cache[entity] = neighbors
        return neighbors

    def _compute_transition_probs(self, neighbors: list[tuple[str, str]]) -> list[float]:
        """
        Compute transition probabilities via softmax over relation weights.

        For each neighbor (entity, relation), the unnormalized weight is:
            exp(relation_weight / temperature)

        These are then normalized to sum to 1.

        Args:
            neighbors: List of (neighbor_name, relation_type) tuples

        Returns:
            List of probabilities (same order as neighbors), summing to 1.0
        """
        if not neighbors:
            return []

        # Compute log-weights
        log_weights = []
        for _, relation in neighbors:
            weight = self.relation_weights.get(relation, DEFAULT_UNKNOWN_RELATION_WEIGHT)
            log_weights.append(weight / self.temperature)

        # Log-sum-exp for numerical stability
        max_log_w = max(log_weights)
        exp_weights = [math.exp(lw - max_log_w) for lw in log_weights]
        total = sum(exp_weights)

        if total == 0:
            # Uniform fallback
            n = len(neighbors)
            return [1.0 / n] * n

        return [w / total for w in exp_weights]

    def _random_walk(
        self,
        start_entity: str,
        target_entity: str | None = None,
        walk_length: int | None = None,
    ) -> KGPath | None:
        """
        Perform a single random walk from start_entity.

        The walk terminates when:
        - target_entity is reached
        - walk_length is exceeded
        - a dead-end is reached
        - restart is triggered (walk restarts from start_entity)

        Args:
            start_entity: Entity to start the walk from
            target_entity: Optional target entity (walk succeeds if reached)
            walk_length: Maximum steps per walk (defaults to self.walk_length)

        Returns:
            KGPath if a valid path is found, None otherwise
        """
        if walk_length is None:
            walk_length = self.walk_length

        entities = [start_entity]
        relations = []
        visited = {start_entity}
        current = start_entity

        for _step in range(walk_length):
            # Check if we reached the target
            if target_entity and current == target_entity and len(entities) > 1:
                return KGPath(entities=list(entities), relations=list(relations))

            # Random restart check
            if random.random() < self.restart_prob and len(entities) > 1:
                # Restart: return what we have if we have a path
                if target_entity is None and len(entities) > 1:
                    return KGPath(entities=list(entities), relations=list(relations))
                # For targeted walks, restart means discard and try again
                entities = [start_entity]
                relations = []
                visited = {start_entity}
                current = start_entity
                continue

            # Get neighbors
            neighbors = self._get_neighbors_cached(current)
            if not neighbors:
                break

            # Filter already-visited to avoid cycles
            unvisited = [(n, r) for n, r in neighbors if n not in visited]
            if not unvisited:
                # Allow revisiting if we have a target and no alternatives
                if target_entity:
                    unvisited = neighbors
                else:
                    break

            # Compute transition probabilities
            probs = self._compute_transition_probs(unvisited)

            # Sample next step
            r = random.random()
            cumulative = 0.0
            chosen_idx = len(unvisited) - 1  # fallback to last
            for idx, p in enumerate(probs):
                cumulative += p
                if r <= cumulative:
                    chosen_idx = idx
                    break

            next_entity, relation = unvisited[chosen_idx]
            entities.append(next_entity)
            relations.append(relation)
            visited.add(next_entity)
            current = next_entity

        # Check if we ended at the target
        if target_entity and current == target_entity and len(entities) > 1:
            return KGPath(entities=list(entities), relations=list(relations))

        # For exploration (no target), return whatever path we walked
        if target_entity is None and len(entities) > 1:
            return KGPath(entities=list(entities), relations=list(relations))

        return None

    def _score_path(self, path: KGPath, target_entity: str | None = None) -> float:
        """
        Score a discovered path based on relation weights and path length.

        Score = (mean relation weight) * length_penalty
        where length_penalty = 1 / sqrt(path_length) to prefer shorter paths.

        If target_entity is specified, paths that end at the target get a bonus.

        Args:
            path: The KG path to score
            target_entity: Optional target entity for bonus scoring

        Returns:
            Float score (higher is better)
        """
        if not path.relations:
            return 0.0

        # Mean relation weight
        rel_weights = [
            self.relation_weights.get(r, DEFAULT_UNKNOWN_RELATION_WEIGHT)
            for r in path.relations
        ]
        mean_weight = sum(rel_weights) / len(rel_weights)

        # Length penalty: prefer shorter paths
        length_penalty = 1.0 / math.sqrt(path.path_length)

        score = mean_weight * length_penalty

        # Target bonus
        if target_entity and path.entities[-1] == target_entity:
            score *= 1.5

        return score

    def find_paths_monte_carlo(
        self,
        start: str,
        end: str,
        num_walks: int | None = None,
        walk_length: int | None = None,
        num_paths: int | None = None,
    ) -> list[KGPath]:
        """
        Find paths between two entities using Monte Carlo random walks.

        This is a drop-in replacement for GraphRetriever.find_shortest_paths().
        Performs multiple random walks from start entity, collecting those that
        reach the end entity, then returns the top-scored unique paths.

        Args:
            start: Starting entity name
            end: Ending entity name
            num_walks: Number of random walks (overrides instance default)
            walk_length: Max walk length (overrides instance default)
            num_paths: Number of paths to return (overrides instance default)

        Returns:
            List of KGPath objects, sorted by score (best first)
        """
        num_walks = num_walks or self.num_walks
        walk_length = walk_length or self.walk_length
        num_paths = num_paths or self.num_paths

        scored_paths: dict[str, ScoredPath] = {}

        for _ in range(num_walks):
            path = self._random_walk(start, target_entity=end, walk_length=walk_length)
            if path is None:
                continue

            # Deduplicate by path string representation
            path_key = path.to_string()
            if path_key in scored_paths:
                scored_paths[path_key].visit_count += 1
            else:
                score = self._score_path(path, target_entity=end)
                scored_paths[path_key] = ScoredPath(
                    path=path,
                    score=score,
                    visit_count=1,
                )

        # Sort by score (higher is better), then by visit_count as tiebreaker
        sorted_paths = sorted(
            scored_paths.values(),
            key=lambda sp: (sp.score, sp.visit_count),
            reverse=True,
        )

        return [sp.path for sp in sorted_paths[:num_paths]]

    def explore_entity(
        self,
        entity: str,
        num_walks: int | None = None,
        walk_length: int | None = None,
        num_paths: int | None = None,
    ) -> list[KGPath]:
        """
        Explore the neighborhood of an entity via random walks.

        Unlike find_paths_monte_carlo, this performs untargeted exploration
        to discover diverse paths emanating from the entity.

        Args:
            entity: Entity to explore from
            num_walks: Number of random walks
            walk_length: Max walk length
            num_paths: Number of paths to return

        Returns:
            List of KGPath objects discovered during exploration
        """
        num_walks = num_walks or self.num_walks
        walk_length = walk_length or self.walk_length
        num_paths = num_paths or self.num_paths

        scored_paths: dict[str, ScoredPath] = {}

        for _ in range(num_walks):
            path = self._random_walk(entity, target_entity=None, walk_length=walk_length)
            if path is None:
                continue

            path_key = path.to_string()
            if path_key in scored_paths:
                scored_paths[path_key].visit_count += 1
            else:
                score = self._score_path(path)
                scored_paths[path_key] = ScoredPath(
                    path=path,
                    score=score,
                    visit_count=1,
                )

        sorted_paths = sorted(
            scored_paths.values(),
            key=lambda sp: (sp.score, sp.visit_count),
            reverse=True,
        )

        return [sp.path for sp in sorted_paths[:num_paths]]

    def clear_cache(self):
        """Clear the neighbor cache."""
        self._neighbor_cache.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.clear_cache()


# =============================================================================
# Convenience Function
# =============================================================================

def find_paths_mc(
    start_entity: str,
    end_entity: str,
    num_walks: int = MC_NUM_WALKS,
    walk_length: int = MC_WALK_LENGTH,
    num_paths: int = MC_NUM_PATHS,
) -> list[KGPath]:
    """
    Convenience function for Monte Carlo path finding.

    Args:
        start_entity: Starting entity
        end_entity: Ending entity
        num_walks: Number of random walks
        walk_length: Maximum walk length
        num_paths: Number of paths to return

    Returns:
        List of KGPath objects

    Example:
        >>> paths = find_paths_mc("Alzheimer's disease", "tau")
        >>> for p in paths:
        ...     print(p.to_string())
    """
    with GraphRetriever() as retriever:
        mc = MonteCarloRetriever(
            graph_retriever=retriever,
            num_walks=num_walks,
            walk_length=walk_length,
            num_paths=num_paths,
        )
        return mc.find_paths_monte_carlo(start_entity, end_entity)
