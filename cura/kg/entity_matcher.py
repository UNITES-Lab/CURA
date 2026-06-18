"""
Entity Matcher.

Matches extracted entities to knowledge graph entities using embeddings.
Based on DALK methodology for entity matching.
"""

import os
import pickle
from dataclasses import dataclass
from typing import Optional
from pathlib import Path
import threading

import numpy as np

from .kg_config import get_active_kg_config, KGConfig, KGType
from .entity_extractor import ExtractedEntity


# =============================================================================
# Match Result Data Structure
# =============================================================================

@dataclass
class EntityMatch:
    """Represents a matched entity in the KG."""
    query_entity: str       # Original extracted entity
    matched_entity: str     # Matched KG entity
    similarity_score: float # Cosine similarity score
    entity_id: str = ""     # KG entity ID (if available)


# =============================================================================
# Embedding Cache (Singleton Pattern)
# =============================================================================

class _EmbeddingCache:
    """Thread-safe cache for entity embeddings to avoid reloading."""

    _instance = None
    _lock = threading.Lock()

    def __new__(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._cache = {}
                    cls._instance._cache_lock = threading.Lock()
        return cls._instance

    def get(self, path: str) -> dict | None:
        """Get cached embeddings for a path."""
        with self._cache_lock:
            return self._cache.get(path)

    def set(self, path: str, embeddings: dict) -> None:
        """Cache embeddings for a path."""
        with self._cache_lock:
            self._cache[path] = embeddings

    def clear(self) -> None:
        """Clear all cached embeddings."""
        with self._cache_lock:
            self._cache.clear()

    def has(self, path: str) -> bool:
        """Check if embeddings are cached for a path."""
        with self._cache_lock:
            return path in self._cache


# Global embedding cache instance
_embedding_cache = _EmbeddingCache()


def clear_embedding_cache():
    """Clear the global embedding cache."""
    _embedding_cache.clear()


# =============================================================================
# Entity Matcher
# =============================================================================

class EntityMatcher:
    """
    Matches extracted entities to KG entities using embeddings.

    Uses sentence-transformers to encode entities and find the most
    similar entities in the knowledge graph via cosine similarity.
    """

    def __init__(
        self,
        kg_config: KGConfig | None = None,
        embedding_model: str | None = None,
        entity_embeddings_path: str | None = None,
    ):
        """
        Initialize the entity matcher.

        Args:
            kg_config: KG configuration
            embedding_model: Model for encoding entities
            entity_embeddings_path: Path to pre-computed entity embeddings
        """
        self.kg_config = kg_config or get_active_kg_config()
        self.embedding_model_name = embedding_model or self.kg_config.embedding_model

        # Entity embeddings
        self.entity_embeddings: dict | None = None
        self.embedding_model = None

        # Load embeddings if path provided
        if entity_embeddings_path:
            self.load_embeddings(entity_embeddings_path)
        else:
            # Try default path
            default_path = self._get_default_embeddings_path()
            if default_path.exists():
                self.load_embeddings(str(default_path))

    def _get_default_embeddings_path(self) -> Path:
        """Get the default path for entity embeddings."""
        base_path = Path(__file__).parent.parent.parent / "data" / "kg"
        kg_name = self.kg_config.kg_type.value
        return base_path / kg_name / "entity_embeddings.pkl"

    def load_embeddings(self, path: str) -> bool:
        """
        Load pre-computed entity embeddings.

        Uses a global cache to avoid reloading embeddings multiple times.
        Thread-safe with double-checked locking.

        Args:
            path: Path to the embeddings pickle file

        Returns:
            True if loaded successfully
        """
        # Check cache first (fast path)
        cached = _embedding_cache.get(path)
        if cached is not None:
            self.entity_embeddings = cached
            return True

        # Acquire lock and double-check (thread-safe)
        with _embedding_cache._cache_lock:
            # Check again in case another thread loaded while we waited
            cached = _embedding_cache._cache.get(path)
            if cached is not None:
                self.entity_embeddings = cached
                return True

            # Load from file (inside lock)
            try:
                with open(path, "rb") as f:
                    embeddings = pickle.load(f)

                # Cache for future use
                _embedding_cache._cache[path] = embeddings
                self.entity_embeddings = embeddings

                print(f"Loaded entity embeddings from {path}")
                print(f"  - Entities: {len(self.entity_embeddings.get('entities', []))}")
                return True
            except Exception as e:
                print(f"Failed to load embeddings: {e}")
                return False

    # Thread-safe global model cache to prevent concurrent SentenceTransformer
    # loading, which causes "Cannot copy out of meta tensor" errors due to
    # transformers' thread-unsafe init_empty_weights() context manager.
    _model_cache: dict = {}
    _model_lock = threading.Lock()

    def _get_embedding_model(self):
        """Lazy load the embedding model with thread-safe caching."""
        if self.embedding_model is None:
            with EntityMatcher._model_lock:
                # Double-check after acquiring lock
                if self.embedding_model_name not in EntityMatcher._model_cache:
                    try:
                        from sentence_transformers import SentenceTransformer
                        EntityMatcher._model_cache[self.embedding_model_name] = SentenceTransformer(self.embedding_model_name)
                    except ImportError:
                        raise ImportError(
                            "sentence-transformers is required. "
                            "Install with: pip install sentence-transformers"
                        )
                self.embedding_model = EntityMatcher._model_cache[self.embedding_model_name]
        return self.embedding_model

    def encode_entities(self, entities: list[str]) -> np.ndarray:
        """
        Encode entities to embeddings.

        Args:
            entities: List of entity names

        Returns:
            Numpy array of embeddings
        """
        model = self._get_embedding_model()
        embeddings = model.encode(
            entities,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return embeddings

    def _cosine_similarity(self, query_emb: np.ndarray, entity_embs: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and entity embeddings.

        Args:
            query_emb: Query embedding (1D array)
            entity_embs: Entity embeddings (2D array)

        Returns:
            Similarity scores
        """
        # Normalize
        query_norm = query_emb / np.linalg.norm(query_emb)
        entity_norms = entity_embs / np.linalg.norm(entity_embs, axis=1, keepdims=True)

        # Dot product
        similarities = np.dot(entity_norms, query_norm)
        return similarities

    def match(
        self,
        entities: list[ExtractedEntity] | list[str],
        top_k: int = 1,
        threshold: float = 0.0,
    ) -> list[EntityMatch]:
        """
        Match extracted entities to KG entities.

        Args:
            entities: List of extracted entities or entity names
            top_k: Number of top matches to return per entity
            threshold: Minimum similarity threshold

        Returns:
            List of entity matches
        """
        if not self.entity_embeddings:
            print("Warning: No entity embeddings loaded. Returning empty matches.")
            return []

        # Convert to strings if needed
        entity_names = []
        for e in entities:
            if isinstance(e, ExtractedEntity):
                entity_names.append(e.name)
            else:
                entity_names.append(e)

        if not entity_names:
            return []

        # Get entity embeddings from KG
        kg_entities = self.entity_embeddings.get("entities", [])
        kg_embeddings = np.array(self.entity_embeddings.get("embeddings", []))

        if len(kg_entities) == 0 or len(kg_embeddings) == 0:
            print("Warning: Empty KG entity embeddings.")
            return []

        # Encode query entities
        query_embeddings = self.encode_entities(entity_names)

        # Find matches
        matches = []

        for i, (query_name, query_emb) in enumerate(zip(entity_names, query_embeddings)):
            matched_kg_entities = set()  # Avoid duplicate matches per query entity
            # Compute similarities
            similarities = self._cosine_similarity(query_emb, kg_embeddings)

            # Get top-k indices
            top_indices = np.argsort(similarities)[::-1]

            count = 0
            for idx in top_indices:
                if count >= top_k:
                    break

                score = similarities[idx]
                if score < threshold:
                    break

                kg_entity = kg_entities[idx]

                # Skip if already matched (to avoid duplicates)
                if kg_entity in matched_kg_entities:
                    continue

                match = EntityMatch(
                    query_entity=query_name,
                    matched_entity=kg_entity,
                    similarity_score=float(score),
                )
                matches.append(match)
                matched_kg_entities.add(kg_entity)
                count += 1

        return matches

    async def match_async(
        self,
        entities: list[ExtractedEntity] | list[str],
        top_k: int = 1,
        threshold: float = 0.0,
    ) -> list[EntityMatch]:
        """Async version of match."""
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, self.match, entities, top_k, threshold
        )


# =============================================================================
# Convenience Function
# =============================================================================

def match_entities(
    entities: list[ExtractedEntity] | list[str],
    top_k: int = 1,
    threshold: float = 0.0,
    kg_type: KGType | None = None,
) -> list[EntityMatch]:
    """
    Convenience function to match entities.

    Args:
        entities: List of entities to match
        top_k: Number of top matches per entity
        threshold: Minimum similarity threshold
        kg_type: Specific KG type to use

    Returns:
        List of entity matches

    Example:
        >>> matches = match_entities(["hypertension", "diabetes"])
        >>> for m in matches:
        ...     print(f"{m.query_entity} -> {m.matched_entity} ({m.similarity_score:.2f})")
    """
    from .kg_config import get_kg_config

    if kg_type:
        kg_config = get_kg_config(kg_type)
    else:
        kg_config = None

    matcher = EntityMatcher(kg_config=kg_config)
    return matcher.match(entities, top_k=top_k, threshold=threshold)


# =============================================================================
# Testing
# =============================================================================

if __name__ == "__main__":
    print("=" * 60)
    print("Entity Matcher Test")
    print("=" * 60)

    # Test without embeddings (will show warning)
    matcher = EntityMatcher()

    test_entities = ["Alzheimer's disease", "amyloid beta", "tau protein"]
    print(f"\nTest entities: {test_entities}")

    matches = matcher.match(test_entities)
    if matches:
        for m in matches:
            print(f"  {m.query_entity} -> {m.matched_entity} ({m.similarity_score:.3f})")
    else:
        print("  No matches (embeddings not loaded)")
