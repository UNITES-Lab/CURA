"""
Knowledge Graph Module for CURA Clinical Orchestrator.

This module provides KG-augmented reasoning capabilities including:
- Entity extraction from clinical questions
- Entity matching with KG entities via embeddings
- Path finding between entities in the KG
- Neighbor retrieval for context expansion
- Knowledge reranking for relevance filtering

Based on DALK (EMNLP 2024) methodology.
"""

from .kg_config import (
    KGType,
    KGConfig,
    KGSelectionMode,
    KG_CONFIGS,
    ACTIVE_KG,
    KG_SELECTION_MODE,
    KG_ENABLED,
    MC_PATH_FINDING_ENABLED as KG_MC_PATH_FINDING_ENABLED,
    BAYESIAN_AGGREGATION_ENABLED,
    get_active_kg_config,
    get_kg_config,
    get_enabled_kgs,
    set_active_kg,
    set_selection_mode,
    is_kg_enabled,
    select_kg,
    auto_select_kg,
    reload_settings,
    get_current_settings,
)

from .entity_extractor import (
    ClinicalEntityExtractor,
    extract_entities,
)

from .entity_matcher import (
    EntityMatcher,
    match_entities,
    clear_embedding_cache,
)

from .graph_retriever import (
    GraphRetriever,
    find_paths,
    get_neighbors,
)

from .knowledge_reranker import (
    KnowledgeReranker,
    rerank_knowledge,
)

from .kg_augmented_qa import (
    KGAugmentedQA,
    answer_with_kg,
)

from .monte_carlo_retriever import (
    MonteCarloRetriever,
    ScoredPath,
    find_paths_mc,
    MC_PATH_FINDING_ENABLED,
    MC_NUM_WALKS,
    MC_WALK_LENGTH,
    MC_NUM_PATHS,
    DEFAULT_RELATION_WEIGHTS,
)

__all__ = [
    # Config
    "KGType",
    "KGConfig",
    "KGSelectionMode",
    "KG_CONFIGS",
    "ACTIVE_KG",
    "KG_SELECTION_MODE",
    "KG_ENABLED",
    "BAYESIAN_AGGREGATION_ENABLED",
    "get_active_kg_config",
    "get_kg_config",
    "get_enabled_kgs",
    "set_active_kg",
    "set_selection_mode",
    "is_kg_enabled",
    "select_kg",
    "auto_select_kg",
    "reload_settings",
    "get_current_settings",
    # Entity Extraction
    "ClinicalEntityExtractor",
    "extract_entities",
    # Entity Matching
    "EntityMatcher",
    "match_entities",
    "clear_embedding_cache",
    # Graph Retrieval
    "GraphRetriever",
    "find_paths",
    "get_neighbors",
    # Knowledge Reranking
    "KnowledgeReranker",
    "rerank_knowledge",
    # KG-Augmented QA
    "KGAugmentedQA",
    "answer_with_kg",
    # Monte Carlo Path Exploration
    "MonteCarloRetriever",
    "ScoredPath",
    "find_paths_mc",
    "MC_PATH_FINDING_ENABLED",
    "MC_NUM_WALKS",
    "MC_WALK_LENGTH",
    "MC_NUM_PATHS",
    "DEFAULT_RELATION_WEIGHTS",
]
