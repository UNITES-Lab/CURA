"""
Knowledge Graph Configuration.

This module manages KG selection (manual or automatic) and provides
configuration for different knowledge graph types.

Configuration can be set via:
1. config/kg_settings.json file (recommended for easy switching)
2. Environment variables
3. Programmatic API (set_active_kg, set_selection_mode)
"""

import os
import json
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


# =============================================================================
# KG Selection Mode
# =============================================================================

class KGSelectionMode(Enum):
    """Knowledge Graph selection mode."""
    MANUAL = "manual"   # Use the KG specified in ACTIVE_KG
    AUTO = "auto"       # Automatically select based on question context


# =============================================================================
# Available Knowledge Graphs
# =============================================================================

class KGType(Enum):
    """Available Knowledge Graph types."""
    AD_KG = "ad_kg"           # Alzheimer's Disease KG (from DALK)
    CLINICAL_KG = "clinical_kg"  # General Clinical KG
    DRUG_KG = "drug_kg"       # Drug-focused KG (DrugBank-based)
    DISEASE_KG = "disease_kg"  # Disease-focused KG
    MEDQA_KG = "medqa_kg"     # MedQA benchmark KG (USMLE-style)
    MEDMCQA_KG = "medmcqa_kg" # MedMCQA benchmark KG (AIIMS/AIIPG)
    MMLU_KG = "mmlu_kg"       # MMLU medical subjects KG
    NONE = "none"             # No KG (disable KG augmentation)


@dataclass
class KGConfig:
    """Configuration for a Knowledge Graph."""
    kg_type: KGType
    name: str
    description: str
    data_path: str
    neo4j_database: str = "neo4j"  # Neo4j database name
    entity_types: list[str] = field(default_factory=list)
    relation_types: list[str] = field(default_factory=list)
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    enabled: bool = True


# =============================================================================
# KG Definitions
# =============================================================================

KG_CONFIGS: dict[KGType, KGConfig] = {
    KGType.AD_KG: KGConfig(
        kg_type=KGType.AD_KG,
        name="Alzheimer's Disease Knowledge Graph",
        description="Knowledge graph for Alzheimer's Disease from DALK (EMNLP 2024). "
                    "Contains genes, compounds, diseases and their relationships "
                    "extracted from AD-related literature.",
        data_path="data/kg/ad_kg",
        neo4j_database="neo4j",  # Community Edition uses default database
        entity_types=["genes", "compounds", "diseases", "anatomies",
                      "cellular_components", "biological_processes"],
        relation_types=["covaries", "interacts", "regulates", "resembles",
                        "downregulates", "upregulates", "associates",
                        "binds", "treats", "palliates"],
        enabled=True,
    ),
    KGType.CLINICAL_KG: KGConfig(
        kg_type=KGType.CLINICAL_KG,
        name="Clinical Knowledge Graph",
        description="General clinical knowledge graph covering diseases, symptoms, "
                    "drugs, procedures, and lab tests. Based on UMLS and clinical guidelines.",
        data_path="data/kg/clinical_kg",
        neo4j_database="clinical_kg",
        entity_types=["Disease", "Symptom", "Drug", "Procedure",
                      "LabTest", "Gene", "Anatomy"],
        relation_types=["has_symptom", "treated_by", "requires_test",
                        "contraindicated_for", "interacts_with",
                        "associated_with", "indicates"],
        enabled=True,
    ),
    KGType.DRUG_KG: KGConfig(
        kg_type=KGType.DRUG_KG,
        name="Drug Knowledge Graph",
        description="Drug-focused knowledge graph based on DrugBank. "
                    "Contains drug-drug interactions, drug-disease relationships, "
                    "and pharmacological information.",
        data_path="data/kg/drug_kg",
        neo4j_database="drug_kg",
        entity_types=["Drug", "Target", "Enzyme", "Transporter",
                      "Disease", "Pathway"],
        relation_types=["targets", "inhibits", "induces", "interacts_with",
                        "metabolized_by", "treats", "contraindicated"],
        enabled=False,  # Disabled by default - needs DrugBank data
    ),
    KGType.DISEASE_KG: KGConfig(
        kg_type=KGType.DISEASE_KG,
        name="Disease Knowledge Graph",
        description="Disease-focused knowledge graph covering disease ontology, "
                    "phenotypes, and genetic associations.",
        data_path="data/kg/disease_kg",
        neo4j_database="disease_kg",
        entity_types=["Disease", "Phenotype", "Gene", "Variant", "Pathway"],
        relation_types=["subtype_of", "has_phenotype", "associated_gene",
                        "caused_by", "affects_pathway"],
        enabled=False,  # Disabled by default - needs setup
    ),
    KGType.MEDQA_KG: KGConfig(
        kg_type=KGType.MEDQA_KG,
        name="MedQA Knowledge Graph",
        description="Knowledge graph built from MedQA USMLE-style medical QA training data. "
                    "Contains clinical knowledge extracted from 10,000 USMLE questions.",
        data_path="data/kg/medqa_kg",
        neo4j_database="neo4j",  # Community edition uses default database
        entity_types=["Disease", "Symptom", "Drug", "Treatment", "Anatomy",
                      "Procedure", "LabTest", "Pathology"],
        relation_types=["causes", "treats", "diagnoses", "indicates", "associated_with",
                        "contraindicated", "symptoms_of", "located_in"],
        enabled=True,  # KG built with 64,531 triples from 10,000 examples
    ),
    KGType.MEDMCQA_KG: KGConfig(
        kg_type=KGType.MEDMCQA_KG,
        name="MedMCQA Knowledge Graph",
        description="Knowledge graph built from MedMCQA (AIIMS/AIIPG entrance exam) training data. "
                    "Contains medical knowledge from 10,000 exam questions.",
        data_path="data/kg/medmcqa_kg",
        neo4j_database="neo4j",  # Community edition uses default database
        entity_types=["Disease", "Symptom", "Drug", "Treatment", "Anatomy",
                      "Procedure", "LabTest", "Biochemistry"],
        relation_types=["causes", "treats", "diagnoses", "indicates", "associated_with",
                        "mechanism", "symptoms_of", "produced_by"],
        enabled=True,  # KG built with 53,838 triples from 10,000 examples
    ),
    KGType.MMLU_KG: KGConfig(
        kg_type=KGType.MMLU_KG,
        name="MMLU Medical Knowledge Graph",
        description="Knowledge graph built from MMLU medical subjects (anatomy, clinical knowledge, "
                    "medical genetics, etc.) training data. Contains broad medical knowledge.",
        data_path="data/kg/mmlu_kg",
        neo4j_database="neo4j",  # Community edition uses default database
        entity_types=["Disease", "Anatomy", "Gene", "Protein", "Drug",
                      "Physiology", "Pathology", "Procedure"],
        relation_types=["part_of", "function_of", "causes", "treats", "encodes",
                        "regulates", "associated_with", "inhibits"],
        enabled=True,  # KG built with 9,956 triples from MMLU medical subjects
    ),
    KGType.NONE: KGConfig(
        kg_type=KGType.NONE,
        name="No Knowledge Graph",
        description="Disable KG augmentation. Use only LLM without KG context.",
        data_path="",
        neo4j_database="",
        entity_types=[],
        relation_types=[],
        enabled=True,
    ),
}


# =============================================================================
# JSON Config File Loading
# =============================================================================

def _load_kg_settings_from_json() -> dict:
    """
    Load KG settings from config/kg_settings.json file.

    Returns:
        dict with settings, or empty dict if file not found
    """
    # Look for config file in several locations
    search_paths = [
        Path(__file__).parent.parent.parent / "config" / "kg_settings.json",  # cura/../config
        Path.cwd() / "config" / "kg_settings.json",  # current working dir
        Path.cwd() / "CURA" / "config" / "kg_settings.json",  # from parent
    ]

    for config_path in search_paths:
        if config_path.exists():
            try:
                with open(config_path, "r") as f:
                    settings = json.load(f)
                print(f"[KG Config] Loaded settings from {config_path}")
                return settings
            except Exception as e:
                print(f"[KG Config] Error loading {config_path}: {e}")

    return {}


def _get_setting(json_settings: dict, key: str, env_var: str, default: str) -> str:
    """Get setting with priority: env var > json > default."""
    env_value = os.getenv(env_var)
    if env_value is not None:
        return env_value
    return json_settings.get(key, default)


# Load JSON settings at module import
_JSON_SETTINGS = _load_kg_settings_from_json()

# =============================================================================
# Active Configuration
# =============================================================================

# KG Selection Mode: "manual" or "auto"
# Set to "manual" to use ACTIVE_KG, or "auto" to auto-select based on context
KG_SELECTION_MODE: KGSelectionMode = KGSelectionMode(
    _get_setting(_JSON_SETTINGS, "selection_mode", "KG_SELECTION_MODE", "manual")
)

# Active KG when in manual mode
# Options: "ad_kg", "clinical_kg", "drug_kg", "disease_kg", "none"
ACTIVE_KG: KGType = KGType(
    _get_setting(_JSON_SETTINGS, "active_kg", "ACTIVE_KG", "ad_kg")
)

# KG Feature Flags
KG_ENABLED: bool = os.getenv("KG_ENABLED", "true").lower() == "true"
KG_ENTITY_EXTRACTION_ENABLED: bool = os.getenv("KG_ENTITY_EXTRACTION_ENABLED", "true").lower() == "true"
KG_PATH_FINDING_ENABLED: bool = os.getenv("KG_PATH_FINDING_ENABLED", "true").lower() == "true"
KG_NEIGHBOR_RETRIEVAL_ENABLED: bool = os.getenv("KG_NEIGHBOR_RETRIEVAL_ENABLED", "true").lower() == "true"
KG_RERANKING_ENABLED: bool = os.getenv("KG_RERANKING_ENABLED", "true").lower() == "true"

# Monte Carlo Path Finding (alternative to shortest-path)
MC_PATH_FINDING_ENABLED: bool = os.getenv("MC_PATH_FINDING_ENABLED", "false").lower() == "true"

# Bayesian Belief Aggregation for Expert Panel (calibrated uncertainty)
BAYESIAN_AGGREGATION_ENABLED: bool = os.getenv("BAYESIAN_AGGREGATION_ENABLED", "false").lower() == "true"

# KG Parameters (with JSON config support)
_settings = _JSON_SETTINGS.get("settings", {})
KG_MAX_HOPS: int = int(os.getenv("KG_MAX_HOPS", str(_settings.get("max_hops", 5))))
KG_TOP_K_PATHS: int = int(os.getenv("KG_TOP_K_PATHS", str(_settings.get("top_k_paths", 10))))
KG_TOP_K_NEIGHBORS: int = int(os.getenv("KG_TOP_K_NEIGHBORS", str(_settings.get("top_k_neighbors", 20))))
KG_TOP_K_RERANK: int = int(os.getenv("KG_TOP_K_RERANK", str(_settings.get("rerank_top_k", 5))))

# Neo4j Connection (shared across all KGs)
NEO4J_URI: str = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USERNAME: str = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD: str = os.getenv("NEO4J_PASSWORD", "password")


# =============================================================================
# Helper Functions
# =============================================================================

def get_active_kg_config() -> KGConfig:
    """Get the configuration for the currently active KG."""
    return KG_CONFIGS[ACTIVE_KG]


def get_kg_config(kg_type: KGType) -> KGConfig:
    """Get configuration for a specific KG type."""
    return KG_CONFIGS[kg_type]


def get_enabled_kgs() -> list[KGConfig]:
    """Get all enabled KG configurations."""
    return [cfg for cfg in KG_CONFIGS.values() if cfg.enabled and cfg.kg_type != KGType.NONE]


def set_active_kg(kg_type: KGType) -> None:
    """Set the active KG (programmatic override)."""
    global ACTIVE_KG
    ACTIVE_KG = kg_type


def set_selection_mode(mode: KGSelectionMode) -> None:
    """Set the KG selection mode (programmatic override)."""
    global KG_SELECTION_MODE
    KG_SELECTION_MODE = mode


def is_kg_enabled() -> bool:
    """Check if KG augmentation is enabled."""
    return KG_ENABLED and ACTIVE_KG != KGType.NONE


def reload_settings() -> None:
    """
    Reload settings from config/kg_settings.json file.

    Call this function after editing kg_settings.json to apply changes
    without restarting the application.
    """
    global _JSON_SETTINGS, KG_SELECTION_MODE, ACTIVE_KG
    global KG_MAX_HOPS, KG_TOP_K_PATHS, KG_TOP_K_NEIGHBORS, KG_TOP_K_RERANK

    _JSON_SETTINGS = _load_kg_settings_from_json()

    KG_SELECTION_MODE = KGSelectionMode(
        _get_setting(_JSON_SETTINGS, "selection_mode", "KG_SELECTION_MODE", "manual")
    )
    ACTIVE_KG = KGType(
        _get_setting(_JSON_SETTINGS, "active_kg", "ACTIVE_KG", "ad_kg")
    )

    _settings = _JSON_SETTINGS.get("settings", {})
    KG_MAX_HOPS = int(os.getenv("KG_MAX_HOPS", str(_settings.get("max_hops", 5))))
    KG_TOP_K_PATHS = int(os.getenv("KG_TOP_K_PATHS", str(_settings.get("top_k_paths", 10))))
    KG_TOP_K_NEIGHBORS = int(os.getenv("KG_TOP_K_NEIGHBORS", str(_settings.get("top_k_neighbors", 20))))
    KG_TOP_K_RERANK = int(os.getenv("KG_TOP_K_RERANK", str(_settings.get("rerank_top_k", 5))))

    print(f"[KG Config] Reloaded: mode={KG_SELECTION_MODE.value}, active_kg={ACTIVE_KG.value}")


def get_current_settings() -> dict:
    """
    Get the current KG settings as a dictionary.

    Useful for debugging or displaying current configuration.
    """
    return {
        "selection_mode": KG_SELECTION_MODE.value,
        "active_kg": ACTIVE_KG.value,
        "kg_enabled": is_kg_enabled(),
        "settings": {
            "max_hops": KG_MAX_HOPS,
            "top_k_paths": KG_TOP_K_PATHS,
            "top_k_neighbors": KG_TOP_K_NEIGHBORS,
            "rerank_top_k": KG_TOP_K_RERANK,
        }
    }


# =============================================================================
# Auto-selection Logic
# =============================================================================

# Keywords for automatic KG selection
KG_SELECTION_KEYWORDS: dict[KGType, list[str]] = {
    KGType.AD_KG: [
        "alzheimer", "dementia", "amyloid", "tau", "cognitive decline",
        "memory loss", "neurodegeneration", "beta-amyloid", "aβ", "apoe",
        "mild cognitive impairment", "mci", "brain atrophy"
    ],
    KGType.CLINICAL_KG: [
        "diagnosis", "treatment", "symptom", "patient", "clinical",
        "therapy", "prognosis", "medication", "procedure", "lab test"
    ],
    KGType.DRUG_KG: [
        "drug interaction", "medication", "pharmaceutical", "dosing",
        "pharmacokinetics", "adverse effect", "contraindication",
        "drug-drug", "prescription"
    ],
    KGType.DISEASE_KG: [
        "genetic", "mutation", "variant", "phenotype", "hereditary",
        "inherited", "gene expression", "pathway", "genomic"
    ],
    KGType.MEDQA_KG: [
        "usmle", "step 1", "step 2", "board exam", "clinical vignette",
        "differential diagnosis", "workup", "management"
    ],
    KGType.MEDMCQA_KG: [
        "aiims", "neet", "entrance exam", "medical college",
        "basic science", "preclinical"
    ],
    KGType.MMLU_KG: [
        "anatomy", "physiology", "biochemistry", "medical genetics",
        "clinical knowledge", "college biology", "professional medicine"
    ],
}


def auto_select_kg(question: str) -> KGType:
    """
    Automatically select the most appropriate KG based on the question.

    Args:
        question: The clinical question

    Returns:
        The most appropriate KGType
    """
    question_lower = question.lower()

    # Count keyword matches for each KG
    scores: dict[KGType, int] = {kg: 0 for kg in KGType if kg != KGType.NONE}

    for kg_type, keywords in KG_SELECTION_KEYWORDS.items():
        config = KG_CONFIGS[kg_type]
        if not config.enabled:
            continue
        for keyword in keywords:
            if keyword in question_lower:
                scores[kg_type] += 1

    # Get KG with highest score
    best_kg = max(scores.items(), key=lambda x: x[1])

    # If no matches, default to clinical KG (most general)
    if best_kg[1] == 0:
        if KG_CONFIGS[KGType.CLINICAL_KG].enabled:
            return KGType.CLINICAL_KG
        elif KG_CONFIGS[KGType.AD_KG].enabled:
            return KGType.AD_KG
        else:
            return KGType.NONE

    return best_kg[0]


def select_kg(question: str) -> KGConfig:
    """
    Select the appropriate KG based on current mode and question.

    Args:
        question: The clinical question

    Returns:
        The selected KGConfig
    """
    if KG_SELECTION_MODE == KGSelectionMode.MANUAL:
        return get_active_kg_config()
    else:
        selected_type = auto_select_kg(question)
        return get_kg_config(selected_type)
