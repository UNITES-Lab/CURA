"""Data classes for AgentClinic interactive evaluation policy, actions, and results."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ActionType(str, Enum):
    """Types of actions the doctor agent can take each turn."""

    ASK_PATIENT = "ask_patient"
    REQUEST_TEST = "request_test"
    REQUEST_IMAGE = "request_image"
    DIAGNOSE = "diagnose"


@dataclass
class DoctorAction:
    """Parsed doctor turn output."""

    action: ActionType
    content: str
    confidence: float = 0.0
    posterior: dict[str, float] = field(default_factory=dict)
    raw_json: str = ""
    json_repaired: bool = False  # True if required repair prompt
    # One of "direct", "repaired", "fallback" -- tracks how the JSON was parsed.
    json_parse_method: str = "direct"


@dataclass
class TurnLog:
    """Single turn in the interaction."""

    turn_index: int
    role: str  # "doctor", "patient", "measurement"
    content: str
    action: DoctorAction | None = None  # Only for doctor turns
    usage_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass
class InteractionPolicy:
    """Configuration for doctor-patient interaction."""

    max_turns: int = 10
    commit_pmax: float = 0.85  # commit if p_max >= this
    commit_entropy: float = 0.3  # commit if entropy_norm <= this
    use_expert_panel: bool = False
    num_panel_experts: int = 2


@dataclass
class InteractionResult:
    """Result of a single interactive scenario."""

    scenario_id: int | str
    dataset: str
    gold_diagnosis: str
    predicted_diagnosis: str
    exact_match: bool  # PRIMARY metric
    llm_soft_match: bool | None = None  # AUXILIARY only
    num_turns: int = 0
    turn_log: list[TurnLog] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    latency_seconds: float = 0.0
    commit_reason: str = ""  # "confidence_threshold" | "max_turns" | "explicit_diagnose"
    policy: dict[str, Any] = field(default_factory=dict)
