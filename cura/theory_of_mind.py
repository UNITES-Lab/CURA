"""
Theory of Mind (ToM) Module for CURA.

Implements dual-level Theory of Mind for clinical multi-agent systems:
1. User-Directed ToM: Infers user expertise, intent, and knowledge gaps
2. Inter-Agent ToM: Enables perspective-aware deliberation among experts

Both levels can be independently enabled/disabled via configuration.

References:
    - Rabinowitz et al. "Machine Theory of Mind" (2018)
    - Cross et al. "Hypothetical Minds" (2024)
    - Riemer et al. "Position: ToM Benchmarks are Broken" (ICML 2025)
    - Zhou et al. "TOM-SWE" (2025)
"""

import os
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models.chat_models import BaseChatModel

from cura.llm import get_llm


# =============================================================================
# Configuration
# =============================================================================

TOM_ENABLED: bool = os.getenv("TOM_ENABLED", "false").lower() == "true"
TOM_USER_ENABLED: bool = os.getenv("TOM_USER_ENABLED", "true").lower() == "true"
TOM_INTERAGENT_ENABLED: bool = os.getenv("TOM_INTERAGENT_ENABLED", "true").lower() == "true"
TOM_RECONCILIATION_ENABLED: bool = os.getenv("TOM_RECONCILIATION_ENABLED", "true").lower() == "true"
TOM_RECONCILIATION_THRESHOLD: float = float(os.getenv("TOM_RECONCILIATION_THRESHOLD", "0.4"))


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class UserMentalState:
    """Inferred mental state of the user."""
    expertise_level: str = "unknown"        # novice / intermediate / expert
    inferred_intent: str = ""               # what the user really wants to know
    knowledge_gaps: list[str] = field(default_factory=list)  # what the user might not know
    implicit_assumptions: list[str] = field(default_factory=list)
    recommended_depth: str = "standard"     # brief / standard / detailed
    raw_inference: str = ""                 # full LLM output for debugging


@dataclass
class ReconciliationResult:
    """Result of perspective reconciliation between disagreeing experts."""
    triggered: bool = False
    disagreeing_pairs: list[dict] = field(default_factory=list)
    updated_opinions: list[dict] = field(default_factory=list)
    pre_uncertainty: float = 0.0
    post_uncertainty: float = 0.0
    uncertainty_reduction: float = 0.0


# =============================================================================
# User-Directed Theory of Mind
# =============================================================================

USER_TOM_PROMPT = """You are a clinical communication analyst. Given a user's message and their stated role, infer their mental state to help the system provide the most useful response.

User Role: {user_role}
User Profile Context: {profile_context}
User Message: {user_message}

Analyze and respond in EXACTLY this format (one line per field):
EXPERTISE: <novice|intermediate|expert>
INTENT: <one sentence describing what the user truly wants to know>
KNOWLEDGE_GAPS: <comma-separated list of concepts the user might need explained, or NONE>
ASSUMPTIONS: <comma-separated list of implicit assumptions in the query, or NONE>
DEPTH: <brief|standard|detailed>"""


class UserToM:
    """
    User-Directed Theory of Mind.

    Infers the user's expertise level, true intent, knowledge gaps,
    and implicit assumptions from their query and profile.
    """

    def __init__(self, llm: BaseChatModel | None = None, model: str | None = None):
        if llm is not None:
            self.llm = llm
        else:
            model = model or os.getenv("CURA_LLM", "azure-gpt-4.1")
            self.llm = get_llm(model=model, temperature=0)

    def infer(
        self,
        user_message: str,
        user_role: str = "physician",
        profile_context: str = "",
    ) -> UserMentalState:
        """
        Infer the user's mental state from their message.

        Args:
            user_message: The user's query
            user_role: Stated role (physician, student, researcher, etc.)
            profile_context: Historical profile summary

        Returns:
            UserMentalState with inferred fields
        """
        prompt = USER_TOM_PROMPT.format(
            user_role=user_role,
            profile_context=profile_context or "No prior context",
            user_message=user_message,
        )

        try:
            response = self.llm.invoke([
                SystemMessage(content="You are concise and precise. Follow the output format exactly."),
                HumanMessage(content=prompt),
            ])
            return self._parse_response(response.content)
        except Exception as e:
            # Graceful fallback: return defaults
            return UserMentalState(
                expertise_level="intermediate",
                inferred_intent=user_message[:200],
                recommended_depth="standard",
                raw_inference=f"Error: {e}",
            )

    def _parse_response(self, text: str) -> UserMentalState:
        """Parse structured LLM response into UserMentalState."""
        state = UserMentalState(raw_inference=text)

        for line in text.strip().split("\n"):
            line = line.strip()
            if line.upper().startswith("EXPERTISE:"):
                val = line.split(":", 1)[1].strip().lower()
                if val in ("novice", "intermediate", "expert"):
                    state.expertise_level = val
            elif line.upper().startswith("INTENT:"):
                state.inferred_intent = line.split(":", 1)[1].strip()
            elif line.upper().startswith("KNOWLEDGE_GAPS:"):
                val = line.split(":", 1)[1].strip()
                if val.upper() != "NONE":
                    state.knowledge_gaps = [g.strip() for g in val.split(",") if g.strip()]
            elif line.upper().startswith("ASSUMPTIONS:"):
                val = line.split(":", 1)[1].strip()
                if val.upper() != "NONE":
                    state.implicit_assumptions = [a.strip() for a in val.split(",") if a.strip()]
            elif line.upper().startswith("DEPTH:"):
                val = line.split(":", 1)[1].strip().lower()
                if val in ("brief", "standard", "detailed"):
                    state.recommended_depth = val

        return state

    def format_context_for_experts(self, state: UserMentalState, task_type: str = "mcq") -> str:
        """
        Format user mental state as context string for the expert panel.

        For MCQ tasks, returns empty string — the inferred intent is typically
        a generic restatement of the question that adds noise without insight.
        For open-ended clinical questions, returns the core question focus.

        Args:
            state: Inferred user mental state
            task_type: "mcq" for multiple-choice, "open" for open-ended

        Returns:
            Formatted context string to prepend to expert prompts
        """
        parts = []
        if state.inferred_intent:
            parts.append(f"- Core question focus: {state.inferred_intent}")
        if state.knowledge_gaps:
            parts.append(f"- Key concepts to address: {', '.join(state.knowledge_gaps)}")
        if state.implicit_assumptions:
            parts.append(f"- Implicit assumptions: {', '.join(state.implicit_assumptions)}")
        if parts:
            return "[Question Analysis]\n" + "\n".join(parts)
        return ""

    def select_experts(self, question: str, num_experts: int = 2) -> list[str]:
        """Select the most relevant expert personas for a given medical question.

        Uses a lightweight keyword/domain analysis to match the question to the
        expert personas whose epistemic domains best fit the question topic.
        Falls back to default experts (Doctor, Professor) when no strong match.

        Args:
            question: The medical question text
            num_experts: Number of experts to select (default: 2)

        Returns:
            List of expert persona names (e.g., ["Pharmacologist", "Doctor"])
        """
        q_lower = question.lower()

        # Domain keyword → expert persona mapping (ordered by specificity)
        domain_keywords: dict[str, list[str]] = {
            "Pharmacologist": [
                "drug", "medication", "pharmacol", "dose", "dosing", "adverse effect",
                "side effect", "toxicity", "antidote", "receptor", "agonist", "antagonist",
                "inhibitor", "antibiotic", "analgesic", "mechanism of action",
                "pharmacokinetic", "pharmacodynamic", "half-life", "bioavailability",
                "contraindication", "interaction",
            ],
            "Diagnostician": [
                "diagnosis", "diagnostic", "biopsy", "pathology", "histolog",
                "microscop", "stain", "culture", "sensitivity", "specificity",
                "positive predictive", "negative predictive", "screening",
                "gold standard", "marker", "biomarker", "lab finding",
            ],
            "Internist": [
                "differential", "comorbid", "systemic", "multiorgan",
                "autoimmune", "metabolic syndrome", "electrolyte",
                "acid-base", "fluid", "chronic disease",
            ],
            "Interventionalist": [
                "surgery", "surgical", "procedure", "operation", "incision",
                "resection", "excision", "anastomosis", "graft", "catheter",
                "endoscop", "laparoscop", "intervention",
            ],
            "Safety Officer": [
                "contraindicated", "black box", "safety", "guideline compliance",
                "adverse event", "monitoring", "surveillance",
            ],
        }

        # Score each specialist by keyword hits
        scores: dict[str, int] = {}
        for expert_name, keywords in domain_keywords.items():
            score = sum(1 for kw in keywords if kw in q_lower)
            if score > 0:
                scores[expert_name] = score

        # Sort by score descending, take top N
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

        selected = []
        for name, _score in ranked:
            if len(selected) >= num_experts:
                break
            selected.append(name)

        # Fill remaining slots with defaults (Doctor first, then Professor)
        defaults = ["Doctor", "Professor"]
        for d in defaults:
            if len(selected) >= num_experts:
                break
            if d not in selected:
                selected.append(d)

        return selected[:num_experts]


# =============================================================================
# Inter-Agent Theory of Mind: Perspective-Aware Prompt Augmentation
# =============================================================================

# Additional guidelines injected into each expert's system prompt
PERSPECTIVE_AWARE_GUIDELINES = ""

# Epistemic domain definitions for each expert persona
EPISTEMIC_PROFILES: dict[str, dict[str, str]] = {
    "Doctor": {
        "epistemic_domain": "bedside clinical judgment, treatment feasibility, patient management priorities",
        "epistemic_boundary": "molecular mechanisms, advanced pharmacokinetics, rare disease genetics",
    },
    "Professor": {
        "epistemic_domain": "latest research evidence, clinical trial data, guideline recommendations, pathophysiology",
        "epistemic_boundary": "real-world treatment logistics, cost-effectiveness, patient compliance factors",
    },
    "Internist": {
        "epistemic_domain": "differential diagnosis, systemic disease interactions, comorbidity management",
        "epistemic_boundary": "surgical interventions, advanced imaging interpretation, specialized procedures",
    },
    "Pharmacologist": {
        "epistemic_domain": "drug interactions, pharmacokinetics/pharmacodynamics, dosing optimization, adverse effects",
        "epistemic_boundary": "surgical considerations, imaging interpretation, disease prognosis",
    },
    "Diagnostician": {
        "epistemic_domain": "rare diseases, atypical presentations, diagnostic test interpretation, biomarkers",
        "epistemic_boundary": "treatment protocols, drug therapy, interventional procedures",
    },
    "Interventionalist": {
        "epistemic_domain": "procedural interventions, imaging-guided procedures, risk-benefit of invasive approaches",
        "epistemic_boundary": "chronic disease management, pharmacotherapy optimization, molecular diagnostics",
    },
    "Safety Officer": {
        "epistemic_domain": "contraindications, safety protocols, guideline compliance, adverse event prevention",
        "epistemic_boundary": "cutting-edge research, experimental therapies, nuanced clinical judgment",
    },
}


def get_epistemic_profile(expert_name: str) -> dict[str, str]:
    """Get the epistemic profile for an expert persona."""
    return EPISTEMIC_PROFILES.get(expert_name, {
        "epistemic_domain": "general medical knowledge",
        "epistemic_boundary": "specialized domain expertise outside their focus",
    })


def build_perspective_aware_system_prompt(
    base_prompt: str,
    expert_name: str,
) -> str:
    """
    Augment an expert's system prompt with perspective-aware guidelines.

    Adds a perspective-taking instruction that helps the 2nd+ expert
    critically evaluate the previous expert's reasoning by modeling
    their likely reasoning style and identifying potential gaps.

    Args:
        base_prompt: The original system prompt from _create_expert_system_prompt()
        expert_name: Name of the expert persona

    Returns:
        Augmented system prompt with ToM guidelines
    """
    # Pure informational ToM: provide each expert with their epistemic profile
    # (strengths AND limitations) so they can self-calibrate when reasoning.
    # No action instructions — just awareness of their own perspective.
    # This is genuine Theory of Mind: each agent has a model of their own
    # epistemic state, enabling better-calibrated confidence in their answers.
    profile = get_epistemic_profile(expert_name)
    perspective_section = (
        f"\n[Epistemic Profile] "
        f"Your core expertise: {profile['epistemic_domain']}. "
        f"Areas outside your expertise: {profile['epistemic_boundary']}.\n"
    )

    return base_prompt + perspective_section


# =============================================================================
# Inter-Agent Theory of Mind: Perspective Reconciliation (Tier 2)
# =============================================================================

RECONCILIATION_PROMPT = """You previously answered this clinical question and chose answer {own_answer}.

Another expert ({other_expert_name}, {other_expert_specialty}) chose answer {other_answer}. Their reasoning summary:
---
{other_reasoning}
---

IMPORTANT: Only change your answer if you find a clear FACTUAL ERROR in your own reasoning.
Do NOT change your answer just because another expert disagrees — plausible-sounding arguments
can still be wrong. Evaluate the medical FACTS, not the persuasiveness of the argument.

Step 1: Is there a specific factual claim in the other expert's reasoning that contradicts
        established medical knowledge you are certain about? If so, what?
Step 2: Is there a specific factual error in YOUR OWN original reasoning? If so, what?
Step 3: Based ONLY on factual correctness, do you maintain or change your answer?

Respond in EXACTLY this format:
FACTUAL_CHECK: <specific factual issue found, or NONE>
OWN_ERROR: <specific error in your reasoning, or NONE>
UPDATED_ANSWER: <letter>
UPDATED_CONFIDENCE: <0-100>%
BRIEF_REASONING: <1-2 sentences>"""


class PerspectiveReconciler:
    """
    Manages Tier 2 perspective reconciliation.

    When Bayesian uncertainty is high (experts disagree), this module
    asks disagreeing experts to explicitly model each other's perspective
    and reconsider their answers.
    """

    def __init__(self, llm: BaseChatModel | None = None, model: str | None = None):
        if llm is not None:
            self.llm = llm
        else:
            model = model or os.getenv("CURA_LLM", "azure-gpt-4.1")
            self.llm = get_llm(model=model, temperature=0)

    def should_reconcile(self, uncertainty: float, num_distinct_answers: int, force: bool = False) -> bool:
        """
        Determine whether perspective reconciliation should be triggered.

        Args:
            uncertainty: Normalized Shannon entropy from Bayesian aggregation
            num_distinct_answers: Number of distinct answers among experts
            force: If True, bypass the TOM_RECONCILIATION_ENABLED env-var gate
                   (used by benchmark scripts that control reconciliation explicitly)

        Returns:
            True if reconciliation should be triggered
        """
        enabled = force or TOM_RECONCILIATION_ENABLED
        return (
            enabled
            and uncertainty > TOM_RECONCILIATION_THRESHOLD
            and num_distinct_answers >= 2
        )

    def reconcile(
        self,
        expert_opinions: list[dict[str, Any]],
        expert_system_prompts: dict[str, str],
    ) -> ReconciliationResult:
        """
        Run perspective reconciliation on disagreeing experts.

        Args:
            expert_opinions: List of expert opinion dicts from ExpertPanel.discuss()
            expert_system_prompts: Mapping of expert_name -> system_prompt used

        Returns:
            ReconciliationResult with updated opinions
        """
        # Find disagreeing pairs
        answer_groups: dict[str, list[dict]] = {}
        for op in expert_opinions:
            answer = self._extract_answer_letter(op.get("response", ""))
            if answer:
                answer_groups.setdefault(answer, []).append(op)

        if len(answer_groups) < 2:
            return ReconciliationResult(triggered=False)

        # Build pairs: each expert sees the strongest opposing opinion
        pairs = []
        sorted_groups = sorted(answer_groups.items(), key=lambda x: len(x[1]), reverse=True)
        for i, (ans_a, experts_a) in enumerate(sorted_groups):
            for j, (ans_b, experts_b) in enumerate(sorted_groups):
                if i >= j:
                    continue
                # Pair first expert from each group
                pairs.append({
                    "expert_a": experts_a[0],
                    "answer_a": ans_a,
                    "expert_b": experts_b[0],
                    "answer_b": ans_b,
                })

        # Run reconciliation for each side of each pair
        updated_opinions = []
        for pair in pairs[:3]:  # Cap at 3 pairs to limit cost
            for side in ["a", "b"]:
                own = pair[f"expert_{side}"]
                other_side = "b" if side == "a" else "a"
                other = pair[f"expert_{other_side}"]

                prompt = RECONCILIATION_PROMPT.format(
                    own_answer=pair[f"answer_{side}"],
                    other_expert_name=other["expert_name"],
                    other_expert_specialty=other.get("specialty", ""),
                    other_answer=pair[f"answer_{other_side}"],
                    other_reasoning=other["response"][:800],
                )

                system_prompt = expert_system_prompts.get(
                    own["expert_name"],
                    f"You are {own['expert_name']}, a {own.get('expert_title', 'medical expert')}.",
                )

                try:
                    response = self.llm.invoke([
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=prompt),
                    ])
                    parsed = self._parse_reconciliation(response.content, own)
                    updated_opinions.append(parsed)
                except Exception:
                    # Keep original opinion on failure
                    updated_opinions.append({
                        "expert_name": own["expert_name"],
                        "updated_answer": pair[f"answer_{side}"],
                        "updated_confidence": own.get("default_confidence", 0.7),
                        "reconciliation_response": "",
                        "changed": False,
                    })

        return ReconciliationResult(
            triggered=True,
            disagreeing_pairs=pairs[:3],
            updated_opinions=updated_opinions,
        )

    def _extract_answer_letter(self, text: str) -> str:
        """Extract answer letter from expert response text."""
        patterns = [
            r"FINAL\s+ANSWER[:\s]+\[?([A-E])\]?",
            r"ANSWER[:\s]+\[?([A-E])\]?",
            r"\[\[([A-E])\]\]",
            r"\b([A-E])\)\s",
        ]
        for pattern in patterns:
            match = re.search(pattern, text.upper())
            if match:
                return match.group(1)
        return ""

    def _parse_reconciliation(
        self,
        text: str,
        original_opinion: dict,
    ) -> dict:
        """Parse reconciliation response."""
        result = {
            "expert_name": original_opinion["expert_name"],
            "updated_answer": "",
            "updated_confidence": 0.7,
            "perspective": "",
            "new_insight": "",
            "reconciliation_response": text,
            "changed": False,
        }

        for line in text.strip().split("\n"):
            line = line.strip()
            if line.upper().startswith("UPDATED_ANSWER:"):
                val = line.split(":", 1)[1].strip().upper()
                match = re.search(r"[A-E]", val)
                if match:
                    result["updated_answer"] = match.group(0)
            elif line.upper().startswith("UPDATED_CONFIDENCE:"):
                val = line.split(":", 1)[1].strip()
                match = re.search(r"(\d+)", val)
                if match:
                    result["updated_confidence"] = int(match.group(1)) / 100.0
            elif line.upper().startswith("PERSPECTIVE:"):
                result["perspective"] = line.split(":", 1)[1].strip()
            elif line.upper().startswith("NEW_INSIGHT:"):
                result["new_insight"] = line.split(":", 1)[1].strip()
            elif line.upper().startswith("FACTUAL_CHECK:"):
                result["perspective"] = line.split(":", 1)[1].strip()
            elif line.upper().startswith("OWN_ERROR:"):
                result["new_insight"] = line.split(":", 1)[1].strip()

        # Determine if expert changed their answer
        original_answer = self._extract_answer_letter(original_opinion.get("response", ""))
        if result["updated_answer"] and result["updated_answer"] != original_answer:
            result["changed"] = True

        return result
