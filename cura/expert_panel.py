"""
Multi-Expert Discussion Panel.

Simulates a panel of medical experts discussing a clinical question.
Each expert provides their perspective sequentially, building on previous opinions,
before a final synthesis is produced.

This implements a "multi-agent debate" pattern using the same LLM with different personas.

Supports two modes:
- ``sequential`` (default): Fixed number of experts, single pass.
- ``adaptive``: Incremental escalation — starts with a small council, checks
  uncertainty via :class:`~cura.aggregation.bayesian.BayesianAggregator`,
  and adds experts only when confidence is insufficient.  Previously-run
  experts are **never** re-run; only the newly-added experts execute, and
  the moderator re-synthesizes.
"""

import json
import math
import os
import base64
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.language_models.chat_models import BaseChatModel

from cura.llm import get_llm
from cura.tool.clinical_config import (
    DEFAULT_NUM_EXPERTS,
    EXPERT_PANEL_TEMPERATURE,
    EXPERT_PANEL_INCLUDE_MODERATOR,
    TOM_ENABLED,
    TOM_INTERAGENT_ENABLED,
)


# =============================================================================
# Expert Persona Definitions
# =============================================================================

@dataclass
class ExpertPersona:
    """Definition of an expert persona."""
    name: str
    title: str
    specialty: str
    perspective: str
    focus_areas: list[str] = field(default_factory=list)
    weight: float = 1.0
    default_confidence: float = 0.7


# =============================================================================
# All Available Expert Personas
# =============================================================================

# Primary debate experts (Doctor vs Professor) - used by default
DOCTOR_PERSONA = ExpertPersona(
    name="Doctor",
    title="Senior Attending Physician",
    specialty="Clinical Medicine",
    perspective="As a practicing physician, focus on practical clinical decision-making, "
                "patient care priorities, real-world treatment considerations, and "
                "bedside clinical judgment. Consider what is best for the patient "
                "in terms of outcomes, quality of life, and feasibility.",
    focus_areas=["clinical judgment", "patient care", "treatment decisions", "practical medicine"],
    weight=1.0,
    default_confidence=0.7,
)

PROFESSOR_PERSONA = ExpertPersona(
    name="Professor",
    title="Medical Expert & Researcher",
    specialty="Medical Research & Evidence-Based Medicine",
    perspective="As a medical expert and researcher, focus on the latest scientific evidence, "
                "clinical trial data, guideline recommendations, and theoretical best practices. "
                "Critically evaluate the evidence base and provide academically rigorous analysis.",
    focus_areas=["evidence-based medicine", "research", "guidelines", "scientific analysis"],
    weight=0.9,
    default_confidence=0.7,
)

# Additional specialist personas (without names)
INTERNAL_MEDICINE_PERSONA = ExpertPersona(
    name="Internist",
    title="Internal Medicine Specialist",
    specialty="General Internal Medicine",
    perspective="Focus on comprehensive patient assessment, differential diagnosis, "
                "and evidence-based treatment protocols. Consider patient comorbidities "
                "and systemic implications.",
    focus_areas=["diagnosis", "treatment protocols", "comorbidities", "patient safety"],
    weight=0.85,
    default_confidence=0.7,
)

PHARMACOLOGIST_PERSONA = ExpertPersona(
    name="Pharmacologist",
    title="Clinical Pharmacologist",
    specialty="Clinical Pharmacology",
    perspective="Focus on medication therapy, drug interactions, dosing considerations, "
                "and pharmacokinetic/pharmacodynamic principles. Consider patient-specific "
                "factors affecting drug therapy.",
    focus_areas=["drug therapy", "interactions", "dosing", "adverse effects"],
    weight=0.9,
    default_confidence=0.7,
)

DIAGNOSTICIAN_PERSONA = ExpertPersona(
    name="Diagnostician",
    title="Diagnostic Specialist",
    specialty="Laboratory Medicine & Diagnostics",
    perspective="Focus on diagnostic workup, laboratory interpretation, imaging findings, "
                "and biomarker analysis. Consider test sensitivity, specificity, and "
                "appropriate test ordering.",
    focus_areas=["lab values", "imaging", "biomarkers", "diagnostic accuracy"],
    weight=0.85,
    default_confidence=0.7,
)

INTERVENTIONALIST_PERSONA = ExpertPersona(
    name="Interventionalist",
    title="Interventional Specialist",
    specialty="Interventional Cardiology/Procedures",
    perspective="Focus on procedural interventions, risk-benefit analysis, timing of "
                "procedures, and patient selection criteria. Consider minimally invasive "
                "options and procedural outcomes.",
    focus_areas=["procedures", "interventions", "risk assessment", "outcomes"],
    weight=0.8,
    default_confidence=0.7,
)

SAFETY_OFFICER_PERSONA = ExpertPersona(
    name="Safety Officer",
    title="Quality & Safety Officer",
    specialty="Patient Safety & Quality",
    perspective="Focus on clinical guidelines adherence, safety protocols, error prevention, "
                "and quality metrics. Consider regulatory compliance and best practices.",
    focus_areas=["guidelines", "safety", "quality metrics", "compliance"],
    weight=0.95,
    default_confidence=0.7,
)

# Default experts for debate: Doctor vs Professor (first 2 are used by default)
DEFAULT_CLINICAL_EXPERTS = [
    DOCTOR_PERSONA,       # Default expert 1: Practicing physician
    PROFESSOR_PERSONA,    # Default expert 2: Medical researcher/professor
    INTERNAL_MEDICINE_PERSONA,
    PHARMACOLOGIST_PERSONA,
    DIAGNOSTICIAN_PERSONA,
    INTERVENTIONALIST_PERSONA,
    SAFETY_OFFICER_PERSONA,
]

# Named mapping for easy access
EXPERT_PERSONAS = {
    "doctor": DOCTOR_PERSONA,
    "professor": PROFESSOR_PERSONA,
    "internist": INTERNAL_MEDICINE_PERSONA,
    "pharmacologist": PHARMACOLOGIST_PERSONA,
    "diagnostician": DIAGNOSTICIAN_PERSONA,
    "interventionalist": INTERVENTIONALIST_PERSONA,
    "safety_officer": SAFETY_OFFICER_PERSONA,
}


# =============================================================================
# Adaptive Council Configuration
# =============================================================================

DEFAULT_ADAPTIVE_CONFIG: dict[str, Any] = {
    "stages": [2, 3, 5, 7],           # escalation schedule (num experts per stage)
    "pmax_threshold": 0.75,            # escalate if pmax below this
    "entropy_threshold": 0.5,          # escalate if entropy above this
    "shuffle_check": False,            # optional option-order robustness check
}


# =============================================================================
# Image Encoding Helpers
# =============================================================================

def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_media_type(image_path: str) -> str:
    """Get the media type for an image based on file extension."""
    ext = Path(image_path).suffix.lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return media_types.get(ext, "image/png")


# =============================================================================
# Expert Panel Implementation
# =============================================================================

class ExpertPanel:
    """
    Multi-expert discussion panel that simulates clinical conference.

    Uses the same LLM with different expert personas to provide diverse perspectives
    on clinical questions, then synthesizes a final recommendation.
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        model: str | None = None,
        num_experts: int = 2,
        experts: list[ExpertPersona] | None = None,
        temperature: float = 0.7,
        include_moderator: bool = True,
        use_tom: bool | None = None,
        mode: str = "sequential",
        adaptive_config: dict | None = None,
        track_usage: bool = False,
    ):
        """
        Initialize the expert panel.

        Args:
            llm: Pre-configured LLM instance (if None, will create from model name)
            model: Model name to use (if llm is None)
            num_experts: Number of experts in the panel (default: 2)
            experts: Custom list of expert personas (if None, uses defaults)
            temperature: Temperature for LLM responses
            include_moderator: Whether to include a final synthesis/moderator step
            use_tom: Enable Theory of Mind inter-agent perspective modeling.
                     None = use global config (TOM_ENABLED and TOM_INTERAGENT_ENABLED).
            mode: "sequential" (fixed council) or "adaptive" (incremental escalation).
            adaptive_config: Overrides for adaptive escalation parameters.
                             See DEFAULT_ADAPTIVE_CONFIG for keys.
            track_usage: If True, attach a UsageTracker to the LLM for token accounting.
        """
        # Store the full expert roster BEFORE clamping num_experts, so that
        # adaptive mode can escalate beyond the initial count.
        self._all_experts: list[ExpertPersona] = list(experts or DEFAULT_CLINICAL_EXPERTS)

        # Mode and adaptive config
        self.mode = mode
        self._adaptive_config: dict[str, Any] = {**DEFAULT_ADAPTIVE_CONFIG, **(adaptive_config or {})}

        # Clamp num_experts to available roster size
        max_experts = len(self._all_experts)
        self.num_experts = max(1, min(num_experts, max_experts))

        self.include_moderator = include_moderator
        self.temperature = temperature

        # Theory of Mind switch
        if use_tom is not None:
            self.use_tom = use_tom
        else:
            self.use_tom = TOM_ENABLED and TOM_INTERAGENT_ENABLED

        # Initialize LLM
        self._model_name = model or os.getenv("CURA_LLM", "azure-gpt-4.1")
        if llm is not None:
            self.llm = llm
        else:
            self.llm = get_llm(
                model=self._model_name,
                temperature=temperature,
                track_usage=track_usage,
            )

        # Usage tracker (stored for external access)
        self._usage_tracker = getattr(self.llm, "_usage_tracker", None)

        # Select experts for the initial council
        self.experts = self._all_experts[:self.num_experts]

        # Discussion history for the current session
        self.discussion_history: list[dict[str, Any]] = []

        # Current image path (set per-discussion in discuss())
        self._current_image_path: str | None = None

        # Store system prompts for reconciliation
        self._expert_system_prompts: dict[str, str] = {}

    def _create_expert_system_prompt(self, expert: ExpertPersona, expert_order: int = 0) -> str:
        """Create system prompt for a specific expert, with optional ToM augmentation.

        Args:
            expert: The expert persona
            expert_order: 0-based index of this expert in the discussion sequence.
                          ToM perspective awareness is only injected for experts
                          after the first (order > 0), since the first expert has
                          no previous opinions to reason about.
        """
        base_prompt = f"""You are {expert.name}, a distinguished {expert.title} specializing in {expert.specialty}.

Your Perspective:
{expert.perspective}

Your Focus Areas: {', '.join(expert.focus_areas)}

Guidelines for your response:
1. If materials/documents are provided, CAREFULLY ANALYZE them and base your answer on the given content
2. Provide your expert opinion based on your specialty and perspective
3. Reference relevant clinical evidence, guidelines, or standards when applicable
4. Be specific and actionable in your recommendations
5. If you disagree with previous opinions, explain your reasoning clearly
6. Highlight any concerns or risks from your specialty's viewpoint
7. Keep your response focused and concise (2-4 key points)
8. State your confidence level (0-100%) for your answer
9. Put your final answer in double brackets, like [[A]] or [[B]]

Respond as {expert.name} would in a clinical conference setting."""

        # Anti-anchoring instruction for 2nd+ expert to prevent anchoring on Expert 1
        if expert_order > 0:
            anti_anchoring = (
                "\n\nCRITICAL: Form your OWN independent assessment FIRST before considering previous opinions. "
                "If you agree with a previous expert, explain WHY from your own expertise. "
                "If you disagree, state so clearly — independent analysis is more valuable than consensus."
            )
            base_prompt = anti_anchoring + "\n\n" + base_prompt

        # Only inject ToM for the 2nd+ expert — the first expert should reason
        # independently without perspective-awareness overhead
        if self.use_tom and expert_order > 0:
            from cura.theory_of_mind import build_perspective_aware_system_prompt
            base_prompt = build_perspective_aware_system_prompt(base_prompt, expert.name)

        return base_prompt

    def _create_moderator_system_prompt(self) -> str:
        """Create system prompt for the moderator/synthesizer."""
        base = """You are the Clinical Conference Moderator, responsible for synthesizing the expert panel discussion.

Your Role:
- Synthesize all expert opinions into a coherent clinical recommendation
- Highlight areas of consensus among the experts
- Note any disagreements and provide balanced perspective
- Prioritize patient safety and evidence-based medicine
- Provide a clear, actionable final recommendation

Guidelines:
1. Start with a brief summary of the key points from each expert
2. Identify the main consensus points
3. Address any conflicting opinions with balanced reasoning
4. Provide a clear final recommendation
5. List any important caveats or considerations

IMPORTANT: If this is a multiple choice question, you MUST end your response with EXACTLY this format:
**FINAL ANSWER: [X]**
where [X] is the letter (A/B/C/D) or number of the correct option.

Your synthesis should be comprehensive but concise, suitable for clinical decision-making."""

        return base

    def _format_discussion_context(self) -> str:
        """Format the current discussion history for context."""
        if not self.discussion_history:
            return ""

        context_parts = ["\n--- Previous Expert Opinions ---\n"]
        for entry in self.discussion_history:
            context_parts.append(f"\n**{entry['expert_name']} ({entry['expert_title']}):**\n{entry['response']}\n")
        context_parts.append("\n--- End of Previous Opinions ---\n")

        return "".join(context_parts)

    async def discuss_async(
        self,
        question: str,
        patient_context: dict[str, Any] | None = None,
        additional_context: str = "",
    ) -> dict[str, Any]:
        """
        Run an asynchronous expert panel discussion.

        Args:
            question: The clinical question to discuss
            patient_context: Optional patient information
            additional_context: Any additional context to include

        Returns:
            Dictionary containing:
            - expert_opinions: List of individual expert responses
            - synthesis: Final synthesized recommendation (if include_moderator=True)
            - discussion_summary: Brief summary of the discussion
        """
        import asyncio

        # Run sync version in executor
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            self.discuss,
            question,
            patient_context,
            additional_context,
        )

    def discuss(
        self,
        question: str,
        patient_context: dict[str, Any] | None = None,
        additional_context: str = "",
        image_path: str | None = None,
    ) -> dict[str, Any]:
        """
        Run an expert panel discussion (synchronous).

        Args:
            question: The clinical question to discuss
            patient_context: Optional patient information
            additional_context: Any additional context to include
            image_path: Optional path to an image file for vision-based questions

        Returns:
            Dictionary containing:
            - expert_opinions: List of individual expert responses
            - synthesis: Final synthesized recommendation (if include_moderator=True)
            - discussion_summary: Brief summary of the discussion
            - num_experts: Number of experts who participated
        """
        # --- Adaptive mode routing ---
        if self.mode == "adaptive":
            return self.discuss_adaptive(question, patient_context, additional_context, image_path)

        # Clear previous discussion
        self.discussion_history = []
        expert_opinions = []
        self._current_image_path = image_path  # Store for use in message building

        # Build the base question context
        base_context = self._build_question_context(question, patient_context, additional_context)

        # Each expert speaks in sequence
        for i, expert in enumerate(self.experts):
            tom_tag = " [ToM]" if self.use_tom else ""
            print(f"\n[Expert {i+1}/{len(self.experts)}] {expert.name} ({expert.title}) is analyzing...{tom_tag}")

            # Build messages for this expert
            system_prompt = self._create_expert_system_prompt(expert, expert_order=i)
            self._expert_system_prompts[expert.name] = system_prompt

            # Include previous discussion if not the first expert
            discussion_context = self._format_discussion_context()

            if discussion_context:
                user_text = f"{base_context}\n{discussion_context}\nPlease provide your expert perspective, considering the opinions shared above."
            else:
                user_text = f"{base_context}\nPlease provide your expert perspective on this clinical question."

            # Create multimodal content if image is available
            user_content = self._create_multimodal_content(user_text)

            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_content),
            ]

            # Get expert's response
            try:
                response = self.llm.invoke(messages)
                expert_response = response.content
            except Exception as e:
                expert_response = f"[Expert unavailable: {str(e)}]"

            # Record the response
            opinion = {
                "expert_name": expert.name,
                "expert_title": expert.title,
                "specialty": expert.specialty,
                "response": expert_response,
                "order": i + 1,
                "weight": expert.weight,
                "default_confidence": expert.default_confidence,
            }
            expert_opinions.append(opinion)

            # Add to discussion history for next expert
            self.discussion_history.append(opinion)

        # Synthesize if moderator is enabled
        synthesis = None
        if self.include_moderator and len(expert_opinions) > 0:
            print(f"\n[Moderator] Synthesizing expert opinions...")
            synthesis = self._synthesize_discussion(base_context)

        # Create discussion summary
        discussion_summary = self._create_summary(expert_opinions, synthesis)

        # Build expert weight and confidence mappings
        expert_weights = {e.name: e.weight for e in self.experts}
        expert_default_confidences = {e.name: e.default_confidence for e in self.experts}

        # Check for safety veto
        safety_veto = self._check_safety_veto(expert_opinions)

        return {
            "expert_opinions": expert_opinions,
            "synthesis": synthesis,
            "discussion_summary": discussion_summary,
            "num_experts": len(self.experts),
            "question": question,
            "expert_weights": expert_weights,
            "expert_default_confidences": expert_default_confidences,
            "safety_veto": safety_veto,
            "tom_enabled": self.use_tom,
            "expert_system_prompts": dict(self._expert_system_prompts),
        }

    # -----------------------------------------------------------------
    # Adaptive (incremental escalation) discussion
    # -----------------------------------------------------------------

    def discuss_adaptive(
        self,
        question: str,
        patient_context: dict[str, Any] | None = None,
        additional_context: str = "",
        image_path: str | None = None,
        choices: list[str] | None = None,
    ) -> dict[str, Any]:
        """
        Run an adaptive-council discussion with incremental expert escalation.

        The method starts with a small subset of experts (first stage), evaluates
        confidence/uncertainty via :class:`BayesianAggregator`, and adds more experts
        **without re-running** those that already spoke.  Only the moderator
        re-synthesizes after each escalation.

        Args:
            question: The clinical question to discuss.
            patient_context: Optional patient information.
            additional_context: Any additional context to include.
            image_path: Optional path to an image file.
            choices: Answer choice labels (e.g. ``["A","B","C","D"]``).
                     If ``None``, defaults to ``["A","B","C","D"]``.

        Returns:
            Dict matching the :meth:`discuss` return format, plus:
            - ``adaptive_meta``: escalation log with per-stage metrics.
        """
        from cura.aggregation.bayesian import BayesianAggregator

        config = self._adaptive_config
        stages: list[int] = config["stages"]
        pmax_thr: float = config["pmax_threshold"]
        entropy_thr: float = config["entropy_threshold"]

        if choices is None:
            choices = ["A", "B", "C", "D"]

        # Prepare
        self.discussion_history = []
        expert_opinions: list[dict[str, Any]] = []
        self._current_image_path = image_path
        base_context = self._build_question_context(question, patient_context, additional_context)
        aggregator = BayesianAggregator()

        escalation_log: list[dict[str, Any]] = []
        experts_run_so_far = 0
        synthesis: str | None = None
        t_start_overall = time.time()

        for stage_idx, stage_size in enumerate(stages):
            # Clamp to available roster
            stage_size = min(stage_size, len(self._all_experts))
            if stage_size <= experts_run_so_far:
                continue  # nothing new to add

            # Determine new experts to run (incremental)
            new_experts = self._all_experts[experts_run_so_far:stage_size]

            t_stage_start = time.time()
            # --- Run ONLY the new experts sequentially ---
            for expert in new_experts:
                expert_order = experts_run_so_far  # 0-based global index
                tom_tag = " [ToM]" if self.use_tom else ""
                print(
                    f"\n[Adaptive stage {stage_idx+1} | Expert {expert_order+1}/{stage_size}] "
                    f"{expert.name} ({expert.title}) is analyzing...{tom_tag}"
                )

                system_prompt = self._create_expert_system_prompt(expert, expert_order=expert_order)
                self._expert_system_prompts[expert.name] = system_prompt

                discussion_context = self._format_discussion_context()
                if discussion_context:
                    user_text = (
                        f"{base_context}\n{discussion_context}\n"
                        "Please provide your expert perspective, considering the opinions shared above."
                    )
                else:
                    user_text = f"{base_context}\nPlease provide your expert perspective on this clinical question."

                user_content = self._create_multimodal_content(user_text)
                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_content),
                ]

                try:
                    response = self.llm.invoke(messages)
                    expert_response = response.content
                except Exception as e:
                    expert_response = f"[Expert unavailable: {str(e)}]"

                opinion = {
                    "expert_name": expert.name,
                    "expert_title": expert.title,
                    "specialty": expert.specialty,
                    "response": expert_response,
                    "order": expert_order + 1,
                    "weight": expert.weight,
                    "default_confidence": expert.default_confidence,
                }
                expert_opinions.append(opinion)
                self.discussion_history.append(opinion)
                experts_run_so_far += 1

            # --- Re-run moderator synthesis (uses full discussion_history) ---
            synthesis = None
            if self.include_moderator and len(expert_opinions) > 0:
                print(f"\n[Adaptive stage {stage_idx+1} | Moderator] Synthesizing {experts_run_so_far} expert opinions...")
                synthesis = self._synthesize_discussion(base_context)

            t_stage_end = time.time()

            # --- Compute uncertainty via Bayesian aggregation ---
            intermediate_result = {
                "expert_opinions": expert_opinions,
                "synthesis": synthesis,
                "question": question,
                "expert_weights": {e.name: e.weight for e in self._all_experts[:experts_run_so_far]},
                "expert_default_confidences": {e.name: e.default_confidence for e in self._all_experts[:experts_run_so_far]},
                "safety_veto": self._check_safety_veto(expert_opinions),
            }
            bayesian = aggregator.aggregate(intermediate_result, choices)
            pmax = bayesian.confidence
            entropy = bayesian.uncertainty

            stage_record = {
                "stage": stage_idx + 1,
                "num_experts": experts_run_so_far,
                "new_experts_added": len(new_experts),
                "pmax": round(pmax, 4),
                "entropy": round(entropy, 4),
                "selected_answer": bayesian.selected_answer,
                "posterior": {k: round(v, 4) for k, v in bayesian.posterior_probabilities.items()},
                "stage_latency_ms": round((t_stage_end - t_stage_start) * 1000, 1),
            }
            escalation_log.append(stage_record)

            print(
                f"[Adaptive stage {stage_idx+1}] experts={experts_run_so_far}, "
                f"pmax={pmax:.3f}, entropy={entropy:.3f}, answer={bayesian.selected_answer}"
            )

            # --- Check stopping criterion ---
            if pmax >= pmax_thr and entropy <= entropy_thr:
                print(f"[Adaptive] Confident after stage {stage_idx+1} — stopping.")
                break
            else:
                if stage_idx + 1 < len(stages):
                    print(f"[Adaptive] Not confident enough — escalating to stage {stage_idx+2}.")
                else:
                    print(f"[Adaptive] Max stages reached — returning best result.")

        # Final result
        total_latency_ms = round((time.time() - t_start_overall) * 1000, 1)

        discussion_summary = self._create_summary(expert_opinions, synthesis)
        expert_weights = {e.name: e.weight for e in self._all_experts[:experts_run_so_far]}
        expert_default_confidences = {e.name: e.default_confidence for e in self._all_experts[:experts_run_so_far]}
        safety_veto = self._check_safety_veto(expert_opinions)

        return {
            "expert_opinions": expert_opinions,
            "synthesis": synthesis,
            "discussion_summary": discussion_summary,
            "num_experts": experts_run_so_far,
            "question": question,
            "expert_weights": expert_weights,
            "expert_default_confidences": expert_default_confidences,
            "safety_veto": safety_veto,
            "tom_enabled": self.use_tom,
            "expert_system_prompts": dict(self._expert_system_prompts),
            "adaptive_meta": {
                "mode": "adaptive",
                "config": config,
                "escalation_log": escalation_log,
                "total_stages_used": len(escalation_log),
                "total_experts_used": experts_run_so_far,
                "total_latency_ms": total_latency_ms,
                "final_pmax": escalation_log[-1]["pmax"] if escalation_log else 0.0,
                "final_entropy": escalation_log[-1]["entropy"] if escalation_log else 1.0,
                "final_answer": escalation_log[-1]["selected_answer"] if escalation_log else "",
                "stopped_at_stage": len(escalation_log),
            },
        }

    @staticmethod
    def experts_used_histogram(
        adaptive_results: list[dict],
    ) -> dict[int, int]:
        """
        Count how many questions stopped at each escalation stage.

        Args:
            adaptive_results: List of result dicts from :meth:`discuss_adaptive`,
                each containing an ``adaptive_meta`` key.

        Returns:
            Dict mapping ``stopped_at_stage`` (1-based) -> count of questions
            that terminated at that stage.
        """
        histogram: dict[int, int] = {}
        for result in adaptive_results:
            meta = result.get("adaptive_meta")
            if meta is None:
                continue
            stage = meta.get("stopped_at_stage", meta.get("total_stages_used", 0))
            histogram[stage] = histogram.get(stage, 0) + 1
        return dict(sorted(histogram.items()))

    def _check_safety_veto(self, expert_opinions: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Check if the Safety Officer has raised a critical safety concern.

        Scans Safety Officer responses for critical keywords indicating
        a safety veto should be triggered.

        Args:
            expert_opinions: List of expert opinion dicts

        Returns:
            Dict with 'triggered' (bool) and 'reason' (str) keys
        """
        safety_keywords = [
            "contraindicated", "life-threatening", "fatal", "dangerous",
            "do not administer", "black box warning", "absolute contraindication",
            "immediately discontinue", "medical emergency", "unsafe",
            "strongly advise against", "risk of death",
        ]

        for opinion in expert_opinions:
            if opinion["expert_name"] == "Safety Officer":
                response_lower = opinion["response"].lower()
                triggered_keywords = [
                    kw for kw in safety_keywords if kw in response_lower
                ]
                if triggered_keywords:
                    return {
                        "triggered": True,
                        "reason": f"Safety Officer flagged critical concern (keywords: {', '.join(triggered_keywords)})",
                        "keywords_found": triggered_keywords,
                    }

        return {"triggered": False, "reason": "", "keywords_found": []}

    def _build_question_context(
        self,
        question: str,
        patient_context: dict[str, Any] | None,
        additional_context: str,
    ) -> str:
        """Build the full question context."""
        parts = [f"**Clinical Question:**\n{question}"]

        if patient_context:
            parts.append(f"\n**Patient Context:**\n{self._format_patient_context(patient_context)}")

        if additional_context:
            parts.append(f"\n**Additional Information:**\n{additional_context}")

        return "\n".join(parts)

    def _format_patient_context(self, context: dict[str, Any]) -> str:
        """Format patient context for prompts."""
        lines = []
        for key, value in context.items():
            formatted_key = key.replace("_", " ").title()
            if isinstance(value, list):
                lines.append(f"- {formatted_key}: {', '.join(str(item) for item in value)}")
            elif isinstance(value, dict):
                lines.append(f"- {formatted_key}: {json.dumps(value)}")
            else:
                lines.append(f"- {formatted_key}: {value}")
        return "\n".join(lines)

    def _create_multimodal_content(self, text: str) -> list[dict] | str:
        """Create multimodal message content if image is available."""
        if not self._current_image_path:
            return text

        image_base64 = encode_image_to_base64(self._current_image_path)
        media_type = get_image_media_type(self._current_image_path)

        return [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{image_base64}",
                    "detail": "high"
                }
            },
            {
                "type": "text",
                "text": text
            }
        ]

    def _synthesize_discussion(self, base_context: str) -> str:
        """Synthesize all expert opinions into a final recommendation."""
        system_prompt = self._create_moderator_system_prompt()
        discussion_context = self._format_discussion_context()

        user_text = f"""{base_context}

{discussion_context}

Please synthesize the expert panel discussion above into a comprehensive clinical recommendation."""

        # Create multimodal content if image is available
        user_content = self._create_multimodal_content(user_text)

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_content),
        ]

        try:
            response = self.llm.invoke(messages)
            return response.content
        except Exception as e:
            return f"[Synthesis unavailable: {str(e)}]"

    def _create_summary(
        self,
        expert_opinions: list[dict[str, Any]],
        synthesis: str | None,
    ) -> str:
        """Create a brief summary of the discussion."""
        expert_names = [f"{op['expert_name']} ({op['specialty']})" for op in expert_opinions]

        summary_parts = [
            f"Expert Panel Discussion Summary",
            f"================================",
            f"Participants: {', '.join(expert_names)}",
            f"Total Experts: {len(expert_opinions)}",
        ]

        if synthesis:
            summary_parts.append(f"Status: Discussion completed with synthesis")
        else:
            summary_parts.append(f"Status: Discussion completed (no synthesis)")

        return "\n".join(summary_parts)


# =============================================================================
# Convenience Functions
# =============================================================================

def run_expert_discussion(
    question: str,
    patient_context: dict[str, Any] | None = None,
    num_experts: int | None = None,
    model: str | None = None,
    include_moderator: bool | None = None,
    additional_context: str = "",
    image_path: str | None = None,
    use_tom: bool | None = None,
) -> dict[str, Any]:
    """
    Convenience function to run an expert panel discussion.

    Args:
        question: The clinical question to discuss
        patient_context: Optional patient information
        num_experts: Number of experts (default: 2)
        model: Model name to use
        include_moderator: Whether to include final synthesis
        additional_context: Any additional context (e.g., document for reading comprehension)
        image_path: Optional path to an image file for vision-based questions
        use_tom: Enable Theory of Mind inter-agent perspective modeling.
                 None = use global config.

    Returns:
        Discussion results including expert opinions and synthesis

    Example:
        >>> result = run_expert_discussion(
        ...     question="Based on this chest X-ray, what findings do you observe?",
        ...     image_path="/path/to/xray.png",
        ...     num_experts=2,
        ...     use_tom=True,
        ... )
        >>> print(result["synthesis"])
    """
    # Use config defaults if not specified
    if num_experts is None:
        num_experts = DEFAULT_NUM_EXPERTS
    if include_moderator is None:
        include_moderator = EXPERT_PANEL_INCLUDE_MODERATOR

    panel = ExpertPanel(
        model=model,
        num_experts=num_experts,
        include_moderator=include_moderator,
        temperature=EXPERT_PANEL_TEMPERATURE,
        use_tom=use_tom,
    )
    return panel.discuss(question, patient_context, additional_context, image_path)


async def run_expert_discussion_async(
    question: str,
    patient_context: dict[str, Any] | None = None,
    num_experts: int | None = None,
    model: str | None = None,
    include_moderator: bool | None = None,
) -> dict[str, Any]:
    """Async version of run_expert_discussion."""
    # Use config defaults if not specified
    if num_experts is None:
        num_experts = DEFAULT_NUM_EXPERTS
    if include_moderator is None:
        include_moderator = EXPERT_PANEL_INCLUDE_MODERATOR

    panel = ExpertPanel(
        model=model,
        num_experts=num_experts,
        include_moderator=include_moderator,
        temperature=EXPERT_PANEL_TEMPERATURE,
    )
    return await panel.discuss_async(question, patient_context)


# =============================================================================
# CLI Testing
# =============================================================================

if __name__ == "__main__":
    # Test the expert panel
    print("=" * 60)
    print("Expert Panel Discussion Test")
    print("=" * 60)

    test_question = "A 65-year-old male with Type 2 diabetes (HbA1c 8.5%) on metformin 1000mg BID presents with fatigue and polyuria. Creatinine is 1.4 mg/dL (eGFR 52). Should we add a second agent or switch therapy?"

    test_context = {
        "age": 65,
        "sex": "male",
        "diagnosis": "Type 2 Diabetes Mellitus",
        "current_hba1c": "8.5%",
        "current_medications": ["Metformin 1000mg BID"],
        "creatinine": "1.4 mg/dL",
        "egfr": 52,
        "symptoms": ["fatigue", "polyuria"],
    }

    # Run with 2 experts (default)
    result = run_expert_discussion(
        question=test_question,
        patient_context=test_context,
        num_experts=2,
    )

    print("\n" + "=" * 60)
    print("EXPERT OPINIONS")
    print("=" * 60)
    for opinion in result["expert_opinions"]:
        print(f"\n--- {opinion['expert_name']} ({opinion['expert_title']}) ---")
        print(opinion["response"])

    print("\n" + "=" * 60)
    print("FINAL SYNTHESIS")
    print("=" * 60)
    print(result["synthesis"])

    print("\n" + "=" * 60)
    print(result["discussion_summary"])
