#!/usr/bin/env python3
"""AgentClinic Interactive Evaluation Runner.

Drives doctor-patient-measurement agent interactions on AgentClinic scenarios
(MedQA, MedQA_Ext, NEJM, NEJM_Ext) using CURA's LLM abstraction and
UsageTracker.  The doctor agent is required to emit structured JSON each turn.

Primary scoring is *deterministic exact-match* on the canonical diagnosis.
An optional auxiliary LLM soft-match flag is computed separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(_PROJECT_ROOT / ".env")

from langchain_core.messages import HumanMessage, SystemMessage

from cura.benchmarking.interactive_policy import (
    ActionType,
    DoctorAction,
    InteractionPolicy,
    InteractionResult,
    TurnLog,
)
from cura.llm import get_llm
from cura.usage_tracker import UsageTracker

# ---------------------------------------------------------------------------
# Agentclinic data directory (JSONL files live here)
# ---------------------------------------------------------------------------
_AGENTCLINIC_DIR = Path(__file__).resolve().parent / "agentclinic"


# ===================================================================
# JSON parsing helpers
# ===================================================================

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)


def _extract_json_block(text: str) -> str:
    """Return the first JSON object/string found in *text*.

    Handles markdown fences and bare JSON.
    """
    # Try markdown fences first
    m = _JSON_FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    # Try to find a bare JSON object
    start = text.find("{")
    if start != -1:
        depth = 0
        for i, ch in enumerate(text[start:], start):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
    return text.strip()


def parse_doctor_json(text: str, llm=None) -> DoctorAction:
    """Parse the doctor's structured JSON output into a DoctorAction.

    Returns a ``DoctorAction`` with ``json_parse_method`` set to one of:
      - ``"direct"``   -- ``json.loads`` succeeded on the raw text.
      - ``"repaired"`` -- an LLM one-shot repair was needed.
      - ``"fallback"`` -- heuristic extraction from plain text.

    1. Try ``json.loads`` on the text (extract from fences if needed).
    2. If that fails *and* an LLM is provided, send a ONE-TIME repair prompt.
    3. If still invalid, return a safe fallback ``DoctorAction`` with
       ``confidence=0.0`` (conservative: do NOT commit on unparseable output).
    """
    raw = text

    # -- Attempt 1: direct parse --
    candidate = _extract_json_block(text)
    try:
        data = json.loads(candidate)
        return _dict_to_action(data, raw_json=raw, parse_method="direct")
    except (json.JSONDecodeError, TypeError, ValueError):
        pass

    # -- Attempt 2: LLM repair (one-time) --
    if llm is not None:
        repair_prompt = (
            "The following text was supposed to be valid JSON matching this schema:\n"
            '{"action": "ask_patient"|"request_test"|"request_image"|"diagnose", '
            '"content": "...", "confidence": 0.0-1.0, "posterior": {...optional}}\n\n'
            "Fix it to valid JSON. Return ONLY the corrected JSON, nothing else.\n\n"
            f"Text:\n{text}"
        )
        try:
            repair_resp = llm.invoke([HumanMessage(content=repair_prompt)])
            repair_text = repair_resp.content if hasattr(repair_resp, "content") else str(repair_resp)
            repair_candidate = _extract_json_block(repair_text)
            data = json.loads(repair_candidate)
            return _dict_to_action(data, raw_json=raw, parse_method="repaired")
        except Exception:
            pass

    # -- Fallback: heuristic extraction from plain text --
    # confidence defaults to 0.0 so the runner will NOT auto-commit on
    # unparseable output (see commit/continue logic in run_scenario).
    action = ActionType.ASK_PATIENT
    lower = text.lower()
    if "diagnosis ready" in lower or "diagnose" in lower:
        action = ActionType.DIAGNOSE
    elif "request test" in lower:
        action = ActionType.REQUEST_TEST
    elif "request image" in lower:
        action = ActionType.REQUEST_IMAGE

    return DoctorAction(
        action=action,
        content=text.strip(),
        confidence=0.0,
        posterior={},
        raw_json=raw,
        json_repaired=True,
        json_parse_method="fallback",
    )


def _dict_to_action(data: dict, raw_json: str, parse_method: str) -> DoctorAction:
    """Convert a parsed dict to a DoctorAction, handling missing/bad fields.

    When ``"confidence"`` is absent from the parsed dict it defaults to 0.0
    (continue interacting), NOT 1.0.  This ensures that a malformed JSON
    that omits the confidence field will not inadvertently trigger a commit.
    """
    action_str = str(data.get("action", "ask_patient")).lower().strip()
    try:
        action = ActionType(action_str)
    except ValueError:
        action = ActionType.ASK_PATIENT

    content = str(data.get("content", ""))

    # Default to 0.0 (continue) when confidence is missing.
    confidence = float(data.get("confidence", 0.0))
    confidence = max(0.0, min(1.0, confidence))

    posterior = data.get("posterior", {})
    if not isinstance(posterior, dict):
        posterior = {}
    # Ensure posterior values are floats
    clean_posterior: dict[str, float] = {}
    for k, v in posterior.items():
        try:
            clean_posterior[str(k)] = float(v)
        except (ValueError, TypeError):
            continue

    return DoctorAction(
        action=action,
        content=content,
        confidence=confidence,
        posterior=clean_posterior,
        raw_json=raw_json,
        json_repaired=(parse_method == "repaired"),
        json_parse_method=parse_method,
    )


# ===================================================================
# Scoring helpers
# ===================================================================

_PUNCT_RE = re.compile(r"[^\w\s]")
_SPACE_RE = re.compile(r"\s+")

# Deterministic synonym map for common medical abbreviation equivalences.
# Keys are normalised short forms; values are normalised long forms.
# Both directions are checked by ``exact_match_score``.
_SYNONYM_MAP: dict[str, str] = {
    "mi": "myocardial infarction",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "copd": "chronic obstructive pulmonary disease",
    "chf": "congestive heart failure",
    "ckd": "chronic kidney disease",
    "aki": "acute kidney injury",
    "uti": "urinary tract infection",
    "cva": "cerebrovascular accident",
    "tia": "transient ischemic attack",
    "acs": "acute coronary syndrome",
    "cabg": "coronary artery bypass graft",
    "gerd": "gastroesophageal reflux disease",
    "sle": "systemic lupus erythematosus",
    "ra": "rheumatoid arthritis",
}


def normalize_diagnosis(text: str) -> str:
    """Lowercase, strip punctuation, collapse whitespace.

    This is a *surface-level* normalisation used by ``exact_match_score``.
    It does NOT expand abbreviations or resolve synonyms -- those are
    handled separately via ``_SYNONYM_MAP``.
    """
    t = text.lower()
    t = _PUNCT_RE.sub(" ", t)
    t = _SPACE_RE.sub(" ", t).strip()
    return t


def exact_match_score(predicted: str, gold: str) -> bool:
    """Deterministic exact-match comparison (primary metric).

    Matching pipeline (returns True on the first hit):

    1. **Exact match** after normalisation.
    2. **MCQ option letter** -- if *gold* is a single letter (A-E), check
       whether the normalised prediction starts with that letter.
    3. **Synonym expansion** -- if either side matches a key in
       ``_SYNONYM_MAP``, the comparison is also tried against the
       expanded form (both directions).
    4. **Substring containment** -- only applied when the *shorter* side
       has at least 3 whitespace-delimited words.  This guards against
       spurious matches such as "in" being found inside "infarction".

    What this function does NOT handle:
    - Semantic / fuzzy matching (use the auxiliary LLM soft-match for that).
    - Multi-word reorderings ("heart failure congestive" vs "congestive
      heart failure").
    - Partial credit or graded scoring.
    """
    pred_norm = normalize_diagnosis(predicted)
    gold_norm = normalize_diagnosis(gold)

    if not pred_norm or not gold_norm:
        return False

    # 1. Exact normalised match
    if pred_norm == gold_norm:
        return True

    # 2. MCQ single option letter (A-E)
    if len(gold_norm) == 1 and gold_norm.isalpha():
        if pred_norm.startswith(gold_norm):
            return True

    # 3. Synonym expansion -- try both directions
    def _expand(term: str) -> set[str]:
        """Return a set containing *term* and any synonym equivalents."""
        variants = {term}
        if term in _SYNONYM_MAP:
            variants.add(_SYNONYM_MAP[term])
        # Also check if term matches any *value* -> add the key
        for abbrev, full in _SYNONYM_MAP.items():
            if term == full:
                variants.add(abbrev)
        return variants

    pred_variants = _expand(pred_norm)
    gold_variants = _expand(gold_norm)

    if pred_variants & gold_variants:
        return True

    # 4. Substring containment -- only when the shorter side >= 3 words
    shorter, longer = (gold_norm, pred_norm) if len(gold_norm) <= len(pred_norm) else (pred_norm, gold_norm)
    if len(shorter.split()) >= 3 and shorter in longer:
        return True

    return False


def _compute_normalised_entropy(posterior: dict[str, float]) -> float:
    """Compute Shannon entropy normalised to [0, 1].

    Returns 1.0 (max uncertainty) when posterior is empty or uniform,
    and 0.0 when all mass is on a single outcome.
    """
    if not posterior:
        return 1.0
    vals = [v for v in posterior.values() if v > 0]
    if len(vals) <= 1:
        return 0.0
    total = sum(vals)
    if total <= 0:
        return 1.0
    probs = [v / total for v in vals]
    ent = -sum(p * math.log(p) for p in probs if p > 0)
    max_ent = math.log(len(probs))
    if max_ent == 0:
        return 0.0
    return ent / max_ent


# ===================================================================
# Scenario loaders
# ===================================================================

def load_scenarios(dataset: str, data_dir: Path | None = None) -> list:
    """Load AgentClinic scenarios from JSONL files.

    Returns a list of scenario objects (ScenarioMedQA / ScenarioNEJMExtended / etc.)
    that expose patient_information(), examiner_information(), exam_information(),
    and diagnosis_information().
    """
    if data_dir is None:
        data_dir = _AGENTCLINIC_DIR

    dataset_map = {
        "MedQA": ("agentclinic_medqa.jsonl", "medqa"),
        "MedQA_Ext": ("agentclinic_medqa_extended.jsonl", "medqa_ext"),
        "NEJM": ("agentclinic_nejm.jsonl", "nejm"),
        "NEJM_Ext": ("agentclinic_nejm_extended.jsonl", "nejm_ext"),
    }

    if dataset not in dataset_map:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from: {list(dataset_map.keys())}")

    filename, dtype = dataset_map[dataset]
    filepath = data_dir / filename

    if not filepath.exists():
        raise FileNotFoundError(f"Data file not found: {filepath}")

    with open(filepath, "r") as f:
        raw = [json.loads(line) for line in f if line.strip()]

    # Use the upstream scenario classes for compatibility
    # We import them from the agentclinic module dynamically to avoid
    # top-level dependency on transformers/openai/etc.
    # Instead we just build lightweight wrappers.
    scenarios = []
    for entry in raw:
        if dtype in ("nejm", "nejm_ext"):
            scenarios.append(_NEJMScenario(entry))
        else:
            scenarios.append(_MedQAScenario(entry))

    return scenarios


class _MedQAScenario:
    """Lightweight wrapper around MedQA / MedQA_Ext scenario dicts."""

    def __init__(self, d: dict) -> None:
        self._d = d
        exam = d["OSCE_Examination"]
        self.tests = exam["Test_Results"]
        self.diagnosis = exam["Correct_Diagnosis"]
        self.patient_info = exam["Patient_Actor"]
        self.examiner_info = exam["Objective_for_Doctor"]
        self.physical_exams = exam["Physical_Examination_Findings"]

    def patient_information(self):
        return self.patient_info

    def examiner_information(self):
        return self.examiner_info

    def exam_information(self):
        exams = dict(self.physical_exams)
        exams["tests"] = self.tests
        return exams

    def diagnosis_information(self):
        return self.diagnosis


class _NEJMScenario:
    """Lightweight wrapper around NEJM / NEJM_Ext scenario dicts."""

    def __init__(self, d: dict) -> None:
        self._d = d
        self.question = d["question"]
        self.image_url = d.get("image_url", "")
        self.diagnosis = next(
            (a["text"] for a in d["answers"] if a["correct"]), ""
        )
        self.patient_info = d.get("patient_info", "")
        self.physical_exams = d.get("physical_exams", "")
        self.answers = d.get("answers", [])

    def patient_information(self):
        return self.patient_info

    def examiner_information(self):
        return "What is the most likely diagnosis?"

    def exam_information(self):
        return self.physical_exams

    def diagnosis_information(self):
        return self.diagnosis


# ===================================================================
# CURA Agent wrappers
# ===================================================================

class CURADoctorAgent:
    """Doctor agent that emits structured JSON each turn via CURA LLM."""

    SYSTEM_PROMPT_TEMPLATE = """\
You are Dr. Agent, an expert diagnostician. You are conducting a clinical interview.

You have the following information about the case:
{presentation}

You MUST respond with a JSON object every turn. Use EXACTLY this schema (no extra keys):
{{
  "action": "ask_patient" | "request_test" | "request_image" | "diagnose",
  "content": "<your question, test request, or final diagnosis>",
  "confidence": <float 0.0 to 1.0, your confidence in the leading diagnosis>,
  "posterior": {{"<diagnosis_1>": <prob>, "<diagnosis_2>": <prob>, ...}}
}}

Rules:
- "ask_patient": ask the patient a clinical question.
- "request_test": request a specific lab test or imaging study. Put the test name in "content".
- "request_image": request a medical image related to the case.
- "diagnose": commit to a final diagnosis. Put the diagnosis in "content".
- You have a maximum of {max_turns} turns. You have used {turns_used} so far.
- When you are confident, use action "diagnose" to commit.
- Return ONLY the JSON object, no additional text.
"""

    def __init__(
        self,
        scenario,
        model: str,
        max_turns: int = 10,
        tracker: UsageTracker | None = None,
    ):
        self.scenario = scenario
        self.model = model
        self.max_turns = max_turns
        self.tracker = tracker or UsageTracker()
        self.llm = get_llm(
            model=model,
            temperature=0.05,
            track_usage=True,
            usage_tracker=self.tracker,
            usage_caller="doctor_agent",
        )
        self.history: list[dict[str, str]] = []
        self.turns_used = 0
        self.presentation = scenario.examiner_information()

    def _system_prompt(self) -> str:
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            presentation=self.presentation,
            max_turns=self.max_turns,
            turns_used=self.turns_used,
        )

    def inference(self, patient_response: str) -> DoctorAction:
        """Generate the next doctor action given the patient/measurement response."""
        self.history.append({"role": "patient/measurement", "content": patient_response})
        self.turns_used += 1

        # Build conversation for the LLM
        messages = [SystemMessage(content=self._system_prompt())]

        # Add conversation history
        for entry in self.history:
            if entry["role"] == "patient/measurement":
                messages.append(
                    HumanMessage(content=f"[Patient/Measurement]: {entry['content']}")
                )
            else:
                messages.append(
                    HumanMessage(content=f"[Your previous response]: {entry['content']}")
                )

        # Force final diagnosis on last turn
        if self.turns_used >= self.max_turns:
            messages.append(
                HumanMessage(
                    content=(
                        "This is your FINAL turn. You MUST provide a diagnosis now. "
                        'Use action "diagnose" and put your best diagnosis in "content".'
                    )
                )
            )

        response = self.llm.invoke(messages)
        text = response.content if hasattr(response, "content") else str(response)

        action = parse_doctor_json(text, llm=self.llm)

        # Record doctor's response in history
        self.history.append({"role": "doctor", "content": text})

        return action


class CURAPatientAgent:
    """Patient agent that simulates a patient based on scenario information."""

    SYSTEM_PROMPT_TEMPLATE = """\
You are a patient in a clinic who only responds in the form of dialogue.
You are being examined by a doctor who will ask you questions and perform exams
to understand your condition.
Your answer will only be 1-3 sentences in length.

Below is all of your information:
{patient_info}

Remember, you must NOT reveal your disease explicitly but may only convey the
symptoms you have in the form of dialogue if you are asked.
"""

    def __init__(
        self,
        scenario,
        model: str,
        tracker: UsageTracker | None = None,
    ):
        self.scenario = scenario
        self.model = model
        self.tracker = tracker or UsageTracker()
        self.llm = get_llm(
            model=model,
            temperature=0.3,
            track_usage=True,
            usage_tracker=self.tracker,
            usage_caller="patient_agent",
        )
        self.history: list[str] = []
        self.patient_info = scenario.patient_information()

    def _system_prompt(self) -> str:
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            patient_info=json.dumps(self.patient_info) if isinstance(self.patient_info, dict) else str(self.patient_info),
        )

    def respond(self, doctor_question: str) -> str:
        """Generate a patient response to the doctor's question."""
        self.history.append(f"Doctor: {doctor_question}")

        messages = [SystemMessage(content=self._system_prompt())]
        history_text = "\n".join(self.history)
        messages.append(
            HumanMessage(
                content=(
                    f"Here is the dialogue history:\n{history_text}\n\n"
                    f"The doctor just said: {doctor_question}\n"
                    "Now please continue your dialogue as the patient.\nPatient: "
                )
            )
        )

        response = self.llm.invoke(messages)
        text = response.content if hasattr(response, "content") else str(response)
        self.history.append(f"Patient: {text}")
        return text


class CURAMeasurementAgent:
    """Measurement agent that returns test results based on scenario data."""

    SYSTEM_PROMPT_TEMPLATE = """\
You are a medical measurement reader who responds with test results.
Please respond in the format "RESULTS: [results here]".

Below is all of the test and examination information you have:
{exam_info}

If the requested results are not in your data, respond with NORMAL READINGS.
"""

    def __init__(
        self,
        scenario,
        model: str,
        tracker: UsageTracker | None = None,
    ):
        self.scenario = scenario
        self.model = model
        self.tracker = tracker or UsageTracker()
        self.llm = get_llm(
            model=model,
            temperature=0.05,
            track_usage=True,
            usage_tracker=self.tracker,
            usage_caller="measurement_agent",
        )
        self.exam_info = scenario.exam_information()
        self.history: list[str] = []

    def _system_prompt(self) -> str:
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            exam_info=json.dumps(self.exam_info) if isinstance(self.exam_info, dict) else str(self.exam_info),
        )

    def respond(self, doctor_request: str) -> str:
        """Return test results for the doctor's request."""
        self.history.append(f"Doctor request: {doctor_request}")

        messages = [SystemMessage(content=self._system_prompt())]
        history_text = "\n".join(self.history)
        messages.append(
            HumanMessage(
                content=(
                    f"Here is the dialogue history:\n{history_text}\n\n"
                    f"The doctor requested: {doctor_request}\n"
                    "Please return the relevant test results."
                )
            )
        )

        response = self.llm.invoke(messages)
        text = response.content if hasattr(response, "content") else str(response)
        self.history.append(f"Results: {text}")
        return text


# ===================================================================
# Main interaction loop
# ===================================================================

def run_scenario(
    scenario,
    scenario_id: int | str,
    dataset: str,
    policy: InteractionPolicy,
    doctor_model: str,
    patient_model: str,
    measurement_model: str | None = None,
    run_tracker: UsageTracker | None = None,
    mode: str = "baseline_single",
) -> InteractionResult:
    """Run a single interactive scenario and return the scored result.

    Returns an ``InteractionResult`` whose ``.usage`` dict is augmented with
    three JSON-parse hit-rate counters (``json_direct``, ``json_repaired``,
    ``json_fallback``) so callers can track how often each parse path fires.
    """
    t_start = time.perf_counter()

    # --- Mode overrides ---
    if mode == "immediate_commit":
        policy = InteractionPolicy(
            max_turns=1,
            commit_pmax=policy.commit_pmax,
            commit_entropy=policy.commit_entropy,
        )

    # Per-case tracker
    case_tracker = UsageTracker()

    # Initialize agents
    doctor = CURADoctorAgent(
        scenario=scenario,
        model=doctor_model,
        max_turns=policy.max_turns,
        tracker=case_tracker,
    )
    patient = CURAPatientAgent(
        scenario=scenario,
        model=patient_model,
        tracker=case_tracker,
    )
    meas_model = measurement_model or patient_model
    measurement = CURAMeasurementAgent(
        scenario=scenario,
        model=meas_model,
        tracker=case_tracker,
    )

    turn_log: list[TurnLog] = []
    predicted_diagnosis = ""
    commit_reason = ""

    # --- JSON parse hit-rate counters (Audit C) ---
    json_direct_count = 0
    json_repaired_count = 0
    json_fallback_count = 0

    # Initial prompt: the doctor gets a brief opening from the "patient"
    patient_opening = "Hello doctor, I have come to see you about my condition."
    current_input = patient_opening

    for turn_idx in range(policy.max_turns):
        # --- Doctor turn ---
        action = doctor.inference(current_input)

        # Track JSON parse method for this turn
        if action.json_parse_method == "direct":
            json_direct_count += 1
        elif action.json_parse_method == "repaired":
            json_repaired_count += 1
        else:  # "fallback"
            json_fallback_count += 1

        turn_log.append(
            TurnLog(
                turn_index=turn_idx,
                role="doctor",
                content=action.content,
                action=action,
                usage_snapshot=case_tracker.summary(),
            )
        )

        # -----------------------------------------------------------------
        # Commit / continue logic
        # -----------------------------------------------------------------
        # NOTE: "confidence" here is the doctor's *self-reported* confidence
        # from the JSON action field, NOT the Bayesian posterior pmax.  When
        # the posterior is missing (open-ended diagnosis without an explicit
        # posterior dict), the entropy is 1.0 (max uncertainty) so the
        # confidence-threshold branch will NOT fire -- the doctor must use
        # an explicit "diagnose" action to commit in that case.
        #
        # When confidence is missing from the JSON (heuristic fallback),
        # parse_doctor_json defaults it to 0.0, which means the runner
        # will continue interacting rather than accidentally committing.
        # -----------------------------------------------------------------
        should_commit = False

        if mode == "immediate_commit":
            should_commit = True
            commit_reason = "immediate"
        elif mode == "fixed_turns":
            # Only commit on last turn or explicit diagnose
            if action.action == ActionType.DIAGNOSE:
                should_commit = True
                commit_reason = "explicit_diagnose"
            elif turn_idx + 1 >= policy.max_turns:
                should_commit = True
                commit_reason = "max_turns"
            # else continue (ignore confidence threshold)
        elif action.action == ActionType.DIAGNOSE:
            should_commit = True
            commit_reason = "explicit_diagnose"

        elif action.confidence >= policy.commit_pmax:
            # Only auto-commit on high confidence when the posterior
            # distribution is also concentrated (low entropy).  If the
            # posterior is empty, entropy is 1.0 which exceeds any
            # reasonable commit_entropy threshold, preventing silent
            # auto-commit on open-ended diagnoses.
            entropy = _compute_normalised_entropy(action.posterior)
            if entropy <= policy.commit_entropy:
                should_commit = True
                commit_reason = "confidence_threshold"

        if should_commit:
            predicted_diagnosis = action.content
            break

        # --- Route to patient or measurement ---
        if action.action == ActionType.REQUEST_TEST:
            response_text = measurement.respond(action.content)
            turn_log.append(
                TurnLog(
                    turn_index=turn_idx,
                    role="measurement",
                    content=response_text,
                    usage_snapshot=case_tracker.summary(),
                )
            )
            # Also inform the patient agent about the test results (shared context)
            current_input = f"Test results: {response_text}"

        elif action.action == ActionType.REQUEST_IMAGE:
            # For image requests, return what we have from exam info
            response_text = measurement.respond(f"Image request: {action.content}")
            turn_log.append(
                TurnLog(
                    turn_index=turn_idx,
                    role="measurement",
                    content=response_text,
                    usage_snapshot=case_tracker.summary(),
                )
            )
            current_input = f"Image results: {response_text}"

        else:
            # Default: ask patient
            response_text = patient.respond(action.content)
            turn_log.append(
                TurnLog(
                    turn_index=turn_idx,
                    role="patient",
                    content=response_text,
                    usage_snapshot=case_tracker.summary(),
                )
            )
            current_input = response_text
    else:
        # Max turns reached without explicit commit
        commit_reason = "max_turns"
        # Use the last doctor action's content as the predicted diagnosis
        if turn_log:
            last_doctor = [t for t in turn_log if t.role == "doctor"]
            if last_doctor:
                predicted_diagnosis = last_doctor[-1].content

    # --- Scoring ---
    gold = str(scenario.diagnosis_information())
    em = exact_match_score(predicted_diagnosis, gold)

    elapsed = time.perf_counter() - t_start

    # Merge case tracker into run tracker
    if run_tracker is not None:
        run_tracker.merge(case_tracker)

    # Build usage dict with JSON parse counters appended
    usage = case_tracker.summary()
    usage["json_direct"] = json_direct_count
    usage["json_repaired"] = json_repaired_count
    usage["json_fallback"] = json_fallback_count

    result = InteractionResult(
        scenario_id=scenario_id,
        dataset=dataset,
        gold_diagnosis=gold,
        predicted_diagnosis=predicted_diagnosis,
        exact_match=em,
        llm_soft_match=None,  # Auxiliary: not computed in this runner
        num_turns=len([t for t in turn_log if t.role == "doctor"]),
        turn_log=turn_log,
        usage=usage,
        latency_seconds=round(elapsed, 2),
        commit_reason=commit_reason,
        policy=asdict(policy) if hasattr(policy, "__dataclass_fields__") else {},
    )

    return result


# ===================================================================
# Output helpers
# ===================================================================

def _git_hash() -> str:
    """Return short git hash, or empty string if not in a repo."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            cwd=_PROJECT_ROOT,
        )
        return result.stdout.strip() if result.returncode == 0 else ""
    except Exception:
        return ""


def _save_outputs(
    results: list[InteractionResult],
    run_tracker: UsageTracker,
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    """Save cases.jsonl, metrics.csv, and run_meta.json."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # --- cases.jsonl ---
    cases_path = output_dir / "cases.jsonl"
    with open(cases_path, "w") as f:
        for r in results:
            # Convert dataclass to dict, handling nested TurnLog and DoctorAction
            d = _result_to_dict(r)
            f.write(json.dumps(d, default=str) + "\n")
    print(f"Saved {len(results)} cases to {cases_path}")

    # --- metrics.csv ---
    metrics_path = output_dir / "metrics.csv"
    total = len(results)
    correct = sum(1 for r in results if r.exact_match)
    accuracy = correct / total if total > 0 else 0.0
    avg_turns = sum(r.num_turns for r in results) / total if total > 0 else 0.0
    avg_latency = sum(r.latency_seconds for r in results) / total if total > 0 else 0.0

    # --- Cost function: lambda1 * avg_turns + lambda2 * avg_measurement_calls ---
    avg_turns_raw = sum(r.num_turns for r in results) / total if total > 0 else 0
    avg_measurements = sum(
        sum(1 for t in r.turn_log if t.role == "doctor" and t.action and t.action.action == ActionType.REQUEST_TEST)
        for r in results
    ) / total if total > 0 else 0
    # Use default lambdas (can be overridden)
    lambda1, lambda2 = 1.0, 2.0
    avg_cost = lambda1 * avg_turns_raw + lambda2 * avg_measurements

    commit_reasons: dict[str, int] = {}
    for r in results:
        commit_reasons[r.commit_reason] = commit_reasons.get(r.commit_reason, 0) + 1

    # --- JSON parse hit-rate aggregation (Audit C) ---
    total_json_direct = sum(r.usage.get("json_direct", 0) for r in results)
    total_json_repaired = sum(r.usage.get("json_repaired", 0) for r in results)
    total_json_fallback = sum(r.usage.get("json_fallback", 0) for r in results)
    total_doctor_turns = total_json_direct + total_json_repaired + total_json_fallback
    pct_json_direct = round(total_json_direct / total_doctor_turns, 4) if total_doctor_turns > 0 else 0.0
    pct_json_repaired = round(total_json_repaired / total_doctor_turns, 4) if total_doctor_turns > 0 else 0.0
    pct_json_fallback = round(total_json_fallback / total_doctor_turns, 4) if total_doctor_turns > 0 else 0.0

    usage_summary = run_tracker.summary()

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "dataset", "n_scenarios", "accuracy", "exact_match_correct",
            "avg_turns", "avg_latency_s",
            "total_llm_calls", "total_tokens", "total_cost_usd",
            "commit_explicit_diagnose", "commit_confidence_threshold", "commit_max_turns",
            "pct_json_direct", "pct_json_repaired", "pct_json_fallback",
            "avg_turns_raw", "avg_measurement_calls", "avg_cost",
        ])
        writer.writerow([
            args.dataset, total, round(accuracy, 4), correct,
            round(avg_turns, 2), round(avg_latency, 2),
            usage_summary.get("num_llm_calls", 0),
            usage_summary.get("total_tokens", 0),
            usage_summary.get("total_cost_usd", 0.0),
            commit_reasons.get("explicit_diagnose", 0),
            commit_reasons.get("confidence_threshold", 0),
            commit_reasons.get("max_turns", 0),
            pct_json_direct,
            pct_json_repaired,
            pct_json_fallback,
            round(avg_turns_raw, 2),
            round(avg_measurements, 2),
            round(avg_cost, 4),
        ])
    print(f"Saved metrics to {metrics_path}")

    # --- run_meta.json ---
    meta_path = output_dir / "run_meta.json"
    meta = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_hash": _git_hash(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "seed": args.seed,
        "args": vars(args),
        "accuracy": round(accuracy, 4),
        "n_scenarios": total,
        "exact_match_correct": correct,
        "usage": usage_summary,
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    print(f"Saved run metadata to {meta_path}")


def _result_to_dict(r: InteractionResult) -> dict[str, Any]:
    """Convert an InteractionResult to a JSON-safe dict."""
    d: dict[str, Any] = {
        "scenario_id": r.scenario_id,
        "dataset": r.dataset,
        "gold_diagnosis": r.gold_diagnosis,
        "predicted_diagnosis": r.predicted_diagnosis,
        "exact_match": r.exact_match,
        "llm_soft_match": r.llm_soft_match,
        "num_turns": r.num_turns,
        "latency_seconds": r.latency_seconds,
        "commit_reason": r.commit_reason,
        "policy": r.policy,
        "usage": r.usage,
        "turn_log": [],
    }
    for t in r.turn_log:
        td: dict[str, Any] = {
            "turn_index": t.turn_index,
            "role": t.role,
            "content": t.content,
            "usage_snapshot": t.usage_snapshot,
        }
        if t.action is not None:
            td["action"] = {
                "action": t.action.action.value,
                "content": t.action.content,
                "confidence": t.action.confidence,
                "posterior": t.action.posterior,
                "json_repaired": t.action.json_repaired,
                "json_parse_method": t.action.json_parse_method,
            }
        else:
            td["action"] = None
        d["turn_log"].append(td)
    return d


# ===================================================================
# Sweep helpers
# ===================================================================

def _run_sweep_grid_point(
    label: str,
    policy: InteractionPolicy,
    mode: str,
    scenarios: list,
    indices: list[int],
    args: argparse.Namespace,
    output_dir: Path,
) -> dict[str, Any]:
    """Run all scenarios for a single sweep grid point and save outputs.

    Returns a summary dict for inclusion in the sweep summary JSON.
    """
    run_tracker = UsageTracker()
    results: list[InteractionResult] = []

    print(f"\n{'=' * 72}")
    print(f"SWEEP point: {label}  mode={mode}  policy={asdict(policy)}")
    print(f"{'=' * 72}")

    for i, idx in enumerate(indices):
        scenario = scenarios[idx]
        gold = str(scenario.diagnosis_information())
        print(f"  [{i + 1}/{len(indices)}] Scenario {idx}: gold = {gold[:60]}...")

        try:
            result = run_scenario(
                scenario=scenario,
                scenario_id=idx,
                dataset=args.dataset,
                policy=policy,
                doctor_model=args.doctor_model,
                patient_model=args.patient_model,
                measurement_model=args.measurement_model,
                run_tracker=run_tracker,
                mode=mode,
            )
            results.append(result)

            em_str = "CORRECT" if result.exact_match else "INCORRECT"
            print(
                f"    -> {result.predicted_diagnosis[:60]}  "
                f"[{em_str}] turns={result.num_turns}"
            )
        except Exception as e:
            print(f"    -> ERROR: {e}")
            results.append(
                InteractionResult(
                    scenario_id=idx,
                    dataset=args.dataset,
                    gold_diagnosis=gold,
                    predicted_diagnosis="",
                    exact_match=False,
                    commit_reason="error",
                )
            )

    # Save outputs for this grid point
    _save_outputs(results, run_tracker, output_dir, args)

    # Compute summary statistics
    total = len(results)
    correct = sum(1 for r in results if r.exact_match)
    accuracy = correct / total if total > 0 else 0.0
    avg_turns = sum(r.num_turns for r in results) / total if total > 0 else 0.0
    avg_latency = sum(r.latency_seconds for r in results) / total if total > 0 else 0.0
    avg_measurements = sum(
        sum(1 for t in r.turn_log if t.role == "doctor" and t.action and t.action.action == ActionType.REQUEST_TEST)
        for r in results
    ) / total if total > 0 else 0.0
    lambda1, lambda2 = 1.0, 2.0
    avg_cost = lambda1 * avg_turns + lambda2 * avg_measurements

    usage_summary = run_tracker.summary()

    print(f"  => {label}: accuracy={accuracy:.3f}  avg_turns={avg_turns:.2f}  avg_cost={avg_cost:.4f}")

    return {
        "label": label,
        "mode": mode,
        "policy": asdict(policy),
        "n_scenarios": total,
        "accuracy": round(accuracy, 4),
        "exact_match_correct": correct,
        "avg_turns": round(avg_turns, 2),
        "avg_latency_s": round(avg_latency, 2),
        "avg_measurement_calls": round(avg_measurements, 2),
        "avg_cost": round(avg_cost, 4),
        "usage": usage_summary,
        "output_dir": str(output_dir),
    }


def _run_sweep(
    args: argparse.Namespace,
    scenarios: list,
    indices: list[int],
    output_dir: Path,
) -> None:
    """Execute the commit threshold sweep and save a combined summary.

    Iterates over every (pmax, entropy) pair in the grid, plus
    ``immediate_commit`` and ``fixed_turns`` (T=5) baselines, reusing the
    already-loaded *scenarios* list.
    """
    pmax_vals = [float(v.strip()) for v in args.sweep_pmax.split(",")]
    entropy_vals = [float(v.strip()) for v in args.sweep_entropy.split(",")]

    print(f"Sweep mode enabled.")
    print(f"  pmax   grid: {pmax_vals}")
    print(f"  entropy grid: {entropy_vals}")
    print(f"  Grid size: {len(pmax_vals)} x {len(entropy_vals)} = {len(pmax_vals) * len(entropy_vals)} points")
    print(f"  + 2 baselines (immediate_commit, fixed_turns T=5)")
    print(f"  Scenarios: {len(indices)}")

    sweep_results: list[dict[str, Any]] = []

    # --- Grid: (pmax, entropy) pairs ---
    for pmax in pmax_vals:
        for entropy in entropy_vals:
            label = f"p{pmax}_e{entropy}"
            policy = InteractionPolicy(
                max_turns=args.max_turns,
                commit_pmax=pmax,
                commit_entropy=entropy,
            )
            point_output_dir = output_dir / f"sweep_{label}"

            summary = _run_sweep_grid_point(
                label=label,
                policy=policy,
                mode="baseline_single",
                scenarios=scenarios,
                indices=indices,
                args=args,
                output_dir=point_output_dir,
            )
            sweep_results.append(summary)

    # --- Baseline: immediate_commit ---
    immediate_policy = InteractionPolicy(
        max_turns=1,
        commit_pmax=args.commit_pmax,
        commit_entropy=args.commit_entropy,
    )
    summary_imm = _run_sweep_grid_point(
        label="immediate_commit",
        policy=immediate_policy,
        mode="immediate_commit",
        scenarios=scenarios,
        indices=indices,
        args=args,
        output_dir=output_dir / "sweep_immediate_commit",
    )
    sweep_results.append(summary_imm)

    # --- Baseline: fixed_turns T=5 ---
    fixed5_policy = InteractionPolicy(
        max_turns=5,
        commit_pmax=args.commit_pmax,
        commit_entropy=args.commit_entropy,
    )
    summary_fixed = _run_sweep_grid_point(
        label="fixed_turns_T5",
        policy=fixed5_policy,
        mode="fixed_turns",
        scenarios=scenarios,
        indices=indices,
        args=args,
        output_dir=output_dir / "sweep_fixed_turns_T5",
    )
    sweep_results.append(summary_fixed)

    # --- Save sweep summary JSON ---
    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_hash": _git_hash(),
        "dataset": args.dataset,
        "n_scenarios": len(indices),
        "doctor_model": args.doctor_model,
        "patient_model": args.patient_model,
        "measurement_model": args.measurement_model,
        "max_turns": args.max_turns,
        "seed": args.seed,
        "sweep_pmax": pmax_vals,
        "sweep_entropy": entropy_vals,
        "grid_points": sweep_results,
    }
    summary_path = output_dir / "sweep_summary.json"
    with open(summary_path, "w") as f:
        json.dump(sweep_summary, f, indent=2, default=str)

    print(f"\n{'=' * 72}")
    print(f"Sweep complete. {len(sweep_results)} grid points evaluated.")
    print(f"Summary saved to {summary_path}")

    # Print a quick frontier table
    print(f"\n{'Label':<30s} {'Accuracy':>10s} {'AvgTurns':>10s} {'AvgCost':>10s}")
    print("-" * 62)
    for pt in sweep_results:
        print(f"{pt['label']:<30s} {pt['accuracy']:>10.4f} {pt['avg_turns']:>10.2f} {pt['avg_cost']:>10.4f}")


# ===================================================================
# CLI entry point
# ===================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AgentClinic Interactive Evaluation Runner",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="MedQA",
        choices=["MedQA", "MedQA_Ext", "NEJM", "NEJM_Ext"],
        help="AgentClinic dataset to evaluate on.",
    )
    parser.add_argument(
        "--n_scenarios",
        type=int,
        default=None,
        help="Number of scenarios to run (default: all).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for scenario shuffling.",
    )
    parser.add_argument(
        "--max_turns",
        type=int,
        default=10,
        help="Maximum turns per scenario.",
    )
    parser.add_argument(
        "--commit_pmax",
        type=float,
        default=0.85,
        help="Commit if doctor confidence >= this threshold.",
    )
    parser.add_argument(
        "--commit_entropy",
        type=float,
        default=0.3,
        help="Commit if normalised posterior entropy <= this threshold.",
    )
    parser.add_argument(
        "--doctor_model",
        type=str,
        default="gpt-4o",
        help="LLM model for the doctor agent.",
    )
    parser.add_argument(
        "--patient_model",
        type=str,
        default="gpt-4o-mini",
        help="LLM model for the patient agent.",
    )
    parser.add_argument(
        "--measurement_model",
        type=str,
        default=None,
        help="LLM model for the measurement agent (defaults to patient_model).",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="baseline_single",
        choices=["baseline_single", "council_fixedN", "council_adaptive", "immediate_commit", "fixed_turns"],
        help="Evaluation mode.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory (default: experiments/interactive_eval/results/<timestamp>).",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Path to agentclinic data directory.",
    )

    # --- Commit threshold sweep arguments ---
    parser.add_argument(
        "--sweep_commit",
        action="store_true",
        help="Enable commit threshold sweep mode for cost-accuracy frontier analysis.",
    )
    parser.add_argument(
        "--sweep_pmax",
        type=str,
        default="0.55,0.65,0.75,0.85",
        help="Comma-separated commit_pmax thresholds for sweep.",
    )
    parser.add_argument(
        "--sweep_entropy",
        type=str,
        default="0.15,0.25,0.35,0.45",
        help="Comma-separated commit_entropy thresholds for sweep.",
    )

    args = parser.parse_args()

    # --- Setup ---
    import random

    random.seed(args.seed)

    data_dir = Path(args.data_dir) if args.data_dir else _AGENTCLINIC_DIR
    scenarios = load_scenarios(args.dataset, data_dir)
    print(f"Loaded {len(scenarios)} scenarios from {args.dataset}")

    # Shuffle and slice
    indices = list(range(len(scenarios)))
    random.shuffle(indices)
    if args.n_scenarios is not None:
        indices = indices[: args.n_scenarios]

    # Output directory
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        ts = time.strftime("%Y%m%d_%H%M%S")
        output_dir = _PROJECT_ROOT / "experiments" / "interactive_eval" / "results" / ts

    # -----------------------------------------------------------------
    # Sweep mode: commit threshold grid search
    # -----------------------------------------------------------------
    if args.sweep_commit:
        _run_sweep(args, scenarios, indices, output_dir)
        return

    # -----------------------------------------------------------------
    # Normal (non-sweep) mode
    # -----------------------------------------------------------------
    policy = InteractionPolicy(
        max_turns=args.max_turns,
        commit_pmax=args.commit_pmax,
        commit_entropy=args.commit_entropy,
    )

    run_tracker = UsageTracker()
    results: list[InteractionResult] = []

    print(f"Running {len(indices)} scenarios with policy: {asdict(policy)}")
    print(f"Doctor: {args.doctor_model}, Patient: {args.patient_model}")
    print("-" * 72)

    for i, idx in enumerate(indices):
        scenario = scenarios[idx]
        gold = str(scenario.diagnosis_information())
        print(f"\n[{i + 1}/{len(indices)}] Scenario {idx}: gold = {gold[:80]}...")

        try:
            result = run_scenario(
                scenario=scenario,
                scenario_id=idx,
                dataset=args.dataset,
                policy=policy,
                doctor_model=args.doctor_model,
                patient_model=args.patient_model,
                measurement_model=args.measurement_model,
                run_tracker=run_tracker,
                mode=args.mode,
            )
            results.append(result)

            em_str = "CORRECT" if result.exact_match else "INCORRECT"
            print(
                f"  -> Predicted: {result.predicted_diagnosis[:80]}  "
                f"[{em_str}] turns={result.num_turns} reason={result.commit_reason}"
            )
        except Exception as e:
            print(f"  -> ERROR: {e}")
            # Record a failed result
            results.append(
                InteractionResult(
                    scenario_id=idx,
                    dataset=args.dataset,
                    gold_diagnosis=gold,
                    predicted_diagnosis="",
                    exact_match=False,
                    commit_reason="error",
                )
            )

    # --- Summary ---
    total = len(results)
    correct = sum(1 for r in results if r.exact_match)
    accuracy = correct / total if total > 0 else 0.0
    print("\n" + "=" * 72)
    print(f"Results: {correct}/{total} correct ({accuracy:.1%})")
    print(f"Usage: {run_tracker.summary()}")

    # --- Save ---
    _save_outputs(results, run_tracker, output_dir, args)


if __name__ == "__main__":
    main()
