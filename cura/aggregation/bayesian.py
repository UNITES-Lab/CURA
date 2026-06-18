"""
Bayesian Belief Aggregation for Expert Opinions.

Aggregates multiple expert opinions into a single clinical recommendation
using Bayesian inference in log-space for numerical stability.

Math (log-space):
    For each choice c:
        log_post[c] = log(1/K) + sum_i [ w_i * log(P(o_i|c)) ]
    where:
        P(o_i|c) = confidence_i         if expert i chose c
        P(o_i|c) = (1 - confidence_i) / (K - 1)   otherwise
    Normalize via log-sum-exp.
    Uncertainty = -sum P(c)*log(P(c)) / log(K)   (normalized Shannon entropy)
"""

import math
import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional


# =============================================================================
# Configuration
# =============================================================================

BAYESIAN_AGGREGATION_ENABLED: bool = os.getenv(
    "BAYESIAN_AGGREGATION_ENABLED", "false"
).lower() == "true"

BAYESIAN_DEFAULT_CONFIDENCE: float = float(
    os.getenv("BAYESIAN_DEFAULT_CONFIDENCE", "0.7")
)

BAYESIAN_PRIOR_TYPE: str = os.getenv("BAYESIAN_PRIOR_TYPE", "uniform")


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class ExpertOpinion:
    """A single expert's extracted opinion."""
    expert_name: str
    chosen_answer: str
    confidence: float
    weight: float = 1.0
    raw_response: str = ""
    extraction_method: str = "default"


@dataclass
class BayesianResult:
    """Result of Bayesian aggregation over expert opinions."""
    question: str
    selected_answer: str
    posterior_probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0
    uncertainty: float = 0.0
    expert_opinions: list[ExpertOpinion] = field(default_factory=list)
    safety_flag: bool = False
    safety_concern: str = ""
    num_experts: int = 0


# =============================================================================
# Confidence Extractor
# =============================================================================

class ConfidenceExtractor:
    """
    Extracts answer choice and confidence from expert text responses.

    Uses regex patterns first, then falls back to LLM-based extraction.
    """

    def __init__(self, llm=None, default_confidence: float = BAYESIAN_DEFAULT_CONFIDENCE):
        self.llm = llm
        self.default_confidence = default_confidence

    def extract_answer_and_confidence(
        self,
        response: str,
        choices: list[str],
    ) -> tuple[str, float, str]:
        """
        Extract the chosen answer and confidence from a response.

        Args:
            response: Expert's text response
            choices: Available answer choices (e.g., ["A", "B", "C", "D"])

        Returns:
            Tuple of (answer, confidence, extraction_method)
        """
        # Try regex extraction first
        answer, confidence = self._extract_via_regex(response, choices)
        if answer is not None:
            return answer, confidence, "regex"

        # Try LLM-based extraction as fallback
        if self.llm is not None:
            answer, confidence = self._extract_via_llm(response, choices)
            if answer is not None:
                return answer, confidence, "llm"

        # Final fallback: return empty answer so this opinion is effectively neutral
        return "", self.default_confidence, "fallback"

    def _extract_via_regex(
        self,
        response: str,
        choices: list[str],
    ) -> tuple[str | None, float]:
        """
        Extract answer and confidence using regex patterns.

        Patterns tried (on markdown-stripped text):
        1. "FINAL ANSWER: [X]" or "FINAL ANSWER: X"
        2. "Correct Answer: X" or "The correct answer is X"
        3. "Answer: X" or "answer: X"
        4. "X) answer text" at start of line (bold answer format)
        5. Standalone choice letter at end of response
        6. Confidence percentage: "confidence: 85%", "85% confident"

        Args:
            response: Expert's text response
            choices: Available answer choices

        Returns:
            (answer, confidence) or (None, 0.0) if extraction fails
        """
        answer = None
        confidence = self.default_confidence

        # Strip markdown bold markers so patterns work on clean text
        clean = response.replace("**", "")

        # Build choice pattern for matching
        choices_upper = [c.upper() for c in choices]
        choice_pattern = "|".join(re.escape(c) for c in choices_upper)

        # Pattern 1: "FINAL ANSWER: [X]" or "FINAL ANSWER: X"
        pattern1 = rf"FINAL\s+ANSWER\s*:\s*\[?\s*({choice_pattern})\s*\]?"
        match = re.search(pattern1, clean.upper())
        if match:
            answer = match.group(1).upper()

        # Pattern 2: "Correct Answer: X" or "The correct answer is X"
        if answer is None:
            pattern2 = rf"correct\s+answer\s*(?:is\s*:?|:)\s*\[?\s*({choice_pattern})\b"
            match = re.search(pattern2, clean, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()

        # Pattern 3: "Answer: X" or "My answer: X"
        if answer is None:
            pattern3 = rf"(?:my\s+)?answer\s*:\s*\[?\s*({choice_pattern})\b"
            match = re.search(pattern3, clean, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()

        # Pattern 3b: "The answer is X" or "answer is X"
        if answer is None:
            pattern3b = rf"(?:the\s+)?answer\s+is\s+({choice_pattern})\b"
            match = re.search(pattern3b, clean, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()

        # Pattern 4: "Option X" or "Letter: X"
        if answer is None:
            pattern4 = rf"(?:option|letter)\s*:?\s*({choice_pattern})\b"
            match = re.search(pattern4, clean, re.IGNORECASE)
            if match:
                answer = match.group(1).upper()

        # Pattern 5: "X) answer text" at start of a line (bold answer format)
        if answer is None:
            pattern5 = rf"(?:^|\n)\s*({choice_pattern})\)\s+\S"
            match = re.search(pattern5, clean, re.IGNORECASE | re.MULTILINE)
            if match:
                answer = match.group(1).upper()

        # Pattern 6: Standalone choice letter at end of response
        if answer is None:
            pattern6 = rf"(?:^|\n)\s*\(?({choice_pattern})\)?\s*$"
            match = re.search(pattern6, clean.strip(), re.IGNORECASE | re.MULTILINE)
            if match:
                answer = match.group(1).upper()

        # Extract confidence percentage from the LAST 300 characters only
        # to avoid picking up percentages from cited document text (e.g., "85% of patients...")
        conf_text = clean[-300:] if len(clean) > 300 else clean
        conf_patterns = [
            r"confidence\s*[:\-]?\s*(\d{1,3})\s*%",
            r"(\d{1,3})\s*%\s*confiden",
            r"confidence\s+(?:level\s+)?(?:of\s+)?(\d{1,3})\s*%",
        ]
        for cp in conf_patterns:
            match = re.search(cp, conf_text, re.IGNORECASE)
            if match:
                conf_val = int(match.group(1))
                if 0 <= conf_val <= 100:
                    confidence = conf_val / 100.0
                break

        if answer is not None:
            # Normalize to match the original choice casing
            for c in choices:
                if c.upper() == answer:
                    answer = c
                    break

        return answer, confidence

    def _extract_via_llm(
        self,
        response: str,
        choices: list[str],
    ) -> tuple[str | None, float]:
        """
        Extract answer and confidence using LLM as fallback.

        Args:
            response: Expert's text response
            choices: Available answer choices

        Returns:
            (answer, confidence) or (None, 0.0) if extraction fails
        """
        from langchain_core.messages import HumanMessage, SystemMessage

        choices_str = ", ".join(choices)
        prompt = f"""Extract the chosen answer and confidence from this expert response.

Available choices: {choices_str}

Expert response:
{response[:1500]}

Respond EXACTLY in this format (nothing else):
ANSWER: <one of {choices_str}>
CONFIDENCE: <number between 0 and 1>"""

        try:
            messages = [
                SystemMessage(content="You extract answers from text. Be precise."),
                HumanMessage(content=prompt),
            ]
            result = self.llm.invoke(messages)
            text = result.content.strip()

            # Parse ANSWER
            answer_match = re.search(r"ANSWER\s*:\s*(\S+)", text, re.IGNORECASE)
            conf_match = re.search(r"CONFIDENCE\s*:\s*([\d.]+)", text, re.IGNORECASE)

            answer = None
            confidence = self.default_confidence

            if answer_match:
                extracted = answer_match.group(1).strip().upper()
                for c in choices:
                    if c.upper() == extracted:
                        answer = c
                        break

            if conf_match:
                try:
                    conf_val = float(conf_match.group(1))
                    if 0.0 <= conf_val <= 1.0:
                        confidence = conf_val
                    elif 0 < conf_val <= 100:
                        confidence = conf_val / 100.0
                except ValueError:
                    pass

            return answer, confidence

        except Exception:
            return None, self.default_confidence


# =============================================================================
# Bayesian Aggregator
# =============================================================================

class BayesianAggregator:
    """
    Aggregates expert opinions using Bayesian inference.

    Computes posterior probabilities over answer choices by treating
    each expert opinion as evidence, weighted by the expert's assigned
    weight and extracted confidence.
    """

    def __init__(
        self,
        llm=None,
        default_confidence: float = BAYESIAN_DEFAULT_CONFIDENCE,
        prior_type: str = BAYESIAN_PRIOR_TYPE,
    ):
        self.extractor = ConfidenceExtractor(
            llm=llm,
            default_confidence=default_confidence,
        )
        self.default_confidence = default_confidence
        self.prior_type = prior_type

    def aggregate(
        self,
        discussion_result: dict[str, Any],
        choices: list[str],
        expert_weights: dict[str, float] | None = None,
    ) -> BayesianResult:
        """
        Aggregate expert opinions into a Bayesian result.

        Includes moderator synthesis as a high-weight opinion to prevent
        cases where the moderator corrects expert errors but Bayesian
        aggregation overrides the correction.

        Args:
            discussion_result: Output from ExpertPanel.discuss()
            choices: Available answer choices (e.g., ["A", "B", "C", "D"])
            expert_weights: Optional override for expert weights

        Returns:
            BayesianResult with posterior probabilities and selected answer
        """
        # Extract opinions
        opinions = self._extract_opinions(discussion_result, choices, expert_weights)

        # Extract moderator answer
        synthesis = discussion_result.get("synthesis", "")
        mod_answer = None
        mod_confidence = self.default_confidence
        if synthesis:
            mod_answer, mod_confidence, mod_method = self.extractor.extract_answer_and_confidence(
                synthesis, choices,
            )

        # Check if all experts agree on the same answer
        expert_answers = [op.chosen_answer for op in opinions if op.chosen_answer]
        experts_unanimous = len(set(expert_answers)) == 1 and len(expert_answers) > 0

        if experts_unanimous and mod_answer and mod_answer == expert_answers[0]:
            # All experts AND moderator agree — Bayesian adds confidence boost
            # Use high confidence for the unanimous answer
            unanimous_answer = expert_answers[0]
            avg_conf = sum(op.confidence for op in opinions) / len(opinions)
            boosted_conf = min(avg_conf * 1.05, 0.99)  # Slight confidence boost
            for op in opinions:
                op.confidence = boosted_conf
        elif mod_answer:
            # Experts disagree or moderator disagrees — include moderator as
            # a weighted voice to break ties and correct errors
            avg_weight = sum(op.weight for op in opinions) / max(len(opinions), 1)
            # When experts disagree with moderator, give moderator strong weight
            # (moderator has seen all expert reasoning and done synthesis)
            moderator_weight = avg_weight * 1.5
            opinions.append(ExpertOpinion(
                expert_name="Moderator",
                chosen_answer=mod_answer,
                confidence=mod_confidence,
                weight=moderator_weight,
                raw_response=synthesis[:500],
                extraction_method=f"moderator_{mod_method}",
            ))

        # Compute posterior
        posterior = self._compute_posterior(opinions, choices)

        # Select best answer
        selected_answer = max(posterior, key=posterior.get) if posterior else ""

        # Compute uncertainty
        uncertainty = self._compute_uncertainty(posterior)

        # Check safety
        safety_flag, safety_concern = self._check_safety_flag(discussion_result)

        return BayesianResult(
            question=discussion_result.get("question", ""),
            selected_answer=selected_answer,
            posterior_probabilities=posterior,
            confidence=posterior.get(selected_answer, 0.0),
            uncertainty=uncertainty,
            expert_opinions=opinions,
            safety_flag=safety_flag,
            safety_concern=safety_concern,
            num_experts=len(opinions),
        )

    def _extract_opinions(
        self,
        discussion_result: dict[str, Any],
        choices: list[str],
        expert_weights: dict[str, float] | None = None,
    ) -> list[ExpertOpinion]:
        """
        Extract structured opinions from discussion result.

        Args:
            discussion_result: Output from ExpertPanel.discuss()
            choices: Available answer choices
            expert_weights: Optional weight overrides

        Returns:
            List of ExpertOpinion objects
        """
        opinions = []

        # Use weights from discussion result if available
        weights = expert_weights or discussion_result.get("expert_weights", {})
        default_confidences = discussion_result.get("expert_default_confidences", {})

        original_default_confidence = self.extractor.default_confidence
        try:
            for opinion_dict in discussion_result.get("expert_opinions", []):
                expert_name = opinion_dict.get("expert_name", "Unknown")
                raw_response = opinion_dict.get("response", "")

                # Get weight: from parameter > from discussion result > from opinion dict > default
                weight = weights.get(
                    expert_name,
                    opinion_dict.get("weight", 1.0),
                )

                # Set default confidence for this expert's extractor
                expert_default_conf = default_confidences.get(
                    expert_name,
                    opinion_dict.get("default_confidence", self.default_confidence),
                )
                self.extractor.default_confidence = expert_default_conf

                # Extract answer and confidence
                answer, confidence, method = self.extractor.extract_answer_and_confidence(
                    raw_response, choices,
                )

                opinions.append(ExpertOpinion(
                    expert_name=expert_name,
                    chosen_answer=answer,
                    confidence=confidence,
                    weight=weight,
                    raw_response=raw_response,
                    extraction_method=method,
                ))
        finally:
            self.extractor.default_confidence = original_default_confidence

        return opinions

    def _compute_posterior(
        self,
        opinions: list[ExpertOpinion],
        choices: list[str],
    ) -> dict[str, float]:
        """
        Compute posterior probabilities using log-space Bayesian computation.

        For each choice c:
            log_post[c] = log(1/K) + sum_i [ w_i * log(P(o_i|c)) ]
        where:
            P(o_i|c) = confidence_i              if expert i chose c
            P(o_i|c) = (1 - confidence_i)/(K-1)  otherwise

        Normalize via log-sum-exp.

        Args:
            opinions: List of extracted expert opinions
            choices: Available answer choices

        Returns:
            Dict mapping each choice to its posterior probability
        """
        K = len(choices)
        if K == 0:
            return {}

        # Uniform prior in log space
        log_prior = math.log(1.0 / K)

        log_posterior = {}
        for c in choices:
            log_post = log_prior

            for opinion in opinions:
                conf = opinion.confidence
                # Clamp confidence to avoid log(0)
                conf = max(1e-10, min(1.0 - 1e-10, conf))

                if opinion.chosen_answer == c:
                    likelihood = conf
                else:
                    if K > 1:
                        likelihood = (1.0 - conf) / (K - 1)
                    else:
                        likelihood = 1.0 - conf

                likelihood = max(likelihood, 1e-10)
                log_post += opinion.weight * math.log(likelihood)

            log_posterior[c] = log_post

        # Log-sum-exp normalization
        max_log = max(log_posterior.values())
        exp_sum = sum(math.exp(lp - max_log) for lp in log_posterior.values())
        log_normalizer = max_log + math.log(exp_sum)

        posterior = {}
        for c in choices:
            posterior[c] = math.exp(log_posterior[c] - log_normalizer)

        return posterior

    def _compute_uncertainty(self, posterior: dict[str, float]) -> float:
        """
        Compute normalized Shannon entropy of the posterior distribution.

        Uncertainty = -sum P(c)*log(P(c)) / log(K)

        Returns 0.0 for a peaked distribution and 1.0 for uniform.

        Args:
            posterior: Dict mapping choices to probabilities

        Returns:
            Float in [0, 1] representing uncertainty
        """
        K = len(posterior)
        if K <= 1:
            return 0.0

        entropy = 0.0
        for p in posterior.values():
            if p > 1e-15:
                entropy -= p * math.log(p)

        max_entropy = math.log(K)
        if max_entropy == 0:
            return 0.0

        return entropy / max_entropy

    def _check_safety_flag(
        self,
        discussion_result: dict[str, Any],
    ) -> tuple[bool, str]:
        """
        Check if a safety flag should be raised based on discussion result.

        Uses the safety_veto from the discussion result if available.

        Args:
            discussion_result: Output from ExpertPanel.discuss()

        Returns:
            Tuple of (safety_flag, safety_concern_description)
        """
        safety_veto = discussion_result.get("safety_veto", {})
        if isinstance(safety_veto, dict) and safety_veto.get("triggered", False):
            return True, safety_veto.get("reason", "Safety concern detected")

        return False, ""


# =============================================================================
# Convenience Function
# =============================================================================

def aggregate_expert_opinions(
    discussion_result: dict[str, Any],
    choices: list[str],
    expert_weights: dict[str, float] | None = None,
    llm=None,
) -> BayesianResult:
    """
    Convenience function for Bayesian aggregation of expert opinions.

    Args:
        discussion_result: Output from ExpertPanel.discuss()
        choices: Available answer choices (e.g., ["A", "B", "C", "D"])
        expert_weights: Optional override for expert weights
        llm: Optional LLM for confidence extraction fallback

    Returns:
        BayesianResult with posterior probabilities and selected answer

    Example:
        >>> result = run_expert_discussion("Which drug is indicated?")
        >>> bayesian = aggregate_expert_opinions(result, ["A", "B", "C", "D"])
        >>> print(bayesian.selected_answer, bayesian.confidence)
    """
    aggregator = BayesianAggregator(llm=llm)
    return aggregator.aggregate(discussion_result, choices, expert_weights)
