"""
LLM Usage Tracker for CURA.

Thread-safe tracker that accumulates token counts, latency, and estimated USD costs
across all LLM calls in a session. Hooks into LangChain's callback system via
UsageTrackingCallback.

Usage:
    tracker = UsageTracker()
    tracker.reset()
    # ... run LLM calls with callback attached via get_llm(track_usage=True) ...
    summary = tracker.summary()
"""

import time
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field, asdict
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


# Per-model pricing (USD per 1K tokens) — approximate, updated Feb 2026
MODEL_PRICING: dict[str, dict[str, float]] = {
    "gpt-4o": {"prompt": 0.0025, "completion": 0.01},
    "gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
    "gpt-4.1": {"prompt": 0.002, "completion": 0.008},
    "gpt-4.1-mini": {"prompt": 0.0004, "completion": 0.0016},
    "gpt-4.1-nano": {"prompt": 0.0001, "completion": 0.0004},
    "gpt-5": {"prompt": 0.003, "completion": 0.015},
    "claude-3-5-sonnet": {"prompt": 0.003, "completion": 0.015},
    "claude-3-opus": {"prompt": 0.015, "completion": 0.075},
    "claude-3-haiku": {"prompt": 0.00025, "completion": 0.00125},
    "claude-sonnet-4": {"prompt": 0.003, "completion": 0.015},
    "claude-opus-4": {"prompt": 0.015, "completion": 0.075},
}

# Fallback pricing when model not found
DEFAULT_PRICING = {"prompt": 0.002, "completion": 0.008}


def _get_pricing(model: str) -> dict[str, float]:
    """Look up pricing for a model, using prefix matching."""
    if not model:
        return DEFAULT_PRICING
    model_lower = model.lower()
    # Strip azure- prefix
    if model_lower.startswith("azure-"):
        model_lower = model_lower[6:]
    # Try exact match first, then prefix match
    for key, pricing in MODEL_PRICING.items():
        if model_lower.startswith(key):
            return pricing
    return DEFAULT_PRICING


@dataclass
class UsageRecord:
    """Single LLM invocation record."""
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    caller: str = ""
    timestamp: float = 0.0
    tokens_estimated: bool = False  # True when tokens came from text-length heuristic


class UsageTracker:
    """
    Thread-safe LLM usage tracker.

    Accumulates per-call records and provides aggregated summaries.
    Create one per experiment run (not a singleton, to avoid cross-run contamination
    in ThreadPoolExecutor workloads).
    """

    def __init__(self):
        self._records: list[UsageRecord] = []
        self._lock = threading.Lock()

    def record(
        self,
        model: str = "",
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        latency_ms: float = 0.0,
        caller: str = "",
        tokens_estimated: bool = False,
    ) -> None:
        """Add a usage record. Thread-safe."""
        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens
        pricing = _get_pricing(model)
        cost = (prompt_tokens / 1000.0) * pricing["prompt"] + \
               (completion_tokens / 1000.0) * pricing["completion"]
        rec = UsageRecord(
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            cost_usd=cost,
            latency_ms=latency_ms,
            caller=caller,
            timestamp=time.time(),
            tokens_estimated=tokens_estimated,
        )
        with self._lock:
            self._records.append(rec)

    def reset(self) -> None:
        """Clear all records. Thread-safe."""
        with self._lock:
            self._records.clear()

    def summary(self) -> dict[str, Any]:
        """Return aggregated summary of all recorded usage."""
        with self._lock:
            records = list(self._records)
        if not records:
            return {
                "num_llm_calls": 0,
                "total_prompt_tokens": 0,
                "total_completion_tokens": 0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
                "total_latency_ms": 0.0,
                "per_caller": {},
            }
        total_prompt = sum(r.prompt_tokens for r in records)
        total_completion = sum(r.completion_tokens for r in records)
        total_tokens = sum(r.total_tokens for r in records)
        total_cost = sum(r.cost_usd for r in records)
        total_latency = sum(r.latency_ms for r in records)

        # Per-caller breakdown
        per_caller: dict[str, dict[str, Any]] = {}
        for r in records:
            key = r.caller or "unknown"
            if key not in per_caller:
                per_caller[key] = {
                    "num_calls": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "cost_usd": 0.0,
                    "latency_ms": 0.0,
                }
            per_caller[key]["num_calls"] += 1
            per_caller[key]["prompt_tokens"] += r.prompt_tokens
            per_caller[key]["completion_tokens"] += r.completion_tokens
            per_caller[key]["total_tokens"] += r.total_tokens
            per_caller[key]["cost_usd"] += r.cost_usd
            per_caller[key]["latency_ms"] += r.latency_ms

        return {
            "num_llm_calls": len(records),
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "total_tokens": total_tokens,
            "total_cost_usd": round(total_cost, 6),
            "total_latency_ms": round(total_latency, 1),
            "per_caller": per_caller,
        }

    @property
    def records(self) -> list[UsageRecord]:
        """Return a copy of all records."""
        with self._lock:
            return list(self._records)

    def to_dicts(self) -> list[dict[str, Any]]:
        """Serialize all records to list of dicts (for JSON output)."""
        with self._lock:
            return [asdict(r) for r in self._records]

    def merge(self, other: "UsageTracker") -> None:
        """Merge all records from *other* into this tracker. Thread-safe on both sides."""
        with other._lock:
            incoming = list(other._records)
        with self._lock:
            self._records.extend(incoming)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-friendly dict with exact vs estimated token breakdowns."""
        with self._lock:
            records = list(self._records)
        exact = [r for r in records if not r.tokens_estimated]
        estimated = [r for r in records if r.tokens_estimated]
        return {
            "num_llm_calls": len(records),
            "exact_tokens": {
                "num_calls": len(exact),
                "prompt_tokens": sum(r.prompt_tokens for r in exact),
                "completion_tokens": sum(r.completion_tokens for r in exact),
                "total_tokens": sum(r.total_tokens for r in exact),
            },
            "estimated_tokens": {
                "num_calls": len(estimated),
                "prompt_tokens": sum(r.prompt_tokens for r in estimated),
                "completion_tokens": sum(r.completion_tokens for r in estimated),
                "total_tokens": sum(r.total_tokens for r in estimated),
                "note": "estimated from text length (~4 chars/token)",
            },
            "total_cost_usd": round(sum(r.cost_usd for r in records), 6),
            "total_latency_ms": round(sum(r.latency_ms for r in records), 1),
            "records": [asdict(r) for r in records],
        }

    @contextmanager
    def timed_block(self, caller: str = "", model: str = ""):
        """Context manager that records wall-clock latency for a block."""
        start = time.perf_counter()
        yield
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self.record(model=model, latency_ms=elapsed_ms, caller=caller)


class UsageTrackingCallback(BaseCallbackHandler):
    """
    LangChain callback handler that feeds token usage into a UsageTracker.

    Extracts token counts from LLMResult metadata. Works with:
    - OpenAI / Azure OpenAI (response.llm_output["token_usage"])
    - Anthropic (generation.message.usage_metadata or response_metadata)
    - Others: falls back to text-length estimation
    """

    def __init__(self, tracker: "UsageTracker", caller: str = "", model: str = ""):
        super().__init__()
        self.tracker = tracker
        self.caller = caller
        self.model = model
        self._call_start: float | None = None

    def on_llm_start(self, serialized: dict[str, Any], prompts: list[str], **kwargs: Any) -> None:
        """Record call start time."""
        self._call_start = time.perf_counter()

    def on_chat_model_start(self, serialized: dict[str, Any], messages: list, **kwargs: Any) -> None:
        """Record call start time for chat models."""
        self._call_start = time.perf_counter()

    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        """Extract token_usage from LLMResult and record it."""
        latency_ms = 0.0
        if self._call_start is not None:
            latency_ms = (time.perf_counter() - self._call_start) * 1000.0
            self._call_start = None

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0

        # Method 1: OpenAI / Azure — response.llm_output["token_usage"]
        if response.llm_output and isinstance(response.llm_output, dict):
            token_usage = response.llm_output.get("token_usage", {})
            if isinstance(token_usage, dict):
                prompt_tokens = token_usage.get("prompt_tokens", 0) or 0
                completion_tokens = token_usage.get("completion_tokens", 0) or 0
                total_tokens = token_usage.get("total_tokens", 0) or 0

        # Method 2: Per-generation usage_metadata (Anthropic, newer LangChain)
        if prompt_tokens == 0 and response.generations:
            for gen_list in response.generations:
                for gen in gen_list if isinstance(gen_list, list) else [gen_list]:
                    msg = getattr(gen, "message", None)
                    if msg is not None:
                        # Try usage_metadata (LangChain standard)
                        usage_meta = getattr(msg, "usage_metadata", None)
                        if isinstance(usage_meta, dict):
                            prompt_tokens += usage_meta.get("input_tokens", 0) or 0
                            completion_tokens += usage_meta.get("output_tokens", 0) or 0
                            total_tokens += usage_meta.get("total_tokens", 0) or 0
                        # Try response_metadata.usage (Anthropic)
                        resp_meta = getattr(msg, "response_metadata", None)
                        if isinstance(resp_meta, dict) and prompt_tokens == 0:
                            usage = resp_meta.get("usage", {})
                            if isinstance(usage, dict):
                                prompt_tokens += usage.get("input_tokens", 0) or 0
                                completion_tokens += usage.get("output_tokens", 0) or 0

        # Method 3: Fallback — estimate from text length
        tokens_estimated = False
        if prompt_tokens == 0 and completion_tokens == 0:
            tokens_estimated = True
            for gen_list in (response.generations or []):
                for gen in gen_list if isinstance(gen_list, list) else [gen_list]:
                    text = getattr(gen, "text", "") or ""
                    # Rough estimate: ~4 chars per token
                    completion_tokens += max(1, len(text) // 4)

        if total_tokens == 0:
            total_tokens = prompt_tokens + completion_tokens

        self.tracker.record(
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            caller=self.caller,
            tokens_estimated=tokens_estimated,
        )
