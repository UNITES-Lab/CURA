"""
Remote Tool Support for CURA.

Provides HTTP-based remote tool calling functionality for connecting
to external ML model services (like clinical orchestrator tools).
"""

import os
import time
from typing import Any

import httpx


class RemoteToolError(Exception):
    """Exception raised for remote tool errors."""
    pass


class RemoteToolClient:
    """
    HTTP client for calling remote tool services.

    Provides async HTTP communication with remote ML model endpoints.
    """

    def __init__(
        self,
        base_url: str,
        endpoint: str = "/predict",
        timeout: float = 300.0,
        headers: dict[str, str] | None = None,
    ):
        """
        Initialize the remote tool client.

        Args:
            base_url: Base URL of the remote service
            endpoint: API endpoint path (default: /predict)
            timeout: Request timeout in seconds (default: 300)
            headers: Optional additional headers
        """
        self.base_url = base_url.rstrip("/")
        self.endpoint = endpoint.lstrip("/")
        self.timeout = timeout
        self.headers = headers or {}
        self._client: httpx.AsyncClient | None = None

    @property
    def full_url(self) -> str:
        """Get the full endpoint URL."""
        return f"{self.base_url}/{self.endpoint}"

    async def get_client(self) -> httpx.AsyncClient:
        """Get or create the HTTP client."""
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout),
                headers={"Content-Type": "application/json", **self.headers}
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def call(self, payload: dict[str, Any]) -> dict[str, Any]:
        """
        Make a remote tool call.

        Args:
            payload: Request payload to send

        Returns:
            Response data as dictionary

        Raises:
            RemoteToolError: If the request fails
        """
        start_time = time.time()

        try:
            client = await self.get_client()
            response = await client.post(self.full_url, json=payload)
            latency_ms = int((time.time() - start_time) * 1000)

            if response.status_code >= 400:
                raise RemoteToolError(
                    f"HTTP {response.status_code}: {response.text} "
                    f"(latency: {latency_ms}ms)"
                )

            return response.json()

        except httpx.TimeoutException as e:
            latency_ms = int((time.time() - start_time) * 1000)
            raise RemoteToolError(
                f"Request timeout after {self.timeout}s (latency: {latency_ms}ms)"
            ) from e

        except httpx.RequestError as e:
            latency_ms = int((time.time() - start_time) * 1000)
            raise RemoteToolError(
                f"Request error: {str(e)} (latency: {latency_ms}ms)"
            ) from e


def call_remote_tool_sync(
    base_url: str,
    payload: dict[str, Any],
    endpoint: str = "/predict",
    timeout: float = 300.0,
) -> dict[str, Any]:
    """
    Synchronous wrapper for calling remote tools.

    Args:
        base_url: Base URL of the remote service
        payload: Request payload to send
        endpoint: API endpoint path (default: /predict)
        timeout: Request timeout in seconds (default: 300)

    Returns:
        Response data as dictionary
    """
    import asyncio

    async def _call():
        client = RemoteToolClient(base_url, endpoint, timeout)
        try:
            return await client.call(payload)
        finally:
            await client.close()

    return asyncio.run(_call())


def create_remote_tool_function(
    name: str,
    description: str,
    env_url_key: str,
    endpoint: str = "/predict",
    timeout: float = 300.0,
):
    """
    Factory function to create a remote tool function.

    Args:
        name: Tool name
        description: Tool description
        env_url_key: Environment variable key for the service URL
        endpoint: API endpoint path
        timeout: Request timeout in seconds

    Returns:
        A callable function that invokes the remote tool
    """
    def remote_tool_fn(
        patient_context: dict[str, Any] = None,
        question: str = "",
        user_role: str = "physician",
        additional_params: dict[str, Any] = None,
    ) -> dict[str, Any]:
        """Call the remote tool service."""
        base_url = os.getenv(env_url_key)
        if not base_url:
            return {
                "ok": False,
                "error": f"Environment variable '{env_url_key}' is not set. "
                         f"Please configure the URL for {name}.",
                "data": None,
            }

        payload = {
            "patient_context": patient_context or {},
            "question": question,
            "user_role": user_role,
            **(additional_params or {}),
        }

        try:
            result = call_remote_tool_sync(base_url, payload, endpoint, timeout)
            return {
                "ok": True,
                "data": result,
                "error": None,
            }
        except RemoteToolError as e:
            return {
                "ok": False,
                "error": str(e),
                "data": None,
            }
        except Exception as e:
            return {
                "ok": False,
                "error": f"Unexpected error: {str(e)}",
                "data": None,
            }

    # Set function metadata
    remote_tool_fn.__name__ = name
    remote_tool_fn.__doc__ = description

    return remote_tool_fn


# =============================================================================
# Pre-configured Remote Tool Clients
# =============================================================================

# Environment variable keys for remote services
REMOTE_TOOL_CONFIGS = {
    "legacy_orchestrator": {
        "env_url_key": "LEGACY_ORCHESTRATOR_URL",
        "endpoint": "/predict",
        "description": "Legacy clinical orchestrator for general medical queries",
    },
    "lab_3d": {
        "env_url_key": "LAB_3D_URL",
        "endpoint": "/predict",
        "description": "3D Lab analysis for medical imaging and lab results",
    },
    "cvd_risk": {
        "env_url_key": "CVD_RISK_URL",
        "endpoint": "/predict",
        "description": "Cardiovascular disease risk assessment model",
    },
    "genetic_risk": {
        "env_url_key": "GENETIC_RISK_URL",
        "endpoint": "/predict",
        "description": "Genetic risk assessment for hereditary conditions",
    },
    "interventional_assessment": {
        "env_url_key": "INTERVENTIONAL_ASSESSMENT_URL",
        "endpoint": "/predict",
        "description": "Assessment for interventional procedures",
    },
    "medication_therapy_cardiology": {
        "env_url_key": "MEDICATION_THERAPY_CARDIOLOGY_URL",
        "endpoint": "/predict",
        "description": "Medication therapy recommendations for cardiology",
    },
    "bioinformatics": {
        "env_url_key": "BIOINFORMATICS_URL",
        "endpoint": "/predict",
        "description": "Bioinformatics analysis for genomic data",
    },
    "aim2b": {
        "env_url_key": "AIM2B_URL",
        "endpoint": "/predict",
        "description": "AIM2B model for clinical decision support",
    },
    "universal_note_drafting": {
        "env_url_key": "UNIVERSAL_NOTE_DRAFTING_URL",
        "endpoint": "/predict",
        "description": "Universal clinical note drafting assistant",
    },
    "llm_judge": {
        "env_url_key": "LLM_JUDGE_URL",
        "endpoint": "/predict",
        "description": "LLM-based clinical response evaluation",
    },
}


def get_remote_tool_client(tool_name: str) -> RemoteToolClient | None:
    """
    Get a pre-configured remote tool client.

    Args:
        tool_name: Name of the remote tool

    Returns:
        RemoteToolClient instance or None if tool not found or URL not configured
    """
    if tool_name not in REMOTE_TOOL_CONFIGS:
        return None

    config = REMOTE_TOOL_CONFIGS[tool_name]
    base_url = os.getenv(config["env_url_key"])

    if not base_url:
        return None

    return RemoteToolClient(
        base_url=base_url,
        endpoint=config["endpoint"],
    )
