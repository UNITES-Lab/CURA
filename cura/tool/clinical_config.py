"""
Clinical Tools Configuration.

This file controls which clinical tools are enabled/disabled.
Set a tool to False to disable it from being registered.

Remote services must be accessible for tools to function.
Tools with unavailable remote services will return error messages.
"""

import os

# =============================================================================
# EXPERT PANEL CONFIGURATION
# =============================================================================
# Environment variables to control expert panel behavior

# Default number of experts in the panel (1-5)
DEFAULT_NUM_EXPERTS = int(os.getenv("EXPERT_PANEL_NUM_EXPERTS", "2"))

# Whether expert panel is enabled by default (true = Doctor vs Expert debate on all queries)
EXPERT_PANEL_DEFAULT_ENABLED = os.getenv("EXPERT_PANEL_DEFAULT_ENABLED", "true").lower() == "true"

# Temperature for expert panel responses (higher = more creative)
EXPERT_PANEL_TEMPERATURE = float(os.getenv("EXPERT_PANEL_TEMPERATURE", "0.7"))

# Whether to include moderator synthesis (recommended)
EXPERT_PANEL_INCLUDE_MODERATOR = os.getenv("EXPERT_PANEL_INCLUDE_MODERATOR", "true").lower() == "true"

# =============================================================================
# BAYESIAN AGGREGATION CONFIGURATION
# =============================================================================

# Whether Bayesian aggregation is enabled for expert opinion synthesis
BAYESIAN_AGGREGATION_ENABLED = os.getenv("BAYESIAN_AGGREGATION_ENABLED", "true").lower() == "true"

# Default confidence level when extraction fails
BAYESIAN_DEFAULT_CONFIDENCE = float(os.getenv("BAYESIAN_DEFAULT_CONFIDENCE", "0.7"))

# Prior type for Bayesian computation ("uniform" or "informed")
BAYESIAN_PRIOR_TYPE = os.getenv("BAYESIAN_PRIOR_TYPE", "uniform")


# =============================================================================
# THEORY OF MIND CONFIGURATION
# =============================================================================
# Master switch + sub-switches for dual-level ToM

# Master switch: enables/disables the entire ToM module
TOM_ENABLED = os.getenv("TOM_ENABLED", "false").lower() == "true"

# User-Directed ToM: infer user expertise, intent, knowledge gaps
TOM_USER_ENABLED = os.getenv("TOM_USER_ENABLED", "true").lower() == "true"

# Inter-Agent ToM: perspective-aware expert deliberation
TOM_INTERAGENT_ENABLED = os.getenv("TOM_INTERAGENT_ENABLED", "true").lower() == "true"

# Perspective Reconciliation (Tier 2): re-deliberation when uncertainty is high
TOM_RECONCILIATION_ENABLED = os.getenv("TOM_RECONCILIATION_ENABLED", "true").lower() == "true"

# Uncertainty threshold for triggering reconciliation (normalized Shannon entropy)
TOM_RECONCILIATION_THRESHOLD = float(os.getenv("TOM_RECONCILIATION_THRESHOLD", "0.6"))


# =============================================================================
# CLINICAL TOOL ENABLE/DISABLE CONFIGURATION
# =============================================================================
# Set to True to enable, False to disable
# Disabled tools will not be registered with the agent

CLINICAL_TOOL_CONFIG = {
    # -------------------------------------------------------------------------
    # Risk Assessment Tools
    # -------------------------------------------------------------------------

    # CVD Risk Assessment - Requires CVD_RISK_URL
    # Status: Service deployed at http://10.20.105.7:8888
    "assess_cvd_risk": True,

    # Genetic Risk Assessment - Requires GENETIC_RISK_URL
    # Status: Service NOT deployed
    "assess_genetic_risk": False,

    # -------------------------------------------------------------------------
    # Treatment Tools
    # -------------------------------------------------------------------------

    # Medication Therapy Cardiology - Requires MEDICATION_THERAPY_CARDIOLOGY_URL
    # Status: Service NOT deployed
    "recommend_medication_therapy": False,

    # Interventional Assessment - Requires INTERVENTIONAL_ASSESSMENT_URL
    # Status: Service NOT deployed
    "assess_interventional_needs": False,

    # -------------------------------------------------------------------------
    # Analysis Tools
    # -------------------------------------------------------------------------

    # 3D Lab Analysis - Requires LAB_3D_URL
    # Status: Service deployed at http://10.20.105.3:8008
    "analyze_lab_3d": True,

    # -------------------------------------------------------------------------
    # Documentation Tools
    # -------------------------------------------------------------------------

    # Clinical Note Drafting - Requires UNIVERSAL_NOTE_DRAFTING_URL
    # Status: Service NOT deployed
    "draft_clinical_note": False,

    # -------------------------------------------------------------------------
    # General Tools
    # -------------------------------------------------------------------------

    # Legacy Clinical Orchestrator - Requires LEGACY_ORCHESTRATOR_URL
    # Status: Service NOT deployed
    "query_clinical_orchestrator": False,

    # Clinical Response Evaluator - Requires LLM_JUDGE_URL
    # Status: Service NOT deployed
    "evaluate_clinical_response": False,

    # -------------------------------------------------------------------------
    # Local Clinical Tools (No Remote Service Required)
    # -------------------------------------------------------------------------

    # Clinical Calculator - BMI, eGFR, CHA2DS2-VASc, etc.
    # Status: Local tool, always available
    "clinical_calculator": True,

    # ICD-10 Code Lookup
    # Status: Local tool, always available
    "icd10_lookup": True,

    # Lab Reference Ranges
    # Status: Local tool, always available
    "lab_reference": True,
}

# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def is_tool_enabled(tool_name: str) -> bool:
    """
    Check if a clinical tool is enabled.

    Args:
        tool_name: Name of the tool to check

    Returns:
        True if the tool is enabled, False otherwise
    """
    return CLINICAL_TOOL_CONFIG.get(tool_name, False)


def get_enabled_tools() -> list[str]:
    """
    Get a list of all enabled clinical tools.

    Returns:
        List of enabled tool names
    """
    return [name for name, enabled in CLINICAL_TOOL_CONFIG.items() if enabled]


def get_disabled_tools() -> list[str]:
    """
    Get a list of all disabled clinical tools.

    Returns:
        List of disabled tool names
    """
    return [name for name, enabled in CLINICAL_TOOL_CONFIG.items() if not enabled]


# =============================================================================
# ENVIRONMENT VARIABLE MAPPING
# =============================================================================
# Maps tool names to their required environment variables

TOOL_ENV_VARS = {
    "assess_cvd_risk": "CVD_RISK_URL",
    "assess_genetic_risk": "GENETIC_RISK_URL",
    "recommend_medication_therapy": "MEDICATION_THERAPY_CARDIOLOGY_URL",
    "assess_interventional_needs": "INTERVENTIONAL_ASSESSMENT_URL",
    "analyze_lab_3d": "LAB_3D_URL",
    "draft_clinical_note": "UNIVERSAL_NOTE_DRAFTING_URL",
    "query_clinical_orchestrator": "LEGACY_ORCHESTRATOR_URL",
    "evaluate_clinical_response": "LLM_JUDGE_URL",
}


def get_tool_env_var(tool_name: str) -> str | None:
    """
    Get the environment variable name for a tool.

    Args:
        tool_name: Name of the tool

    Returns:
        Environment variable name or None if not found
    """
    return TOOL_ENV_VARS.get(tool_name)


def check_tool_availability() -> dict[str, dict]:
    """
    Check availability of all clinical tools.

    Returns:
        Dictionary with tool status information
    """
    import os

    status = {}
    for tool_name, enabled in CLINICAL_TOOL_CONFIG.items():
        env_var = TOOL_ENV_VARS.get(tool_name)
        url = os.getenv(env_var) if env_var else None

        status[tool_name] = {
            "enabled": enabled,
            "env_var": env_var,
            "url_configured": bool(url),
            "url": url[:30] + "..." if url and len(url) > 30 else url,
            "status": "ready" if enabled and url else "unavailable" if enabled else "disabled",
        }

    return status


if __name__ == "__main__":
    # Print tool status when run directly
    print("Clinical Tool Status")
    print("=" * 60)

    status = check_tool_availability()
    for tool_name, info in status.items():
        status_icon = {
            "ready": "[READY]",
            "unavailable": "[NO URL]",
            "disabled": "[OFF]",
        }.get(info["status"], "[?]")

        print(f"{status_icon:10} {tool_name}")
        if info["status"] != "disabled":
            print(f"           Env: {info['env_var']}")
            if info["url_configured"]:
                print(f"           URL: {info['url']}")

    print("\n" + "=" * 60)
    print(f"Enabled: {len(get_enabled_tools())}, Disabled: {len(get_disabled_tools())}")
