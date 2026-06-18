"""
Tool descriptions for Clinical module.

Provides clinical decision support tools for cardiovascular risk assessment,
medication therapy, genetic risk evaluation, and clinical documentation.

Tools can be enabled/disabled in cura/tool/clinical_config.py
"""

from cura.tool.clinical_config import is_tool_enabled

# All tool descriptions (unfiltered)
_all_descriptions = [
    {
        "name": "assess_cvd_risk",
        "description": "Assess cardiovascular disease risk for a patient based on "
        "clinical data, lab values, and medical history. Provides risk "
        "stratification and management recommendations.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing patient clinical data including "
                "demographics (age, sex), vital signs (blood pressure), "
                "lab values (lipid panel), and medical history (diabetes, smoking)",
                "default": None,
            }
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific clinical question about CVD risk",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user (physician, nurse, etc.)",
                "default": "physician",
            },
        ],
    },
    {
        "name": "assess_genetic_risk",
        "description": "Assess genetic risk for hereditary conditions including "
        "cardiovascular, oncologic, and metabolic disorders based on "
        "genetic data and family history.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing genetic_data, family_history, "
                "demographics, and clinical_findings",
                "default": None,
            }
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific clinical question about genetic risk",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
        ],
    },
    {
        "name": "recommend_medication_therapy",
        "description": "Provide evidence-based medication recommendations for "
        "cardiovascular conditions based on current guidelines. "
        "Includes drug interactions and monitoring parameters.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing diagnoses, current_medications, "
                "allergies, contraindications, lab_values, and vitals",
                "default": None,
            }
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific medication-related question",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
        ],
    },
    {
        "name": "assess_interventional_needs",
        "description": "Evaluate patient data to determine appropriateness of "
        "interventional cardiovascular procedures. Provides risk-benefit "
        "analysis and timing recommendations.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing diagnoses, imaging_results, "
                "stress_test, symptoms, and functional_status",
                "default": None,
            }
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific question about interventional assessment",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
        ],
    },
    {
        "name": "analyze_lab_3d",
        "description": "Analyze 3D lab data and medical imaging including "
        "volumetric analysis, spatial relationships, and measurements.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing imaging_data, lab_values, "
                "clinical_context, and imaging_type (CT, MRI, etc.)",
                "default": None,
            }
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific analysis question",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
        ],
    },
    {
        "name": "analyze_bioinformatics",
        "description": "Perform bioinformatics analysis including sequence analysis, "
        "variant annotation, and pathway analysis on genomic data.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing sequence_data, variant_data, "
                "analysis_type, and reference_genome",
                "default": None,
            }
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific bioinformatics question",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
        ],
    },
    {
        "name": "draft_clinical_note",
        "description": "Generate clinical documentation including progress notes, "
        "discharge summaries, consultation notes, and procedure notes.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing encounter_data, history, "
                "exam_findings, assessment, and plan",
                "default": None,
            }
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific instructions for note drafting",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
            {
                "name": "note_type",
                "type": "str",
                "description": "Type of note (progress_note, discharge_summary, "
                "consultation, procedure_note)",
                "default": "progress_note",
            },
        ],
    },
    {
        "name": "query_clinical_orchestrator",
        "description": "Query the clinical orchestrator for general clinical questions. "
        "Routes queries to appropriate specialist models for comprehensive "
        "clinical decision support.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing relevant patient data",
                "default": None,
            },
            {
                "name": "question",
                "type": "str",
                "description": "The clinical question to answer",
                "default": None,
            },
        ],
        "optional_parameters": [
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
        ],
    },
    {
        "name": "evaluate_clinical_response",
        "description": "Evaluate clinical AI responses for accuracy, completeness, "
        "safety, and appropriateness using LLM-based evaluation.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing the clinical context",
                "default": None,
            },
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "The original clinical question",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
            {
                "name": "response_to_evaluate",
                "type": "str",
                "description": "The clinical response to evaluate",
                "default": "",
            },
        ],
    },
    {
        "name": "aim2b_analysis",
        "description": "Perform AIM2B model analysis for specialized clinical "
        "decision support and recommendations.",
        "required_parameters": [
            {
                "name": "patient_context",
                "type": "dict",
                "description": "Dictionary containing patient clinical data",
                "default": None,
            },
        ],
        "optional_parameters": [
            {
                "name": "question",
                "type": "str",
                "description": "Specific clinical question for AIM2B analysis",
                "default": "",
            },
            {
                "name": "user_role",
                "type": "str",
                "description": "Role of the requesting user",
                "default": "physician",
            },
        ],
    },
    # =========================================================================
    # Local Clinical Tools (No Remote Service Required)
    # =========================================================================
    {
        "name": "clinical_calculator",
        "description": "Perform common clinical calculations including BMI, BSA, "
        "eGFR (CKD-EPI), creatinine clearance (Cockcroft-Gault), corrected calcium, "
        "anion gap, MAP, QTc (Bazett), MELD score, and CHA2DS2-VASc score. "
        "Returns calculated values with clinical interpretation.",
        "required_parameters": [
            {
                "name": "calculation",
                "type": "str",
                "description": "Calculation string in format 'type:param1,param2,...'. "
                "Supported: bmi:weight_kg,height_m | bsa:weight_kg,height_cm | "
                "egfr:creatinine,age,sex | creatinine_clearance:creatinine,age,weight,sex | "
                "corrected_calcium:calcium,albumin | anion_gap:na,cl,hco3 | "
                "map:systolic,diastolic | qt_corrected:qt_ms,hr | "
                "meld:bilirubin,inr,creatinine | "
                "chadsvasc:chf,hypertension,age,diabetes,stroke,vascular,sex",
                "default": None,
            }
        ],
        "optional_parameters": [],
    },
    {
        "name": "icd10_lookup",
        "description": "Look up ICD-10 diagnosis codes. Search by code (e.g., 'E11.9') "
        "or by disease/condition name (e.g., 'diabetes', 'hypertension'). "
        "Returns matching codes with descriptions.",
        "required_parameters": [
            {
                "name": "query",
                "type": "str",
                "description": "ICD-10 code (e.g., 'E11.9') OR disease/condition name "
                "(e.g., 'diabetes', 'heart failure', 'hypertension')",
                "default": None,
            }
        ],
        "optional_parameters": [],
    },
    {
        "name": "lab_reference",
        "description": "Get reference ranges and clinical interpretation for common "
        "laboratory tests. Covers metabolic panel, CBC, coagulation, liver function, "
        "thyroid, cardiac markers, and lipids.",
        "required_parameters": [
            {
                "name": "test_name",
                "type": "str",
                "description": "Name of the lab test (e.g., 'glucose', 'creatinine', "
                "'hemoglobin', 'potassium', 'sodium', 'hba1c', 'troponin', 'bnp')",
                "default": None,
            }
        ],
        "optional_parameters": [],
    },
]

# Filter descriptions based on configuration
# Only enabled tools will be registered with the agent
description = [
    tool_desc for tool_desc in _all_descriptions
    if is_tool_enabled(tool_desc["name"])
]

# For debugging: print enabled/disabled status
def _print_tool_status():
    """Print which tools are enabled/disabled (for debugging)."""
    from cura.tool.clinical_config import get_enabled_tools, get_disabled_tools
    enabled = get_enabled_tools()
    disabled = get_disabled_tools()
    print(f"Clinical tools: {len(enabled)} enabled, {len(disabled)} disabled")
    print(f"  Enabled: {', '.join(enabled)}")
    print(f"  Disabled: {', '.join(disabled)}")
