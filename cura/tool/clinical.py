"""
Clinical Tools for CURA.

Provides clinical decision support tools including risk assessment,
medication therapy, and note drafting capabilities.
"""

import os
from typing import Any

from cura.tool.remote import call_remote_tool_sync, RemoteToolError


def _make_remote_call(
    env_url_key: str,
    tool_name: str,
    patient_context: dict[str, Any],
    question: str,
    user_role: str = "physician",
    additional_params: dict[str, Any] = None,
) -> str:
    """
    Helper function to make remote tool calls.

    Args:
        env_url_key: Environment variable key for service URL
        tool_name: Name of the tool for error messages
        patient_context: Patient clinical data
        question: Clinical question to answer
        user_role: Role of the user (default: physician)
        additional_params: Additional parameters for the tool

    Returns:
        String result or error message
    """
    base_url = os.getenv(env_url_key)
    if not base_url:
        return (
            f"Error: {tool_name} service is not configured. "
            f"Please set the {env_url_key} environment variable."
        )

    payload = {
        "patient_context": patient_context or {},
        "question": question,
        "user_role": user_role,
        **(additional_params or {}),
    }

    try:
        result = call_remote_tool_sync(base_url, payload)
        if isinstance(result, dict):
            # Format the result nicely
            if "result" in result:
                return _format_clinical_result(result)
            return str(result)
        return str(result)
    except RemoteToolError as e:
        return f"Error calling {tool_name}: {str(e)}"
    except Exception as e:
        return f"Unexpected error in {tool_name}: {str(e)}"


def _format_clinical_result(result: dict[str, Any]) -> str:
    """Format clinical tool result into readable string."""
    output = []

    if "result" in result:
        res = result["result"]
        if isinstance(res, dict):
            for key, value in res.items():
                output.append(f"**{key}**: {value}")
        else:
            output.append(str(res))

    if "confidence" in result and result["confidence"]:
        output.append(f"\n**Confidence**: {result['confidence']:.2%}")

    if "notes" in result and result["notes"]:
        output.append(f"\n**Notes**: {result['notes']}")

    if "recommendations" in result and result["recommendations"]:
        output.append("\n**Recommendations**:")
        for rec in result["recommendations"]:
            output.append(f"  - {rec}")

    if "warnings" in result and result["warnings"]:
        output.append("\n**Warnings**:")
        for warn in result["warnings"]:
            output.append(f"  - {warn}")

    return "\n".join(output) if output else str(result)


# =============================================================================
# Clinical Decision Support Tools
# =============================================================================


def assess_cvd_risk(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
) -> str:
    """Assess cardiovascular disease risk for a patient.

    This tool evaluates cardiovascular disease risk factors and provides
    risk stratification based on patient clinical data, lab values, and history.

    Args:
        patient_context (dict): Dictionary containing patient clinical data including:
            - demographics (age, sex, ethnicity)
            - vital signs (blood pressure, heart rate)
            - lab values (lipid panel, glucose, etc.)
            - medical history (diabetes, smoking, etc.)
            - current medications
        question (str): Specific clinical question about CVD risk.
        user_role (str): Role of the requesting user (physician, nurse, etc.).

    Returns:
        str: CVD risk assessment results including risk score, category,
             and recommendations for management.

    Example:
        >>> result = assess_cvd_risk(
        ...     patient_context={
        ...         "age": 55,
        ...         "sex": "male",
        ...         "systolic_bp": 145,
        ...         "total_cholesterol": 240,
        ...         "hdl": 35,
        ...         "smoker": True,
        ...         "diabetes": False
        ...     },
        ...     question="What is the 10-year CVD risk?"
        ... )

    """
    return _make_remote_call(
        env_url_key="CVD_RISK_URL",
        tool_name="CVD Risk Assessment",
        patient_context=patient_context,
        question=question or "Assess cardiovascular disease risk",
        user_role=user_role,
    )


def assess_genetic_risk(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
) -> str:
    """Assess genetic risk for hereditary conditions.

    This tool analyzes genetic data and family history to evaluate
    risk for hereditary conditions including cardiovascular, oncologic,
    and metabolic disorders.

    Args:
        patient_context (dict): Dictionary containing:
            - genetic_data: Genetic test results or variant information
            - family_history: Family history of genetic conditions
            - demographics: Age, sex, ethnicity
            - clinical_findings: Relevant physical exam findings
        question (str): Specific clinical question about genetic risk.
        user_role (str): Role of the requesting user.

    Returns:
        str: Genetic risk assessment including risk scores, variant
             interpretations, and recommendations for genetic counseling.

    """
    return _make_remote_call(
        env_url_key="GENETIC_RISK_URL",
        tool_name="Genetic Risk Assessment",
        patient_context=patient_context,
        question=question or "Assess genetic risk factors",
        user_role=user_role,
    )


def recommend_medication_therapy(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
) -> str:
    """Recommend medication therapy for cardiology patients.

    This tool provides evidence-based medication recommendations
    for cardiovascular conditions based on current guidelines.

    Args:
        patient_context (dict): Dictionary containing:
            - diagnoses: Current cardiovascular diagnoses
            - current_medications: List of current medications
            - allergies: Known drug allergies
            - contraindications: Any contraindications
            - lab_values: Relevant lab results (renal function, etc.)
            - vitals: Current vital signs
        question (str): Specific medication-related question.
        user_role (str): Role of the requesting user.

    Returns:
        str: Medication recommendations including drug names, dosages,
             monitoring parameters, and potential drug interactions.

    """
    return _make_remote_call(
        env_url_key="MEDICATION_THERAPY_CARDIOLOGY_URL",
        tool_name="Medication Therapy (Cardiology)",
        patient_context=patient_context,
        question=question or "Recommend medication therapy",
        user_role=user_role,
    )


def assess_interventional_needs(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
) -> str:
    """Assess need for interventional procedures.

    This tool evaluates patient data to determine appropriateness
    of interventional cardiovascular procedures.

    Args:
        patient_context (dict): Dictionary containing:
            - diagnoses: Current diagnoses
            - imaging_results: Cardiac imaging findings
            - stress_test: Stress test results
            - symptoms: Current symptoms and severity
            - functional_status: Functional capacity
        question (str): Specific question about interventional assessment.
        user_role (str): Role of the requesting user.

    Returns:
        str: Interventional assessment including procedure recommendations,
             risk-benefit analysis, and timing considerations.

    """
    return _make_remote_call(
        env_url_key="INTERVENTIONAL_ASSESSMENT_URL",
        tool_name="Interventional Assessment",
        patient_context=patient_context,
        question=question or "Assess interventional procedure needs",
        user_role=user_role,
    )


def analyze_lab_3d(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
) -> str:
    """Analyze 3D lab data and medical imaging.

    This tool provides analysis of 3D lab data including
    medical imaging, volumetric analysis, and spatial relationships.

    Args:
        patient_context (dict): Dictionary containing:
            - imaging_data: Path or reference to imaging data
            - lab_values: Associated lab values
            - clinical_context: Relevant clinical information
            - imaging_type: Type of imaging (CT, MRI, etc.)
        question (str): Specific analysis question.
        user_role (str): Role of the requesting user.

    Returns:
        str: 3D lab analysis results including measurements,
             findings, and clinical interpretations.

    """
    return _make_remote_call(
        env_url_key="LAB_3D_URL",
        tool_name="3D Lab Analysis",
        patient_context=patient_context,
        question=question or "Analyze 3D lab data",
        user_role=user_role,
    )


def analyze_bioinformatics(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
) -> str:
    """Perform bioinformatics analysis on genomic data.

    This tool provides bioinformatics analysis including
    sequence analysis, variant annotation, and pathway analysis.

    Args:
        patient_context (dict): Dictionary containing:
            - sequence_data: Genomic sequence data or file path
            - variant_data: Variant call format data
            - analysis_type: Type of analysis requested
            - reference_genome: Reference genome version
        question (str): Specific bioinformatics question.
        user_role (str): Role of the requesting user.

    Returns:
        str: Bioinformatics analysis results including variant
             annotations, functional predictions, and pathway enrichments.

    """
    return _make_remote_call(
        env_url_key="BIOINFORMATICS_URL",
        tool_name="Bioinformatics Analysis",
        patient_context=patient_context,
        question=question or "Perform bioinformatics analysis",
        user_role=user_role,
    )


def draft_clinical_note(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
    note_type: str = "progress_note",
) -> str:
    """Draft clinical documentation and notes.

    This tool generates clinical documentation including
    progress notes, discharge summaries, and consultation notes.

    Args:
        patient_context (dict): Dictionary containing:
            - encounter_data: Current encounter information
            - history: Relevant medical history
            - exam_findings: Physical exam findings
            - assessment: Clinical assessment
            - plan: Treatment plan
        question (str): Specific instructions for note drafting.
        user_role (str): Role of the requesting user.
        note_type (str): Type of note to draft (progress_note, discharge_summary,
            consultation, procedure_note).

    Returns:
        str: Drafted clinical note following appropriate format
             and documentation standards.

    """
    return _make_remote_call(
        env_url_key="UNIVERSAL_NOTE_DRAFTING_URL",
        tool_name="Clinical Note Drafting",
        patient_context=patient_context,
        question=question or f"Draft a {note_type}",
        user_role=user_role,
        additional_params={"note_type": note_type},
    )


def query_clinical_orchestrator(
    patient_context: dict[str, Any],
    question: str,
    user_role: str = "physician",
) -> str:
    """Query the legacy clinical orchestrator for general clinical questions.

    This tool provides general clinical decision support by routing
    queries to appropriate specialist models.

    Args:
        patient_context (dict): Dictionary containing relevant patient data
            for the clinical question.
        question (str): The clinical question to answer.
        user_role (str): Role of the requesting user.

    Returns:
        str: Clinical response from the orchestrator including
             analysis, recommendations, and references.

    """
    return _make_remote_call(
        env_url_key="LEGACY_ORCHESTRATOR_URL",
        tool_name="Clinical Orchestrator",
        patient_context=patient_context,
        question=question,
        user_role=user_role,
    )


def evaluate_clinical_response(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
    response_to_evaluate: str = "",
) -> str:
    """Evaluate clinical responses using LLM judge.

    This tool evaluates clinical AI responses for accuracy,
    completeness, and appropriateness.

    Args:
        patient_context (dict): Dictionary containing the clinical context.
        question (str): The original clinical question.
        user_role (str): Role of the requesting user.
        response_to_evaluate (str): The clinical response to evaluate.

    Returns:
        str: Evaluation results including scores for accuracy,
             completeness, safety, and overall quality.

    """
    return _make_remote_call(
        env_url_key="LLM_JUDGE_URL",
        tool_name="Clinical Response Evaluator",
        patient_context=patient_context,
        question=question or "Evaluate clinical response",
        user_role=user_role,
        additional_params={"response_to_evaluate": response_to_evaluate},
    )


def aim2b_analysis(
    patient_context: dict[str, Any],
    question: str = "",
    user_role: str = "physician",
) -> str:
    """Perform AIM2B model analysis for clinical decision support.

    This tool provides specialized clinical decision support
    using the AIM2B model.

    Args:
        patient_context (dict): Dictionary containing patient clinical data.
        question (str): Specific clinical question for AIM2B analysis.
        user_role (str): Role of the requesting user.

    Returns:
        str: AIM2B analysis results with clinical recommendations.

    """
    return _make_remote_call(
        env_url_key="AIM2B_URL",
        tool_name="AIM2B Analysis",
        patient_context=patient_context,
        question=question or "Perform AIM2B analysis",
        user_role=user_role,
    )


# =============================================================================
# Local Clinical Tools (No Remote Service Required)
# =============================================================================

import math


def clinical_calculator(calculation: str) -> str:
    """Perform common clinical calculations.

    Supports various medical calculations including BMI, BSA, eGFR,
    creatinine clearance, corrected calcium, anion gap, MAP, and QTc.

    Args:
        calculation (str): Calculation string in format "type:param1,param2,..."
            Supported calculations:
            - bmi:weight_kg,height_m (e.g., "bmi:70,1.75")
            - bsa:weight_kg,height_cm (Body Surface Area, e.g., "bsa:70,175")
            - egfr:creatinine,age,sex (CKD-EPI, e.g., "egfr:1.2,65,male")
            - creatinine_clearance:creatinine,age,weight,sex (Cockcroft-Gault)
            - corrected_calcium:calcium,albumin (e.g., "corrected_calcium:8.5,3.0")
            - anion_gap:na,cl,hco3 (e.g., "anion_gap:140,105,24")
            - map:systolic,diastolic (Mean Arterial Pressure)
            - qt_corrected:qt_ms,hr (Bazett's formula)
            - meld:bilirubin,inr,creatinine (MELD score)
            - chadsvasc:chf,hypertension,age,diabetes,stroke,vascular,sex

    Returns:
        str: Calculation result with interpretation.

    Example:
        >>> clinical_calculator("bmi:70,1.75")
        "BMI: 22.9 kg/m² (Normal)"
        >>> clinical_calculator("egfr:1.2,65,male")
        "eGFR (CKD-EPI): 62 mL/min/1.73m² (Stage 3a CKD)"

    """
    calculation = calculation.strip().lower()

    try:
        # BMI Calculation
        if calculation.startswith("bmi:"):
            parts = calculation[4:].split(",")
            weight, height = float(parts[0]), float(parts[1])
            bmi = weight / (height ** 2)
            category = (
                "Underweight" if bmi < 18.5 else
                "Normal" if bmi < 25 else
                "Overweight" if bmi < 30 else
                "Obese Class I" if bmi < 35 else
                "Obese Class II" if bmi < 40 else
                "Obese Class III"
            )
            return f"BMI: {bmi:.1f} kg/m² ({category})"

        # Body Surface Area (Mosteller formula)
        if calculation.startswith("bsa:"):
            parts = calculation[4:].split(",")
            weight, height = float(parts[0]), float(parts[1])
            bsa = math.sqrt((height * weight) / 3600)
            return f"BSA (Mosteller): {bsa:.2f} m²"

        # eGFR (CKD-EPI 2021)
        if calculation.startswith("egfr:"):
            parts = calculation[5:].split(",")
            cr, age, sex = float(parts[0]), float(parts[1]), parts[2].strip()
            if sex == "female":
                if cr <= 0.7:
                    egfr = 142 * ((cr/0.7)**-0.241) * (0.9938**age)
                else:
                    egfr = 142 * ((cr/0.7)**-1.200) * (0.9938**age)
            else:
                if cr <= 0.9:
                    egfr = 142 * ((cr/0.9)**-0.302) * (0.9938**age)
                else:
                    egfr = 142 * ((cr/0.9)**-1.200) * (0.9938**age)
            stage = (
                "Normal" if egfr >= 90 else
                "Stage 2 CKD" if egfr >= 60 else
                "Stage 3a CKD" if egfr >= 45 else
                "Stage 3b CKD" if egfr >= 30 else
                "Stage 4 CKD" if egfr >= 15 else
                "Stage 5 CKD (ESRD)"
            )
            return f"eGFR (CKD-EPI): {egfr:.0f} mL/min/1.73m² ({stage})"

        # Creatinine Clearance (Cockcroft-Gault)
        if calculation.startswith("creatinine_clearance:"):
            parts = calculation[21:].split(",")
            cr, age, weight, sex = float(parts[0]), float(parts[1]), float(parts[2]), parts[3].strip()
            crcl = ((140 - age) * weight) / (72 * cr)
            if sex == "female":
                crcl *= 0.85
            return f"CrCl (Cockcroft-Gault): {crcl:.0f} mL/min"

        # Corrected Calcium
        if calculation.startswith("corrected_calcium:"):
            parts = calculation[18:].split(",")
            calcium, albumin = float(parts[0]), float(parts[1])
            corrected = calcium + 0.8 * (4.0 - albumin)
            interpretation = (
                "Low" if corrected < 8.5 else
                "Normal" if corrected <= 10.5 else
                "High"
            )
            return f"Corrected Calcium: {corrected:.1f} mg/dL ({interpretation})"

        # Anion Gap
        if calculation.startswith("anion_gap:"):
            parts = calculation[10:].split(",")
            na, cl, hco3 = float(parts[0]), float(parts[1]), float(parts[2])
            ag = na - cl - hco3
            interpretation = (
                "Normal" if 8 <= ag <= 12 else
                "Elevated (consider MUDPILES causes)" if ag > 12 else
                "Low"
            )
            return f"Anion Gap: {ag:.0f} mEq/L ({interpretation})"

        # Mean Arterial Pressure
        if calculation.startswith("map:"):
            parts = calculation[4:].split(",")
            sbp, dbp = float(parts[0]), float(parts[1])
            map_val = dbp + (sbp - dbp) / 3
            interpretation = (
                "Low (consider hypoperfusion)" if map_val < 65 else
                "Normal" if map_val <= 100 else
                "Elevated"
            )
            return f"MAP: {map_val:.0f} mmHg ({interpretation})"

        # QTc (Bazett's formula)
        if calculation.startswith("qt_corrected:") or calculation.startswith("qtc:"):
            prefix_len = 13 if calculation.startswith("qt_corrected:") else 4
            parts = calculation[prefix_len:].split(",")
            qt_ms, hr = float(parts[0]), float(parts[1])
            rr = 60 / hr
            qtc = qt_ms / math.sqrt(rr)
            interpretation = (
                "Normal" if qtc < 450 else
                "Borderline prolonged" if qtc < 470 else
                "Prolonged (risk of TdP)"
            )
            return f"QTc (Bazett): {qtc:.0f} ms ({interpretation})"

        # MELD Score
        if calculation.startswith("meld:"):
            parts = calculation[5:].split(",")
            bilirubin, inr, creatinine = float(parts[0]), float(parts[1]), float(parts[2])
            # Ensure minimum values
            bilirubin = max(1.0, bilirubin)
            inr = max(1.0, inr)
            creatinine = max(1.0, min(4.0, creatinine))
            meld = (
                9.57 * math.log(creatinine) +
                3.78 * math.log(bilirubin) +
                11.2 * math.log(inr) +
                6.43
            )
            meld = round(meld)
            mortality = (
                "<2% 3-month mortality" if meld < 10 else
                "6% 3-month mortality" if meld < 20 else
                "20% 3-month mortality" if meld < 30 else
                "50%+ 3-month mortality"
            )
            return f"MELD Score: {meld} ({mortality})"

        # CHA2DS2-VASc Score
        if calculation.startswith("chadsvasc:"):
            parts = calculation[10:].split(",")
            chf = int(parts[0])  # 0 or 1
            hypertension = int(parts[1])  # 0 or 1
            age = int(parts[2])  # actual age
            diabetes = int(parts[3])  # 0 or 1
            stroke = int(parts[4])  # 0, 1, or 2
            vascular = int(parts[5])  # 0 or 1
            sex = parts[6].strip()  # male or female

            score = chf + hypertension + diabetes + vascular
            score += 2 if stroke >= 1 else 0  # Stroke/TIA = 2 points
            score += 2 if age >= 75 else (1 if age >= 65 else 0)
            score += 1 if sex == "female" else 0

            risk = (
                "0% annual stroke risk" if score == 0 else
                "1.3% annual stroke risk" if score == 1 else
                "2.2% annual stroke risk" if score == 2 else
                "3.2% annual stroke risk" if score == 3 else
                "4.0% annual stroke risk" if score == 4 else
                "6.7% annual stroke risk" if score == 5 else
                "9.8%+ annual stroke risk"
            )
            recommendation = (
                "No anticoagulation needed" if score == 0 else
                "Consider anticoagulation" if score == 1 else
                "Anticoagulation recommended"
            )
            return f"CHA2DS2-VASc: {score} ({risk}). {recommendation}"

        return f"Unknown calculation type. Supported: bmi, bsa, egfr, creatinine_clearance, corrected_calcium, anion_gap, map, qt_corrected, meld, chadsvasc"

    except (ValueError, IndexError) as e:
        return f"Error parsing calculation '{calculation}': {str(e)}. Check format and try again."
    except Exception as e:
        return f"Calculation error: {str(e)}"


def icd10_lookup(query: str) -> str:
    """Look up ICD-10 diagnosis codes.

    Search for ICD-10 codes by code or by disease/condition name.

    Args:
        query (str): ICD-10 code (e.g., "E11.9") OR disease/condition name
            (e.g., "diabetes", "hypertension", "heart failure")

    Returns:
        str: Matching ICD-10 codes with descriptions, or search results
            for condition name queries.

    Example:
        >>> icd10_lookup("E11.9")
        "E11.9: Type 2 diabetes mellitus without complications"
        >>> icd10_lookup("diabetes")
        "Found 8 matches for 'diabetes':
         E10.9: Type 1 diabetes mellitus without complications
         E11.9: Type 2 diabetes mellitus without complications
         ..."

    """
    # Comprehensive ICD-10 codes database
    icd10_db = {
        # Diabetes
        "E10.9": "Type 1 diabetes mellitus without complications",
        "E10.65": "Type 1 diabetes mellitus with hyperglycemia",
        "E11.9": "Type 2 diabetes mellitus without complications",
        "E11.65": "Type 2 diabetes mellitus with hyperglycemia",
        "E11.21": "Type 2 diabetes mellitus with diabetic nephropathy",
        "E11.22": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
        "E11.40": "Type 2 diabetes mellitus with diabetic neuropathy, unspecified",
        "E11.42": "Type 2 diabetes mellitus with diabetic polyneuropathy",
        "E11.51": "Type 2 diabetes mellitus with diabetic peripheral angiopathy without gangrene",
        "E11.319": "Type 2 diabetes mellitus with unspecified diabetic retinopathy without macular edema",
        "E13.9": "Other specified diabetes mellitus without complications",
        # Cardiovascular
        "I10": "Essential (primary) hypertension",
        "I11.0": "Hypertensive heart disease with heart failure",
        "I11.9": "Hypertensive heart disease without heart failure",
        "I12.9": "Hypertensive chronic kidney disease with stage 1-4 or unspecified CKD",
        "I13.10": "Hypertensive heart and chronic kidney disease without heart failure",
        "I20.0": "Unstable angina",
        "I20.9": "Angina pectoris, unspecified",
        "I21.0": "ST elevation (STEMI) myocardial infarction of anterior wall",
        "I21.4": "Non-ST elevation (NSTEMI) myocardial infarction",
        "I25.10": "Atherosclerotic heart disease of native coronary artery without angina pectoris",
        "I25.110": "Atherosclerotic heart disease of native coronary artery with unstable angina",
        "I25.2": "Old myocardial infarction",
        "I48.0": "Paroxysmal atrial fibrillation",
        "I48.1": "Persistent atrial fibrillation",
        "I48.2": "Chronic atrial fibrillation",
        "I48.91": "Unspecified atrial fibrillation",
        "I50.1": "Left ventricular failure, unspecified",
        "I50.20": "Unspecified systolic (congestive) heart failure",
        "I50.22": "Chronic systolic (congestive) heart failure",
        "I50.30": "Unspecified diastolic (congestive) heart failure",
        "I50.32": "Chronic diastolic (congestive) heart failure",
        "I50.40": "Unspecified combined systolic and diastolic heart failure",
        "I50.42": "Chronic combined systolic and diastolic heart failure",
        "I50.9": "Heart failure, unspecified",
        "I63.9": "Cerebral infarction, unspecified",
        "I65.29": "Occlusion and stenosis of unspecified carotid artery",
        "I70.0": "Atherosclerosis of aorta",
        "I73.9": "Peripheral vascular disease, unspecified",
        # Respiratory
        "J44.0": "COPD with acute lower respiratory infection",
        "J44.1": "COPD with acute exacerbation",
        "J44.9": "Chronic obstructive pulmonary disease, unspecified",
        "J45.20": "Mild intermittent asthma, uncomplicated",
        "J45.30": "Mild persistent asthma, uncomplicated",
        "J45.40": "Moderate persistent asthma, uncomplicated",
        "J45.50": "Severe persistent asthma, uncomplicated",
        "J45.901": "Unspecified asthma with acute exacerbation",
        "J18.9": "Pneumonia, unspecified organism",
        "J96.0": "Acute respiratory failure",
        # Renal
        "N17.9": "Acute kidney failure, unspecified",
        "N18.1": "Chronic kidney disease, stage 1",
        "N18.2": "Chronic kidney disease, stage 2 (mild)",
        "N18.3": "Chronic kidney disease, stage 3 (moderate)",
        "N18.4": "Chronic kidney disease, stage 4 (severe)",
        "N18.5": "Chronic kidney disease, stage 5",
        "N18.6": "End stage renal disease",
        "N18.9": "Chronic kidney disease, unspecified",
        # Obesity/Metabolic
        "E66.01": "Morbid (severe) obesity due to excess calories",
        "E66.09": "Other obesity due to excess calories",
        "E66.9": "Obesity, unspecified",
        "E78.0": "Pure hypercholesterolemia",
        "E78.1": "Pure hyperglyceridemia",
        "E78.2": "Mixed hyperlipidemia",
        "E78.5": "Hyperlipidemia, unspecified",
        "E03.9": "Hypothyroidism, unspecified",
        "E05.90": "Thyrotoxicosis, unspecified without thyrotoxic crisis",
        # Mental Health
        "F32.0": "Major depressive disorder, single episode, mild",
        "F32.1": "Major depressive disorder, single episode, moderate",
        "F32.2": "Major depressive disorder, single episode, severe without psychotic features",
        "F32.9": "Major depressive disorder, single episode, unspecified",
        "F33.0": "Major depressive disorder, recurrent, mild",
        "F33.1": "Major depressive disorder, recurrent, moderate",
        "F41.0": "Panic disorder without agoraphobia",
        "F41.1": "Generalized anxiety disorder",
        "F41.9": "Anxiety disorder, unspecified",
        # Musculoskeletal
        "M54.5": "Low back pain",
        "M54.2": "Cervicalgia",
        "M79.3": "Panniculitis, unspecified",
        "M25.50": "Pain in unspecified joint",
        # GI
        "K21.0": "Gastro-esophageal reflux disease with esophagitis",
        "K21.9": "Gastro-esophageal reflux disease without esophagitis",
        "K29.70": "Gastritis, unspecified, without bleeding",
        "K57.30": "Diverticulosis of large intestine without perforation or abscess without bleeding",
        "K58.9": "Irritable bowel syndrome without diarrhea",
        # Neurological
        "G43.909": "Migraine, unspecified, not intractable, without status migrainosus",
        "G40.909": "Epilepsy, unspecified, not intractable, without status epilepticus",
        "G47.00": "Insomnia, unspecified",
        "G47.33": "Obstructive sleep apnea",
        # Infectious
        "B34.9": "Viral infection, unspecified",
        "A41.9": "Sepsis, unspecified organism",
        "N39.0": "Urinary tract infection, site not specified",
        # Anemia
        "D64.9": "Anemia, unspecified",
        "D50.9": "Iron deficiency anemia, unspecified",
        "D51.9": "Vitamin B12 deficiency anemia, unspecified",
    }

    query = query.strip()
    query_upper = query.upper()

    # Direct code lookup
    if query_upper in icd10_db:
        return f"{query_upper}: {icd10_db[query_upper]}"

    # Search by description
    query_lower = query.lower()
    matches = []
    for code, desc in icd10_db.items():
        if query_lower in desc.lower() or query_lower in code.lower():
            matches.append(f"  {code}: {desc}")

    if matches:
        result = f"Found {len(matches)} matches for '{query}':\n"
        result += "\n".join(matches[:15])  # Limit to 15 results
        if len(matches) > 15:
            result += f"\n  ... and {len(matches) - 15} more"
        return result

    return f"No ICD-10 codes found for '{query}'. Try a different search term or check the code format."


def lab_reference(test_name: str) -> str:
    """Get reference ranges and interpretation for common lab tests.

    Provides normal reference ranges, units, and clinical interpretation
    guidance for common laboratory tests.

    Args:
        test_name (str): Name of the lab test (e.g., "glucose", "creatinine",
            "hemoglobin", "potassium", "sodium", "hba1c")

    Returns:
        str: Reference range information with units and interpretation notes.

    Example:
        >>> lab_reference("glucose")
        "Glucose (Fasting):
         Reference Range: 70-100 mg/dL
         Prediabetes: 100-125 mg/dL
         Diabetes: ≥126 mg/dL"

    """
    test_name = test_name.strip().lower()

    lab_db = {
        "glucose": {
            "name": "Glucose (Fasting)",
            "range": "70-100 mg/dL",
            "units": "mg/dL",
            "notes": "Prediabetes: 100-125 mg/dL. Diabetes: ≥126 mg/dL. Random glucose ≥200 mg/dL with symptoms = diabetes.",
        },
        "hba1c": {
            "name": "Hemoglobin A1c",
            "range": "<5.7%",
            "units": "%",
            "notes": "Prediabetes: 5.7-6.4%. Diabetes: ≥6.5%. Target for most diabetics: <7%.",
        },
        "creatinine": {
            "name": "Creatinine",
            "range": "Male: 0.7-1.3 mg/dL, Female: 0.6-1.1 mg/dL",
            "units": "mg/dL",
            "notes": "Elevated in renal dysfunction. Use with eGFR for CKD staging.",
        },
        "bun": {
            "name": "Blood Urea Nitrogen (BUN)",
            "range": "7-20 mg/dL",
            "units": "mg/dL",
            "notes": "BUN/Cr ratio >20 suggests prerenal azotemia. Elevated in GI bleed, dehydration.",
        },
        "sodium": {
            "name": "Sodium",
            "range": "136-145 mEq/L",
            "units": "mEq/L",
            "notes": "Hyponatremia <136: assess volume status. Hypernatremia >145: usually water deficit.",
        },
        "potassium": {
            "name": "Potassium",
            "range": "3.5-5.0 mEq/L",
            "units": "mEq/L",
            "notes": "Hypokalemia <3.5: risk of arrhythmia. Hyperkalemia >5.5: ECG changes, cardiac risk.",
        },
        "chloride": {
            "name": "Chloride",
            "range": "98-106 mEq/L",
            "units": "mEq/L",
            "notes": "Interpret with sodium and bicarbonate for acid-base disorders.",
        },
        "bicarbonate": {
            "name": "Bicarbonate (CO2)",
            "range": "22-29 mEq/L",
            "units": "mEq/L",
            "notes": "Low in metabolic acidosis. High in metabolic alkalosis. Calculate anion gap if low.",
        },
        "calcium": {
            "name": "Calcium (Total)",
            "range": "8.5-10.5 mg/dL",
            "units": "mg/dL",
            "notes": "Correct for albumin: add 0.8 for each g/dL albumin below 4. Check PTH if abnormal.",
        },
        "magnesium": {
            "name": "Magnesium",
            "range": "1.7-2.2 mg/dL",
            "units": "mg/dL",
            "notes": "Low levels common with diuretics, alcoholism. Can cause refractory hypokalemia.",
        },
        "phosphorus": {
            "name": "Phosphorus",
            "range": "2.5-4.5 mg/dL",
            "units": "mg/dL",
            "notes": "Elevated in CKD. Monitor with calcium in CKD-MBD.",
        },
        "hemoglobin": {
            "name": "Hemoglobin",
            "range": "Male: 13.5-17.5 g/dL, Female: 12.0-16.0 g/dL",
            "units": "g/dL",
            "notes": "Anemia: Male <13.5, Female <12.0. Check MCV for classification.",
        },
        "hematocrit": {
            "name": "Hematocrit",
            "range": "Male: 38.8-50%, Female: 34.9-44.5%",
            "units": "%",
            "notes": "Approximately 3x hemoglobin. Elevated in polycythemia, dehydration.",
        },
        "wbc": {
            "name": "White Blood Cell Count",
            "range": "4,500-11,000 cells/µL",
            "units": "cells/µL",
            "notes": "Leukocytosis >11,000: infection, inflammation, leukemia. Leukopenia <4,500: bone marrow suppression.",
        },
        "platelets": {
            "name": "Platelet Count",
            "range": "150,000-400,000 cells/µL",
            "units": "cells/µL",
            "notes": "Thrombocytopenia <150K: bleeding risk increases <50K. Check for HIT if on heparin.",
        },
        "inr": {
            "name": "INR (International Normalized Ratio)",
            "range": "0.9-1.1 (not on anticoagulation)",
            "units": "ratio",
            "notes": "Target 2.0-3.0 for AFib, DVT/PE. Target 2.5-3.5 for mechanical heart valves.",
        },
        "ptt": {
            "name": "PTT (Partial Thromboplastin Time)",
            "range": "25-35 seconds",
            "units": "seconds",
            "notes": "Monitor heparin therapy. Target 1.5-2.5x normal for therapeutic anticoagulation.",
        },
        "alt": {
            "name": "ALT (Alanine Aminotransferase)",
            "range": "7-56 U/L",
            "units": "U/L",
            "notes": "More specific for liver. ALT>AST suggests viral/NAFLD. AST>ALT (2:1) suggests alcoholic liver disease.",
        },
        "ast": {
            "name": "AST (Aspartate Aminotransferase)",
            "range": "10-40 U/L",
            "units": "U/L",
            "notes": "Found in liver, heart, muscle. Elevation also seen in MI, rhabdomyolysis.",
        },
        "alkaline_phosphatase": {
            "name": "Alkaline Phosphatase",
            "range": "44-147 U/L",
            "units": "U/L",
            "notes": "Elevated in cholestasis, bone disease. Check GGT to differentiate liver vs bone source.",
        },
        "bilirubin": {
            "name": "Total Bilirubin",
            "range": "0.1-1.2 mg/dL",
            "units": "mg/dL",
            "notes": "Direct >50%: hepatocellular or cholestatic. Indirect predominant: hemolysis, Gilbert syndrome.",
        },
        "albumin": {
            "name": "Albumin",
            "range": "3.5-5.0 g/dL",
            "units": "g/dL",
            "notes": "Low in liver disease, malnutrition, nephrotic syndrome. Correct calcium for low albumin.",
        },
        "tsh": {
            "name": "TSH (Thyroid Stimulating Hormone)",
            "range": "0.4-4.0 mIU/L",
            "units": "mIU/L",
            "notes": "High TSH = hypothyroidism. Low TSH = hyperthyroidism. Check free T4 if abnormal.",
        },
        "free_t4": {
            "name": "Free T4 (Thyroxine)",
            "range": "0.8-1.8 ng/dL",
            "units": "ng/dL",
            "notes": "Interpret with TSH. Low T4 + high TSH = primary hypothyroidism.",
        },
        "troponin": {
            "name": "Troponin I/T",
            "range": "<0.04 ng/mL (varies by assay)",
            "units": "ng/mL",
            "notes": "Elevated in MI. Also elevated in PE, myocarditis, renal failure, sepsis.",
        },
        "bnp": {
            "name": "BNP (B-type Natriuretic Peptide)",
            "range": "<100 pg/mL",
            "units": "pg/mL",
            "notes": "Heart failure unlikely if <100. >400 suggests HF. 100-400 is gray zone.",
        },
        "cholesterol": {
            "name": "Total Cholesterol",
            "range": "<200 mg/dL (desirable)",
            "units": "mg/dL",
            "notes": "Borderline: 200-239 mg/dL. High: ≥240 mg/dL.",
        },
        "ldl": {
            "name": "LDL Cholesterol",
            "range": "<100 mg/dL (optimal)",
            "units": "mg/dL",
            "notes": "Target <70 for very high CV risk. Near optimal: 100-129. Borderline: 130-159.",
        },
        "hdl": {
            "name": "HDL Cholesterol",
            "range": "≥40 mg/dL (male), ≥50 mg/dL (female)",
            "units": "mg/dL",
            "notes": "Low HDL is CV risk factor. High HDL (≥60) is protective.",
        },
        "triglycerides": {
            "name": "Triglycerides",
            "range": "<150 mg/dL",
            "units": "mg/dL",
            "notes": "Borderline: 150-199. High: 200-499. Very high (>500): pancreatitis risk.",
        },
    }

    # Try direct match
    if test_name in lab_db:
        lab = lab_db[test_name]
        return f"{lab['name']}:\n  Reference Range: {lab['range']}\n  Units: {lab['units']}\n  Notes: {lab['notes']}"

    # Try partial match
    matches = []
    for key, lab in lab_db.items():
        if test_name in key or test_name in lab["name"].lower():
            matches.append(f"  {lab['name']}: {lab['range']}")

    if matches:
        return f"Found {len(matches)} tests matching '{test_name}':\n" + "\n".join(matches)

    available = ", ".join(sorted(lab_db.keys()))
    return f"Test '{test_name}' not found. Available tests: {available}"
