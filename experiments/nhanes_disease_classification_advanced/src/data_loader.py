"""
data_loader.py
Load NHANES 2017-2018 data for multi-disease classification.

Data Source: CDC National Health and Nutrition Examination Survey (NHANES) 2017-2018
================================================================================
- Public-use files: https://wwwn.cdc.gov/nchs/nhanes/
- SAS transport (XPT) format, freely downloadable
- Includes demographics, body measures, blood pressure, lab results,
  medical conditions, lifestyle questionnaires

Expert Knowledge Source: WHO STEPS Protocol
================================================================================
- WHO STEPwise approach to NCD risk factor surveillance
- 13 core variables for non-communicable disease surveillance
- Reference: WHO. "The WHO STEPwise approach to NCD risk factor
  surveillance (STEPS)." 2017.
"""

import os
import urllib.request
import numpy as np
import pandas as pd
from pathlib import Path
from collections import OrderedDict

DATA_DIR = Path(__file__).parent.parent / "data"

NHANES_BASE_URL = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/2017/DataFiles/"

# NHANES 2017-2018 XPT files needed (lowercase .xpt per CDC convention)
NHANES_FILES = OrderedDict({
    "DEMO": "DEMO_J.xpt",
    "BMX": "BMX_J.xpt",
    "BPX": "BPX_J.xpt",
    "BIOPRO": "BIOPRO_J.xpt",
    "CBC": "CBC_J.xpt",
    "HDL": "HDL_J.xpt",
    "TRIGLY": "TRIGLY_J.xpt",
    "TCHOL": "TCHOL_J.xpt",
    "GHB": "GHB_J.xpt",
    "GLU": "GLU_J.xpt",
    "COT": "COT_J.xpt",
    "DIQ": "DIQ_J.xpt",
    "BPQ": "BPQ_J.xpt",
    "MCQ": "MCQ_J.xpt",
    "DPQ": "DPQ_J.xpt",
    "SMQ": "SMQ_J.xpt",
    "ALQ": "ALQ_J.xpt",
    "PAQ": "PAQ_J.xpt",
})

# Full feature space (~45 clinical features)
# Maps friendly name -> list of candidate NHANES column names (first found is used)
FEATURE_COLUMNS = OrderedDict([
    # Demographics (2)
    ("Age", ["RIDAGEYR"]),
    ("Sex", ["RIAGENDR"]),
    # Body Measures (4)
    ("BMI", ["BMXBMI"]),
    ("Waist_Circumference", ["BMXWAIST"]),
    ("Height", ["BMXHT"]),
    ("Weight", ["BMXWT"]),
    # Blood Pressure (3) - try oscillometric then auscultatory
    ("Systolic_BP", ["BPXOSY1", "BPXSY1"]),
    ("Diastolic_BP", ["BPXODI1", "BPXDI1"]),
    ("Pulse", ["BPXPLS", "BPXOPLS1"]),
    # Lifestyle (3)
    ("Tobacco_Use", ["SMQ020"]),
    ("Alcohol_Use", ["ALQ130"]),
    ("Physical_Activity", ["PAQ650"]),
    # Biochemistry Panel (17) - from BIOPRO_J and dedicated files
    ("Albumin", ["LBXSAL"]),
    ("ALP", ["LBXSAPSI"]),
    ("ALT", ["LBXSATSI"]),
    ("AST", ["LBXSASSI"]),
    ("BUN", ["LBXSBU"]),
    ("Calcium", ["LBXSCA"]),
    ("Total_Cholesterol", ["LBXTC", "LBXSCH"]),
    ("CO2", ["LBXSC3SI"]),
    ("Creatinine", ["LBXSCR"]),
    ("GGT", ["LBXSGTSI"]),
    ("Fasting_Glucose", ["LBXGLU", "LBXSGL"]),
    ("Iron", ["LBXSIR"]),
    ("LDH", ["LBXSLDSI"]),
    ("Phosphorus", ["LBXSPH"]),
    ("Bilirubin", ["LBXSTB"]),
    ("Total_Protein", ["LBXSTP"]),
    ("Uric_Acid", ["LBXSUA"]),
    # CBC (10) - from CBC_J
    ("WBC", ["LBXWBCSI"]),
    ("RBC", ["LBXRBCSI"]),
    ("Hemoglobin", ["LBXHGB"]),
    ("Hematocrit", ["LBXHCT"]),
    ("MCV", ["LBXMCVSI"]),
    ("MCH", ["LBXMC"]),
    ("MCHC", ["LBXMCHSI"]),
    ("RDW", ["LBXRDW"]),
    ("Platelets", ["LBXPLTSI"]),
    ("MPV", ["LBXMPSI"]),
    # Lipids (3)
    ("HDL_Cholesterol", ["LBDHDD"]),
    ("LDL_Cholesterol", ["LBDLDL"]),
    ("Triglycerides", ["LBXTR"]),
    # Other (3)
    ("HbA1c", ["LBXGH"]),
    ("Cotinine", ["LBXCOT"]),
    ("eGFR", None),  # Derived from Creatinine, Age, Sex
])

# Disease outcome definitions
DISEASE_NAMES = [
    "Diabetes",
    "Hypertension",
    "High_Cholesterol",
    "CHD",
    "Heart_Attack",
    "CHF",
    "Angina",
    "Stroke",
    "Asthma",
    "COPD",
    "Chronic_Bronchitis",
    "Emphysema",
    "Arthritis",
    "Thyroid",
    "Cancer",
    "Depression",
    "Liver_Disease",
]


def download_nhanes_files(data_dir=None):
    """Download NHANES 2017-2018 XPT files from CDC."""
    if data_dir is None:
        data_dir = DATA_DIR
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    downloaded = {}
    for key, filename in NHANES_FILES.items():
        filepath = data_dir / filename
        if filepath.exists():
            print(f"  [cached] {filename}")
            downloaded[key] = filepath
            continue

        url = NHANES_BASE_URL + filename
        print(f"  Downloading {filename}...", end=" ", flush=True)
        try:
            urllib.request.urlretrieve(url, filepath)
            print("OK")
            downloaded[key] = filepath
        except Exception as e:
            print(f"FAILED: {e}")

    return downloaded


def load_xpt_files(downloaded_files):
    """Load and merge all NHANES XPT files on SEQN."""
    dataframes = {}
    for key, filepath in downloaded_files.items():
        try:
            df = pd.read_sas(filepath, format='xport', encoding='utf-8')
            if 'SEQN' not in df.columns:
                print(f"  Warning: {key} has no SEQN column, skipping")
                continue
            df['SEQN'] = df['SEQN'].astype(int)
            dataframes[key] = df
            print(f"  Loaded {key}: {len(df)} rows, {len(df.columns)} columns")
        except Exception as e:
            print(f"  Error loading {key}: {e}")

    if 'DEMO' not in dataframes:
        raise RuntimeError("DEMO file is required but could not be loaded")

    # Start with demographics and merge all others
    merged = dataframes['DEMO'][['SEQN']].copy()
    for key, df in dataframes.items():
        # Drop duplicate SEQN column before merge
        cols_to_merge = [c for c in df.columns if c not in merged.columns or c == 'SEQN']
        merged = merged.merge(df[cols_to_merge], on='SEQN', how='left')

    print(f"\n  Merged dataset: {len(merged)} participants, {len(merged.columns)} columns")
    return merged, dataframes


def compute_egfr(creatinine, age, sex):
    """
    Compute eGFR using CKD-EPI 2021 equation (race-free).

    Args:
        creatinine: serum creatinine in mg/dL
        age: age in years
        sex: NHANES coding (1=male, 2=female)

    Returns:
        eGFR in mL/min/1.73m^2
    """
    # CKD-EPI 2021 parameters
    kappa = np.where(sex == 2, 0.7, 0.9)
    alpha = np.where(sex == 2, -0.241, -0.302)
    sex_factor = np.where(sex == 2, 1.012, 1.0)

    scr_over_kappa = creatinine / kappa
    min_term = np.minimum(scr_over_kappa, 1.0)
    max_term = np.maximum(scr_over_kappa, 1.0)

    egfr = (142
            * np.power(min_term, alpha)
            * np.power(max_term, -1.200)
            * np.power(0.9938, age)
            * sex_factor)

    return egfr


def extract_features(merged, dataframes):
    """
    Extract ~45 clinical features from merged NHANES data.

    Returns:
        X: numpy array (n_participants x n_features)
        feature_names: list of feature names (friendly names)
        nhanes_columns: dict mapping friendly name -> actual NHANES column used
    """
    available_cols = set(merged.columns)
    feature_data = OrderedDict()
    nhanes_columns = {}

    for feat_name, candidates in FEATURE_COLUMNS.items():
        if feat_name == "eGFR":
            continue  # Derived later

        if candidates is None:
            continue

        # Find the first available column
        col_found = None
        for col in candidates:
            if col in available_cols:
                col_found = col
                break

        if col_found is None:
            print(f"  Warning: No column found for {feat_name} "
                  f"(tried {candidates})")
            continue

        values = merged[col_found].copy()

        # Handle NHANES special codes for questionnaire items
        if feat_name in ("Tobacco_Use", "Physical_Activity"):
            # 1=Yes, 2=No, 7=Refused, 9=Don't know -> binary 1/0
            values = values.replace({7: np.nan, 9: np.nan})
            values = values.map({1: 1, 2: 0}).astype(float)
        elif feat_name == "Alcohol_Use":
            # Numeric drinks/day; 777=Refused, 999=Don't know
            values = values.replace({777: np.nan, 999: np.nan})

        feature_data[feat_name] = values
        nhanes_columns[feat_name] = col_found

    # Compute eGFR from Creatinine, Age, Sex
    if "Creatinine" in feature_data and "Age" in feature_data and "Sex" in feature_data:
        creatinine = feature_data["Creatinine"].values
        age = feature_data["Age"].values
        sex = feature_data["Sex"].values
        mask = ~(np.isnan(creatinine) | np.isnan(age) | np.isnan(sex))
        egfr = np.full(len(creatinine), np.nan)
        if mask.any():
            egfr[mask] = compute_egfr(creatinine[mask], age[mask], sex[mask])
        feature_data["eGFR"] = pd.Series(egfr, index=merged.index)
        nhanes_columns["eGFR"] = "derived(LBXSCR, RIDAGEYR, RIAGENDR)"
        print(f"  Computed eGFR for {mask.sum()} participants")

    # Build feature matrix
    feature_names = list(feature_data.keys())
    X = np.column_stack([feature_data[f].values for f in feature_names])

    print(f"\n  Extracted {len(feature_names)} features:")
    for i, name in enumerate(feature_names):
        n_valid = np.sum(~np.isnan(X[:, i]))
        n_total = X.shape[0]
        nhanes_col = nhanes_columns.get(name, "derived")
        print(f"    {i+1:2d}. {name:25s} ({nhanes_col:15s}) "
              f"- {n_valid}/{n_total} valid ({100*n_valid/n_total:.0f}%)")

    return X, feature_names, nhanes_columns


def extract_disease_labels(merged, dataframes):
    """
    Extract 10 disease binary labels from questionnaire data.

    Returns:
        disease_labels: dict mapping disease name -> numpy array (1=positive, 0=negative, NaN=missing)
    """
    available_cols = set(merged.columns)
    disease_labels = OrderedDict()

    def _binary_from_col(col_name, merged):
        """Convert NHANES binary question (1=Yes, 2=No) to 0/1."""
        if col_name not in available_cols:
            return None
        vals = merged[col_name].copy()
        result = np.full(len(vals), np.nan)
        result[vals == 1] = 1  # Yes
        result[vals == 2] = 0  # No
        return result

    # 1. Diabetes: DIQ010 (1=Yes, 2=No, 3=Borderline)
    if "DIQ010" in available_cols:
        vals = merged["DIQ010"]
        result = np.full(len(vals), np.nan)
        result[vals == 1] = 1
        result[(vals == 2) | (vals == 3)] = 0
        disease_labels["Diabetes"] = result

    # 2. Hypertension: BPQ020
    result = _binary_from_col("BPQ020", merged)
    if result is not None:
        disease_labels["Hypertension"] = result

    # 3. High Cholesterol: BPQ080
    result = _binary_from_col("BPQ080", merged)
    if result is not None:
        disease_labels["High_Cholesterol"] = result

    # 4. CHD: MCQ160C
    result = _binary_from_col("MCQ160C", merged)
    if result is not None:
        disease_labels["CHD"] = result

    # 5. Stroke: MCQ160F
    result = _binary_from_col("MCQ160F", merged)
    if result is not None:
        disease_labels["Stroke"] = result

    # 6. Asthma: MCQ010
    result = _binary_from_col("MCQ010", merged)
    if result is not None:
        disease_labels["Asthma"] = result

    # 7. Arthritis: MCQ160A
    result = _binary_from_col("MCQ160A", merged)
    if result is not None:
        disease_labels["Arthritis"] = result

    # 8. Depression: PHQ-9 score >= 10
    phq9_cols = ["DPQ010", "DPQ020", "DPQ030", "DPQ040", "DPQ050",
                 "DPQ060", "DPQ070", "DPQ080", "DPQ090"]
    phq9_available = [c for c in phq9_cols if c in available_cols]
    if len(phq9_available) == 9:
        phq9_data = merged[phq9_cols].copy()
        # Replace refused(7)/don't know(9) with NaN
        phq9_data = phq9_data.replace({7: np.nan, 9: np.nan})
        # Only compute score if all 9 items are valid
        phq9_valid = ~phq9_data.isnull().any(axis=1)
        phq9_score = phq9_data.sum(axis=1)
        result = np.full(len(merged), np.nan)
        result[phq9_valid] = (phq9_score[phq9_valid] >= 10).astype(float)
        disease_labels["Depression"] = result

    # 9. Heart Attack: MCQ160E
    result = _binary_from_col("MCQ160E", merged)
    if result is not None:
        disease_labels["Heart_Attack"] = result

    # 10. Congestive Heart Failure: MCQ160B
    result = _binary_from_col("MCQ160B", merged)
    if result is not None:
        disease_labels["CHF"] = result

    # 11. Angina: MCQ160D
    result = _binary_from_col("MCQ160D", merged)
    if result is not None:
        disease_labels["Angina"] = result

    # 12. COPD: MCQ160O
    result = _binary_from_col("MCQ160O", merged)
    if result is not None:
        disease_labels["COPD"] = result

    # 13. Chronic Bronchitis: MCQ160K
    result = _binary_from_col("MCQ160K", merged)
    if result is not None:
        disease_labels["Chronic_Bronchitis"] = result

    # 14. Emphysema: MCQ160G
    result = _binary_from_col("MCQ160G", merged)
    if result is not None:
        disease_labels["Emphysema"] = result

    # 15. Thyroid Problem: MCQ160M
    result = _binary_from_col("MCQ160M", merged)
    if result is not None:
        disease_labels["Thyroid"] = result

    # 16. Cancer: MCQ220
    result = _binary_from_col("MCQ220", merged)
    if result is not None:
        disease_labels["Cancer"] = result

    # 17. Liver Disease: MCQ160L
    result = _binary_from_col("MCQ160L", merged)
    if result is not None:
        disease_labels["Liver_Disease"] = result

    # Report
    print(f"\n  Extracted {len(disease_labels)} disease labels:")
    for name, labels in disease_labels.items():
        n_pos = int(np.nansum(labels == 1))
        n_neg = int(np.nansum(labels == 0))
        n_missing = int(np.sum(np.isnan(labels)))
        total = n_pos + n_neg
        prev = 100 * n_pos / total if total > 0 else 0
        print(f"    {name:20s}: {n_pos:5d} pos, {n_neg:5d} neg, "
              f"{n_missing:5d} missing (prevalence: {prev:.1f}%)")

    return disease_labels


def impute_and_filter(X, feature_names, disease_labels, min_age=20,
                      impute=True):
    """
    Filter to adults with lab data, and optionally impute missing values.

    Args:
        X: raw feature matrix
        feature_names: list of feature names
        disease_labels: dict of disease binary labels
        min_age: minimum age to include (default 20, adults only)
        impute: if True (default), apply median imputation on the full
                filtered dataset. Set to False when using cross-validation
                so that imputation can be done per-fold on training data
                only (avoids data leakage).

    Returns:
        X_filtered (or X_imputed if impute=True), disease_labels_filtered,
        valid_mask
    """
    n_total = X.shape[0]

    # Filter to adults
    age_idx = feature_names.index("Age") if "Age" in feature_names else None
    if age_idx is not None:
        adult_mask = X[:, age_idx] >= min_age
    else:
        adult_mask = np.ones(n_total, dtype=bool)

    # Filter to participants with at least 50% of lab features non-missing
    lab_start = feature_names.index("Albumin") if "Albumin" in feature_names else 12
    n_lab_features = X.shape[1] - lab_start
    lab_valid_frac = np.sum(~np.isnan(X[:, lab_start:]), axis=1) / max(n_lab_features, 1)
    lab_mask = lab_valid_frac >= 0.5

    valid_mask = adult_mask & lab_mask
    print(f"\n  Filtering: {n_total} total -> {valid_mask.sum()} "
          f"(adults={adult_mask.sum()}, lab_data={lab_mask.sum()})")

    X_filtered = X[valid_mask].copy()

    if impute:
        # Median imputation on the full filtered dataset.
        # WARNING: Only use this for exploratory / non-CV workflows.
        # For cross-validated evaluation, set impute=False and perform
        # per-fold imputation (fit on train, transform train+test) to
        # avoid data leakage.
        for i in range(X_filtered.shape[1]):
            col = X_filtered[:, i]
            nan_mask = np.isnan(col)
            if nan_mask.any():
                median_val = np.nanmedian(col)
                if np.isnan(median_val):
                    median_val = 0.0
                X_filtered[nan_mask, i] = median_val

        n_remaining_nan = np.sum(np.isnan(X_filtered))
        print(f"  After median imputation: {n_remaining_nan} NaN values remaining")
    else:
        n_nan = np.sum(np.isnan(X_filtered))
        print(f"  Imputation skipped (impute=False). {n_nan} NaN values "
              f"remain for per-fold imputation.")

    # Filter disease labels to same participants
    disease_labels_filtered = {}
    for name, labels in disease_labels.items():
        disease_labels_filtered[name] = labels[valid_mask]

    return X_filtered, disease_labels_filtered, valid_mask


def load_dataset(impute=True):
    """
    Main entry point: load NHANES 2017-2018 data for multi-disease classification.

    Args:
        impute: if True (default), apply median imputation on the full
                dataset (suitable for exploration / CURA feature discovery).
                Set to False for cross-validated evaluation pipelines so that
                imputation can be done per-fold on training data only,
                avoiding data leakage.

    Returns:
        data: dict with:
            - X: Feature matrix (n_participants x n_features).
                 If impute=True, NaN values are filled with column medians.
                 If impute=False, NaN values are preserved.
            - feature_names: list of friendly feature names
            - nhanes_columns: dict mapping friendly name -> NHANES column
            - disease_labels: dict mapping disease name -> binary array
            - n_participants: int
            - n_features: int
            - n_diseases: int
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Loading NHANES 2017-2018 Data")
    print("Multi-Disease Clinical Phenotyping")
    print("=" * 70)

    # Step 1: Download NHANES XPT files
    print("\n[1] Downloading NHANES 2017-2018 XPT files...")
    downloaded = download_nhanes_files()

    # Step 2: Load and merge
    print("\n[2] Loading and merging XPT files...")
    merged, dataframes = load_xpt_files(downloaded)

    # Step 3: Extract features
    print("\n[3] Extracting clinical features...")
    X, feature_names, nhanes_columns = extract_features(merged, dataframes)

    # Step 4: Extract disease labels
    print("\n[4] Extracting disease labels...")
    disease_labels = extract_disease_labels(merged, dataframes)

    # Step 5: Filter and (optionally) impute
    print("\n[5] Filtering adults and imputing missing values...")
    X, disease_labels, valid_mask = impute_and_filter(
        X, feature_names, disease_labels, impute=impute
    )

    # Summary
    print("\n" + "=" * 70)
    print("Dataset Summary")
    print("=" * 70)
    print(f"  Participants: {X.shape[0]}")
    print(f"  Features: {X.shape[1]}")
    print(f"  Diseases: {len(disease_labels)}")
    print(f"  Feature names: {', '.join(feature_names[:10])}...")

    # Per-disease summary after filtering
    print("\n  Disease prevalence (after filtering):")
    for name, labels in disease_labels.items():
        n_pos = int(np.nansum(labels == 1))
        n_neg = int(np.nansum(labels == 0))
        n_valid = n_pos + n_neg
        prev = 100 * n_pos / n_valid if n_valid > 0 else 0
        print(f"    {name:20s}: {n_pos:5d}/{n_valid:5d} ({prev:.1f}%)")

    data = {
        "X": X,
        "feature_names": feature_names,
        "nhanes_columns": nhanes_columns,
        "disease_labels": disease_labels,
        "n_participants": X.shape[0],
        "n_features": X.shape[1],
        "n_diseases": len(disease_labels),
    }

    # Save processed dataset
    df_out = pd.DataFrame(X, columns=feature_names)
    for name, labels in disease_labels.items():
        df_out[f"disease_{name}"] = labels
    csv_path = DATA_DIR / "processed_nhanes.csv"
    df_out.to_csv(csv_path, index=False)
    print(f"\n  Saved processed dataset to {csv_path}")

    return data


if __name__ == "__main__":
    print("=" * 70)
    print("NHANES 2017-2018 Data Loader")
    print("Source: CDC (https://wwwn.cdc.gov/nchs/nhanes/)")
    print("Expert: WHO STEPS Protocol (13 NCD risk factors)")
    print("=" * 70)

    data = load_dataset()

    print("\n" + "=" * 70)
    print("DATASET LOADED SUCCESSFULLY")
    print("=" * 70)
    print(f"Shape: {data['X'].shape}")
    print(f"Features: {data['feature_names']}")
    print(f"Diseases: {list(data['disease_labels'].keys())}")
