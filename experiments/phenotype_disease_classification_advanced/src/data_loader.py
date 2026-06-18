"""
data_loader.py
Load REAL patient data from Phenopacket-Store and expert annotations from phenotype.hpoa.

Patient Data Source: Phenopacket-Store v0.1.26
===============================================
- 9,588 real patients from published case reports
- 694 OMIM diseases, 4,267 HPO terms
- Each patient has observed + excluded HPO features
- Reference: Danis D, et al. "Phenopacket-Store: A collection of
  GA4GH phenopackets." (2024)

Expert Knowledge Source: HPO Annotations (phenotype.hpoa)
=========================================================
- Disease-phenotype annotations with evidence codes:
  - TAS (Traceable Author Statement) = expert-curated from published literature
  - PCS (Published Clinical Study) = from clinical studies
  - IEA (Inferred from Electronic Annotation) = computationally derived
- Uses OMIM IDs -> directly maps to Phenopacket-Store diseases
- Reference: Kohler S, et al. "The Human Phenotype Ontology in 2021."
  NAR 2021;49(D1):D1207-D1217. PMID: 33264411
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict

DATA_DIR = Path(__file__).parent.parent / "data"
PHENOPACKETS_DIR = DATA_DIR / "all_phenopackets" / "0.1.26"
HPOA_PATH = DATA_DIR / "phenotype.hpoa"

# Selected 9 diseases: >= 20 patients in Phenopacket-Store + >= 5 TAS/PCS annotations
SELECTED_DISEASES = [
    "OMIM:612164",  # Developmental and epileptic encephalopathy 4 (462 patients, 27 TAS/PCS)
    "OMIM:162200",  # Neurofibromatosis, type 1 (405 patients, 56 TAS/PCS)
    "OMIM:148050",  # KBG syndrome (333 patients, 41 TAS/PCS)
    "OMIM:162000",  # Tubulointerstitial kidney disease, AD, 1 (199 patients, 39 TAS/PCS)
    "OMIM:612313",  # Glass syndrome (157 patients, 58 TAS/PCS)
    "OMIM:151660",  # Lipodystrophy, familial partial, type 2 (127 patients, 71 TAS/PCS)
    "OMIM:610253",  # Kleefstra syndrome 1 (125 patients, 89 TAS/PCS)
    "OMIM:616364",  # White-Sutton syndrome (117 patients, 138 TAS/PCS)
    "OMIM:117360",  # Spinocerebellar ataxia 29 (104 patients, 141 TAS/PCS)
]


def parse_phenopackets(disease_ids=None):
    """
    Parse all phenopacket JSONs from Phenopacket-Store.

    Returns a list of dicts, each with:
        - patient_id: str
        - disease_id: OMIM ID (e.g., "OMIM:612164")
        - disease_name: str
        - observed_hpo: list of HPO IDs (observed phenotypes)
        - excluded_hpo: list of HPO IDs (explicitly excluded phenotypes)
        - pmid: publication reference
    """
    if disease_ids is None:
        disease_ids = SELECTED_DISEASES

    disease_id_set = set(disease_ids)
    patients = []

    for gene_dir in sorted(PHENOPACKETS_DIR.iterdir()):
        if not gene_dir.is_dir():
            continue
        for json_file in gene_dir.glob("*.json"):
            try:
                with open(json_file) as f:
                    pp = json.load(f)
            except (json.JSONDecodeError, IOError):
                continue

            # Extract disease ID
            disease_id = None
            disease_name = None

            # Try diseases array first
            if pp.get("diseases"):
                d = pp["diseases"][0].get("term", {})
                disease_id = d.get("id")
                disease_name = d.get("label")

            # Fallback to interpretations
            if disease_id is None and pp.get("interpretations"):
                interp = pp["interpretations"][0]
                diag = interp.get("diagnosis", {})
                d = diag.get("disease", {})
                disease_id = d.get("id")
                disease_name = d.get("label")

            if disease_id is None or disease_id not in disease_id_set:
                continue

            # Extract phenotypic features
            observed = []
            excluded = []
            for feat in pp.get("phenotypicFeatures", []):
                hpo_id = feat.get("type", {}).get("id")
                if hpo_id is None:
                    continue
                if feat.get("excluded", False):
                    excluded.append(hpo_id)
                else:
                    observed.append(hpo_id)

            # Extract PMID
            pmid = None
            for ref in pp.get("metaData", {}).get("externalReferences", []):
                ref_id = ref.get("id", "")
                if ref_id.startswith("PMID:"):
                    pmid = ref_id
                    break

            patients.append({
                "patient_id": pp.get("id", json_file.stem),
                "disease_id": disease_id,
                "disease_name": disease_name,
                "observed_hpo": observed,
                "excluded_hpo": excluded,
                "pmid": pmid,
            })

    print(f"Parsed {len(patients)} patients for {len(disease_id_set)} diseases")
    return patients


def parse_hpoa(hpoa_path=None, evidence_filter=("TAS", "PCS")):
    """
    Parse phenotype.hpoa to extract expert-curated disease-phenotype annotations.

    Args:
        hpoa_path: path to phenotype.hpoa
        evidence_filter: tuple of evidence codes to include (TAS, PCS are expert-curated)

    Returns:
        DataFrame with columns: database_id, disease_name, hpo_id, evidence, frequency
    """
    if hpoa_path is None:
        hpoa_path = HPOA_PATH

    rows = []
    with open(hpoa_path) as f:
        for line in f:
            if line.startswith("#"):
                continue
            parts = line.strip().split("\t")
            if len(parts) < 6:
                continue
            if parts[0] == "database_id":  # header
                continue

            database_id = parts[0]
            disease_name = parts[1]
            qualifier = parts[2]
            hpo_id = parts[3]
            evidence = parts[5]
            frequency = parts[7] if len(parts) > 7 else ""

            # Only OMIM diseases
            if not database_id.startswith("OMIM:"):
                continue

            # Only expert-curated evidence
            if evidence not in evidence_filter:
                continue

            # Skip negated annotations (qualifier = NOT)
            if qualifier.upper() == "NOT":
                continue

            rows.append({
                "database_id": database_id,
                "disease_name": disease_name,
                "hpo_id": hpo_id,
                "evidence": evidence,
                "frequency": frequency,
            })

    df = pd.DataFrame(rows)
    print(f"Parsed {len(df)} TAS/PCS annotations for {df['database_id'].nunique()} OMIM diseases")
    return df


def build_feature_matrix(patients, hpoa_df=None, disease_ids=None):
    """
    Build feature matrix X and label vector y from real patient data.

    Feature columns are the union of all HPO terms observed across patients
    of the selected diseases.

    Args:
        patients: list of patient dicts from parse_phenopackets()
        hpoa_df: DataFrame from parse_hpoa() (used to get expert HPO terms)
        disease_ids: list of OMIM IDs to include

    Returns:
        X: numpy array (n_patients x n_features), binary
        y: numpy array of disease IDs
        feature_names: list of HPO IDs (column names)
        disease_names: dict mapping disease_id -> disease_name
        disease_label_map: dict mapping disease_id -> short label for display
    """
    if disease_ids is None:
        disease_ids = SELECTED_DISEASES

    disease_id_set = set(disease_ids)

    # Filter patients
    filtered = [p for p in patients if p["disease_id"] in disease_id_set]

    # Collect all HPO terms used by patients
    all_hpo = set()
    for p in filtered:
        all_hpo.update(p["observed_hpo"])

    # Also include expert HPO terms from hpoa so they're in the feature space
    if hpoa_df is not None:
        expert_hpo = set(
            hpoa_df[hpoa_df["database_id"].isin(disease_id_set)]["hpo_id"].tolist()
        )
        all_hpo.update(expert_hpo)

    feature_names = sorted(all_hpo)
    feature_idx = {hpo: i for i, hpo in enumerate(feature_names)}

    # Build matrix
    X = np.zeros((len(filtered), len(feature_names)), dtype=np.float64)
    y = []
    patient_ids = []
    disease_names = {}

    for i, p in enumerate(filtered):
        for hpo in p["observed_hpo"]:
            if hpo in feature_idx:
                X[i, feature_idx[hpo]] = 1.0
        # Excluded phenotypes stay as 0 (not observed)
        y.append(p["disease_id"])
        patient_ids.append(p["patient_id"])
        if p["disease_id"] not in disease_names:
            disease_names[p["disease_id"]] = p["disease_name"]

    y = np.array(y)

    print(f"\nFeature matrix built:")
    print(f"  Patients: {X.shape[0]}")
    print(f"  Features (HPO terms): {X.shape[1]}")
    print(f"  Diseases: {len(disease_names)}")
    print(f"  Sparsity: {1 - X.mean():.3f}")

    # Per-disease stats
    for did in disease_ids:
        n = np.sum(y == did)
        name = disease_names.get(did, did)
        print(f"    {did}: {n} patients - {name}")

    return X, y, feature_names, disease_names, patient_ids


def get_expert_annotations(hpoa_df, disease_ids=None):
    """
    Get expert-curated (TAS/PCS) HPO annotations for each disease.

    Returns:
        dict mapping disease_id -> list of dicts with:
            - hpo_id: HPO ID
            - evidence: TAS or PCS
            - frequency: frequency annotation if available
    """
    if disease_ids is None:
        disease_ids = SELECTED_DISEASES

    expert = {}
    for did in disease_ids:
        disease_rows = hpoa_df[hpoa_df["database_id"] == did]
        annotations = []
        for _, row in disease_rows.iterrows():
            annotations.append({
                "hpo_id": row["hpo_id"],
                "evidence": row["evidence"],
                "frequency": row.get("frequency", ""),
            })
        expert[did] = annotations

    return expert


def load_dataset(disease_ids=None):
    """
    Main entry point: load real patient data and expert annotations.

    Returns:
        data: dict with:
            - X: Feature matrix (n_patients x n_features), binary
            - y: Labels (OMIM disease IDs)
            - feature_names: list of HPO IDs (feature columns)
            - disease_names: dict {disease_id: disease_name}
            - disease_ids: list of selected disease IDs
            - expert_annotations: dict {disease_id: [annotation_dicts]}
            - hpoa_df: full phenotype.hpoa DataFrame (TAS/PCS only)
            - patient_ids: list of patient IDs
            - n_patients_per_disease: dict {disease_id: count}
    """
    if disease_ids is None:
        disease_ids = SELECTED_DISEASES

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("Loading REAL patient data from Phenopacket-Store")
    print("Expert annotations from phenotype.hpoa (TAS/PCS)")
    print("=" * 70)

    # Step 1: Parse phenotype.hpoa
    print("\n[1] Parsing phenotype.hpoa (expert annotations)...")
    hpoa_df = parse_hpoa()

    # Step 2: Parse phenopackets
    print("\n[2] Parsing phenopacket JSONs (real patients)...")
    patients = parse_phenopackets(disease_ids)

    # Step 3: Build feature matrix
    print("\n[3] Building feature matrix...")
    X, y, feature_names, disease_names, patient_ids = build_feature_matrix(
        patients, hpoa_df, disease_ids
    )

    # Step 4: Get expert annotations
    print("\n[4] Extracting expert annotations (TAS/PCS)...")
    expert_annotations = get_expert_annotations(hpoa_df, disease_ids)

    for did in disease_ids:
        n_annot = len(expert_annotations.get(did, []))
        name = disease_names.get(did, did)
        print(f"    {did}: {n_annot} TAS/PCS annotations - {name}")

    # Per-disease patient counts
    n_patients_per_disease = {}
    for did in disease_ids:
        n_patients_per_disease[did] = int(np.sum(y == did))

    data = {
        "X": X,
        "y": y,
        "feature_names": feature_names,
        "disease_names": disease_names,
        "disease_ids": disease_ids,
        "expert_annotations": expert_annotations,
        "hpoa_df": hpoa_df,
        "patient_ids": patient_ids,
        "n_patients_per_disease": n_patients_per_disease,
    }

    # Save processed dataset
    df_patients = pd.DataFrame(X, columns=feature_names)
    df_patients["disease_id"] = y
    df_patients["patient_id"] = patient_ids
    df_patients.to_csv(DATA_DIR / "processed_dataset.csv", index=False)
    print(f"\nSaved processed dataset to {DATA_DIR / 'processed_dataset.csv'}")

    return data


if __name__ == "__main__":
    print("=" * 70)
    print("Loading dataset with REAL patients from Phenopacket-Store")
    print("Expert source: phenotype.hpoa TAS/PCS annotations")
    print("Reference: Kohler S, et al. NAR 2021. PMID: 33264411")
    print("=" * 70)

    data = load_dataset()

    print("\n" + "=" * 70)
    print("EXPERT-CURATED PHENOTYPES (TAS/PCS from phenotype.hpoa)")
    print("=" * 70)

    for did in data["disease_ids"][:3]:
        annots = data["expert_annotations"].get(did, [])
        name = data["disease_names"].get(did, did)
        print(f"\n{name} ({did}):")
        for a in annots[:5]:
            print(f"  [{a['evidence']}] {a['hpo_id']}")
        if len(annots) > 5:
            print(f"  ... ({len(annots)} total expert-curated annotations)")
