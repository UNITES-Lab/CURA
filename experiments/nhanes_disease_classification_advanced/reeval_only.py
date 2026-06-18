#!/usr/bin/env python3
"""
reeval_only.py
Re-run ONLY the classification evaluation using the same feature sets
from the previous experiment, but with the fixed per-fold imputation
(no data leakage).

This avoids re-running the CURA LLM pipeline.
"""

import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from data_loader import load_dataset
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, recall_score

try:
    from xgboost import XGBClassifier
except ImportError:
    print("xgboost not available, will skip XGBoost")
    XGBClassifier = None


# Feature lists from previous experiment (20260213_135201)
EXPERT_FEATURES = [
    "Age", "Sex", "Cotinine", "Alcohol_Use", "Physical_Activity",
    "BMI", "Waist_Circumference", "Systolic_BP", "Diastolic_BP",
    "Fasting_Glucose", "Total_Cholesterol", "HDL_Cholesterol", "Triglycerides"
]

CURA_FEATURES = [
    "ALT", "Age", "Fasting_Glucose", "HDL_Cholesterol", "Platelets",
    "Systolic_BP", "BMI", "Cotinine", "GGT", "LDL_Cholesterol",
    "Waist_Circumference", "eGFR", "Sex"
]

DISEASES = [
    "Diabetes", "Hypertension", "High_Cholesterol", "CHD", "Stroke",
    "Asthma", "Arthritis", "Depression", "Liver_Disease"
]


def evaluate_disease(X, y_binary, feature_indices, classifier, cv=5):
    """Evaluate a single disease with per-fold imputation (no leakage)."""
    valid_mask = ~np.isnan(y_binary)
    X_valid = X[valid_mask][:, feature_indices]
    y_valid = y_binary[valid_mask].astype(int)

    n_pos = int(y_valid.sum())
    n_neg = int(len(y_valid) - n_pos)
    if n_pos < 10 or n_neg < 10:
        return {'AUC': np.nan, 'Recall': np.nan}

    # Balance
    n_min = min(n_pos, n_neg)
    rng = np.random.RandomState(42)
    pos_idx = rng.choice(np.where(y_valid == 1)[0], n_min, replace=False)
    neg_idx = rng.choice(np.where(y_valid == 0)[0], n_min, replace=False)
    bal_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(bal_idx)
    X_bal = X_valid[bal_idx]
    y_bal = y_valid[bal_idx]

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    aucs, recalls = [], []

    for train_idx, test_idx in cv_splitter.split(X_bal, y_bal):
        X_train, X_test = X_bal[train_idx].copy(), X_bal[test_idx].copy()
        y_train, y_test = y_bal[train_idx], y_bal[test_idx]

        # Per-fold median imputation (fit on train only)
        for col_i in range(X_train.shape[1]):
            train_col = X_train[:, col_i]
            nan_train = np.isnan(train_col)
            median_val = np.nanmedian(train_col)
            if np.isnan(median_val):
                median_val = 0.0
            if nan_train.any():
                X_train[nan_train, col_i] = median_val
            nan_test = np.isnan(X_test[:, col_i])
            if nan_test.any():
                X_test[nan_test, col_i] = median_val

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        from sklearn.base import clone
        clf = clone(classifier)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        if hasattr(clf, 'predict_proba'):
            y_prob = clf.predict_proba(X_test)
            y_prob = y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob[:, 1]
        elif hasattr(clf, 'decision_function'):
            y_prob = clf.decision_function(X_test)
        else:
            y_prob = y_pred.astype(float)

        try:
            aucs.append(roc_auc_score(y_test, y_prob))
        except ValueError:
            pass
        recalls.append(recall_score(y_test, y_pred, zero_division=0))

    return {
        'AUC': float(np.mean(aucs)) if aucs else np.nan,
        'Recall': float(np.mean(recalls)) if recalls else np.nan,
    }


def main():
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 80)
    print("NHANES Re-evaluation (eval-only, fixed per-fold imputation)")
    print("Using SAME feature sets from previous experiment")
    print("=" * 80)

    # Load data WITHOUT global imputation
    print("\n[Step 1] Loading data (impute=False)")
    data = load_dataset(impute=False)

    feature_names = data['feature_names']

    # Map feature names to indices
    expert_indices = [feature_names.index(f) for f in EXPERT_FEATURES]
    cura_indices = [feature_names.index(f) for f in CURA_FEATURES]

    print(f"\n  Expert features ({len(expert_indices)}): {EXPERT_FEATURES}")
    print(f"  CURA features ({len(cura_indices)}): {CURA_FEATURES}")

    # Classifiers
    classifiers = {}
    if XGBClassifier is not None:
        classifiers['XGBoost'] = XGBClassifier(
            n_estimators=100, eval_metric='logloss', random_state=42,
            verbosity=0)
    classifiers['RandomForest'] = RandomForestClassifier(
        n_estimators=100, class_weight='balanced', random_state=42)
    classifiers['Lasso'] = LogisticRegression(
        penalty='l1', solver='saga', class_weight='balanced',
        max_iter=5000, random_state=42)

    # Evaluate
    print(f"\n[Step 2] Evaluating {len(DISEASES)} diseases x "
          f"{len(classifiers)} classifiers")

    results = {}
    for clf_name, clf in classifiers.items():
        print(f"\n  {clf_name}:")
        results[clf_name] = {'expert': {}, 'cura': {}}

        for disease in DISEASES:
            if disease not in data['disease_labels']:
                continue
            y_binary = data['disease_labels'][disease]

            expert_r = evaluate_disease(
                data['X'], y_binary, expert_indices, clf)
            cura_r = evaluate_disease(
                data['X'], y_binary, cura_indices, clf)

            results[clf_name]['expert'][disease] = expert_r
            results[clf_name]['cura'][disease] = cura_r

            e_auc = expert_r['AUC']
            b_auc = cura_r['AUC']
            marker = " *" if b_auc > e_auc else ""
            print(f"    {disease:20s}  Expert={e_auc:.3f}  "
                  f"CURA={b_auc:.3f}{marker}")

    # Summary
    print("\n" + "=" * 80)
    print("Summary (CURA - Expert)")
    auc_diffs = []
    recall_diffs = []
    for clf_name in classifiers:
        for disease in DISEASES:
            e = results[clf_name]['expert'].get(disease, {})
            b = results[clf_name]['cura'].get(disease, {})
            if not np.isnan(e.get('AUC', np.nan)) and not np.isnan(b.get('AUC', np.nan)):
                auc_diffs.append(b['AUC'] - e['AUC'])
                recall_diffs.append(b['Recall'] - e['Recall'])

    print(f"  ΔAUC    = {np.mean(auc_diffs):+.4f} ± {np.std(auc_diffs):.4f}")
    print(f"  ΔRecall = {np.mean(recall_diffs):+.4f} ± {np.std(recall_diffs):.4f}")

    # Save
    report = {
        'timestamp': timestamp,
        'note': 'Re-evaluation with fixed per-fold imputation (no data leakage)',
        'features': {
            'expert': EXPERT_FEATURES,
            'cura': CURA_FEATURES,
        },
        'results': results,
    }

    def to_serial(obj):
        if isinstance(obj, dict):
            return {k: to_serial(v) for k, v in obj.items()}
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    report_path = output_dir / f"reeval_report_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(to_serial(report), f, indent=2)

    # CSV
    rows = []
    for clf_name in classifiers:
        for feat_type in ['expert', 'cura']:
            for disease in DISEASES:
                m = results[clf_name][feat_type].get(disease, {})
                rows.append({
                    'Classifier': clf_name, 'Features': feat_type,
                    'Disease': disease,
                    'AUC': m.get('AUC', np.nan),
                    'Recall': m.get('Recall', np.nan),
                })
    csv_path = output_dir / f"reeval_results_{timestamp}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"\n[Saved]")
    print(f"  * {report_path}")
    print(f"  * {csv_path}")


if __name__ == "__main__":
    main()
