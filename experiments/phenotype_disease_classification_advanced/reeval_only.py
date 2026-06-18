#!/usr/bin/env python3
"""
reeval_only.py
Re-run ONLY the classification evaluation using the same feature sets
from the previous experiment, but with the fixed per-fold StandardScaler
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
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import roc_auc_score, recall_score, f1_score


# Feature lists from previous experiment (20260213_143805)
EXPERT_FEATURES = [
    "HP:0001263", "HP:0001249", "HP:0003635", "HP:0009125", "HP:0000750",
    "HP:0009002", "HP:0007565", "HP:0005978", "HP:0001397", "HP:0002194",
    "HP:0031936", "HP:0001572", "HP:0002155", "HP:0040217", "HP:0001252"
]

CURA_FEATURES = [
    "HP:0000164", "HP:0000750", "HP:0001249", "HP:0001252", "HP:0001263",
    "HP:0001572", "HP:0003635", "HP:0007565", "HP:0009125", "HP:0001250",
    "HP:0001397", "HP:0002155", "HP:0002194", "HP:0005978", "HP:0009002"
]


def evaluate_features(X, y, feature_indices, classifier, cv=5):
    """Evaluate with per-fold StandardScaler (fixed, no leakage)."""
    X_selected = X[:, feature_indices]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    disease_labels = le.classes_

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)

    auc_scores = []
    recall_scores_list = []
    f1_scores_list = []
    per_disease_auc = {d: [] for d in disease_labels}
    per_disease_recall = {d: [] for d in disease_labels}

    for train_idx, test_idx in cv_splitter.split(X_selected, y_encoded):
        X_train, X_test = X_selected[train_idx], X_selected[test_idx]
        y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

        # Per-fold scaling (fixed: no leakage)
        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        clf = classifier.__class__(**classifier.get_params())
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_prob = (clf.predict_proba(X_test) if hasattr(clf, 'predict_proba')
                  else None)

        # Macro AUC
        try:
            if y_prob is not None:
                from sklearn.preprocessing import label_binarize
                y_bin = label_binarize(y_test, classes=list(range(len(disease_labels))))
                auc = roc_auc_score(y_bin, y_prob, multi_class='ovr',
                                    average='macro')
                auc_scores.append(auc)
        except ValueError:
            pass

        recall_scores_list.append(
            recall_score(y_test, y_pred, average='macro', zero_division=0))
        f1_scores_list.append(
            f1_score(y_test, y_pred, average='macro', zero_division=0))

        # Per-disease
        if y_prob is not None:
            for i, disease in enumerate(disease_labels):
                y_binary = (y_test == i).astype(int)
                if y_prob.shape[1] > i and y_binary.sum() > 0:
                    try:
                        disease_auc = roc_auc_score(y_binary, y_prob[:, i])
                        per_disease_auc[disease].append(disease_auc)
                    except ValueError:
                        pass
                disease_recall = recall_score(
                    y_test == i, y_pred == i, zero_division=0)
                per_disease_recall[disease].append(disease_recall)

    per_disease_results = {}
    for disease in disease_labels:
        per_disease_results[disease] = {
            'AUC': float(np.mean(per_disease_auc[disease])) if per_disease_auc[disease] else np.nan,
            'Recall': float(np.mean(per_disease_recall[disease])) if per_disease_recall[disease] else np.nan,
        }

    return {
        'AUC': float(np.mean(auc_scores)) if auc_scores else np.nan,
        'AUC_std': float(np.std(auc_scores)) if auc_scores else np.nan,
        'Recall': float(np.mean(recall_scores_list)),
        'Recall_std': float(np.std(recall_scores_list)),
        'F1': float(np.mean(f1_scores_list)),
        'F1_std': float(np.std(f1_scores_list)),
        'per_disease': per_disease_results,
    }


def main():
    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 80)
    print("Phenotype Re-evaluation (eval-only, fixed per-fold scaler)")
    print("Using SAME feature sets from previous experiment")
    print("=" * 80)

    # Load data
    print("\n[Step 1] Loading data")
    data = load_dataset()

    feature_names = data['feature_names']

    # Map feature names to indices
    expert_indices = [feature_names.index(f) for f in EXPERT_FEATURES]
    cura_indices = [feature_names.index(f) for f in CURA_FEATURES]

    print(f"  Expert features: {len(expert_indices)}")
    print(f"  CURA features: {len(cura_indices)}")

    # Classifiers
    classifiers = {
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'LDA': LDA(),
        'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    }

    # Evaluate
    print(f"\n[Step 2] Evaluating 3 classifiers x 2 feature sets")

    results = {}
    for clf_name, clf in classifiers.items():
        print(f"\n  {clf_name}:")

        expert_m = evaluate_features(data['X'], data['y'],
                                     expert_indices, clf)
        cura_m = evaluate_features(data['X'], data['y'],
                                     cura_indices, clf)

        results[clf_name] = {
            'expert': expert_m,
            'cura': cura_m,
        }

        e_auc, b_auc = expert_m['AUC'], cura_m['AUC']
        e_rec, b_rec = expert_m['Recall'], cura_m['Recall']
        marker = " *" if b_auc > e_auc else ""
        print(f"    Expert: AUC={e_auc:.3f} Recall={e_rec:.3f}")
        print(f"    CURA: AUC={b_auc:.3f} Recall={b_rec:.3f}{marker}")

    # Summary
    print("\n" + "=" * 80)
    auc_diffs, rec_diffs, f1_diffs = [], [], []
    for clf_name in classifiers:
        e = results[clf_name]['expert']
        b = results[clf_name]['cura']
        auc_diffs.append(b['AUC'] - e['AUC'])
        rec_diffs.append(b['Recall'] - e['Recall'])
        f1_diffs.append(b['F1'] - e['F1'])

    print(f"Summary (CURA - Expert, across classifiers):")
    print(f"  ΔAUC    = {np.mean(auc_diffs):+.4f} ± {np.std(auc_diffs):.4f}")
    print(f"  ΔRecall = {np.mean(rec_diffs):+.4f} ± {np.std(rec_diffs):.4f}")
    print(f"  ΔF1     = {np.mean(f1_diffs):+.4f} ± {np.std(f1_diffs):.4f}")

    # Save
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

    report = {
        'timestamp': timestamp,
        'note': 'Re-evaluation with fixed per-fold StandardScaler (no data leakage)',
        'features': {
            'expert': EXPERT_FEATURES,
            'cura': CURA_FEATURES,
        },
        'results': to_serial(results),
    }

    report_path = output_dir / f"reeval_report_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    rows = []
    for clf_name in classifiers:
        for feat_type in ['expert', 'cura']:
            m = results[clf_name][feat_type]
            rows.append({
                'Classifier': clf_name, 'Features': feat_type,
                'AUC': m['AUC'], 'AUC_std': m['AUC_std'],
                'Recall': m['Recall'], 'Recall_std': m['Recall_std'],
                'F1': m['F1'], 'F1_std': m['F1_std'],
            })
    csv_path = output_dir / f"reeval_results_{timestamp}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"\n[Saved]")
    print(f"  * {report_path}")
    print(f"  * {csv_path}")


if __name__ == "__main__":
    main()
