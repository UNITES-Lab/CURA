#!/usr/bin/env python3
"""
run_experiment.py (Advanced Pipeline)
NHANES Multi-Disease Classification: Expert vs CURA Advanced Pipeline

Uses the FULL CURA pipeline:
  - A1 Agent (initial data analysis)
  - ExpertPanel (3 experts + moderator, multi-agent debate)
  - Theory of Mind (inter-agent perspective awareness)
  - KG Augmentation (if Neo4j available)
  - Majority voting aggregation

Evaluates 9 clinically distinct diseases with 3 classifiers.
"""

import argparse
import json
import sys
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

SRC_DIR = Path(__file__).parent / "src"
sys.path.insert(0, str(SRC_DIR))

from data_loader import load_dataset
from cura_feature_discovery import run_feature_discovery_experiment
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, recall_score

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# 9 clinically distinct diseases (no CKD due to data leakage)
TARGET_DISEASES = [
    "Diabetes", "Hypertension", "High_Cholesterol", "CHD", "Stroke",
    "Asthma", "Arthritis", "Depression", "Liver_Disease",
]


def evaluate_disease(X, y_binary, feature_indices, classifier, cv=5,
                     random_state=42):
    """Evaluate a single disease with given features and classifier."""
    X_selected = X[:, feature_indices]

    valid_mask = ~np.isnan(y_binary)
    X_valid = X_selected[valid_mask]
    y_valid = y_binary[valid_mask].astype(int)

    n_pos = int(y_valid.sum())
    n_neg = int((y_valid == 0).sum())

    if n_pos < 10 or n_neg < 10:
        return {
            'AUC': np.nan, 'AUC_std': np.nan,
            'Recall': np.nan, 'Recall_std': np.nan,
            'n_pos': n_pos, 'n_neg': n_neg, 'n_balanced': 0,
        }

    rng = np.random.RandomState(random_state)
    pos_idx = np.where(y_valid == 1)[0]
    neg_idx = np.where(y_valid == 0)[0]
    n_min = min(len(pos_idx), len(neg_idx))

    if len(pos_idx) > n_min:
        pos_idx = rng.choice(pos_idx, n_min, replace=False)
    if len(neg_idx) > n_min:
        neg_idx = rng.choice(neg_idx, n_min, replace=False)

    balanced_idx = np.concatenate([pos_idx, neg_idx])
    rng.shuffle(balanced_idx)
    X_bal = X_valid[balanced_idx]
    y_bal = y_valid[balanced_idx]

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True,
                                  random_state=random_state)
    aucs, recalls = [], []

    for train_idx, test_idx in cv_splitter.split(X_bal, y_bal):
        X_train, X_test = X_bal[train_idx].copy(), X_bal[test_idx].copy()
        y_train, y_test = y_bal[train_idx], y_bal[test_idx]

        # Per-fold median imputation: fit on train, transform both.
        # This avoids data leakage from test-fold values influencing
        # the imputation statistics.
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

        clf = clone(classifier)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)

        if hasattr(clf, 'predict_proba'):
            y_prob = clf.predict_proba(X_test)
            y_prob = y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob[:, 0]
            try:
                auc = roc_auc_score(y_test, y_prob)
            except Exception:
                auc = 0.5
        elif hasattr(clf, 'decision_function'):
            try:
                auc = roc_auc_score(y_test, clf.decision_function(X_test))
            except Exception:
                auc = 0.5
        else:
            auc = 0.5

        rec = recall_score(y_test, y_pred, zero_division=0)
        aucs.append(auc)
        recalls.append(rec)

    return {
        'AUC': float(np.mean(aucs)),
        'AUC_std': float(np.std(aucs)),
        'Recall': float(np.mean(recalls)),
        'Recall_std': float(np.std(recalls)),
        'n_pos': n_pos, 'n_neg': n_neg, 'n_balanced': n_min * 2,
    }


def run_classification_comparison(X, disease_labels, expert_indices,
                                  cura_indices):
    """Run classification with both feature sets and all classifiers."""
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("xgboost required: pip install xgboost")

    classifiers = {
        'XGBoost': XGBClassifier(
            n_estimators=100, random_state=42, eval_metric='logloss',
            verbosity=0,
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=42,
        ),
        'Lasso': LogisticRegression(
            penalty='l1', solver='saga', class_weight='balanced',
            max_iter=5000, random_state=42,
        ),
    }

    # Filter to target diseases only
    filtered_labels = {k: v for k, v in disease_labels.items()
                       if k in TARGET_DISEASES}

    results = {}
    for clf_name, clf in classifiers.items():
        print(f"\nEvaluating {clf_name}...")
        results[clf_name] = {'expert': {}, 'cura': {}}

        for disease_name, y_binary in filtered_labels.items():
            expert_metrics = evaluate_disease(
                X, y_binary, expert_indices, clf)
            results[clf_name]['expert'][disease_name] = expert_metrics

            cura_metrics = evaluate_disease(
                X, y_binary, cura_indices, clf)
            results[clf_name]['cura'][disease_name] = cura_metrics

            e_auc = expert_metrics['AUC']
            b_auc = cura_metrics['AUC']
            marker = " *" if (not np.isnan(b_auc) and not np.isnan(e_auc)
                             and b_auc > e_auc) else ""
            print(f"  {disease_name:20s}  Expert AUC={e_auc:.3f}  "
                  f"CURA AUC={b_auc:.3f}{marker}")

    return results, list(filtered_labels.keys())


def print_table(results, expert_names, cura_names, disease_names):
    """Print results table."""
    print("\n" + "=" * 100)
    print("Table: Expert vs CURA Advanced Pipeline")
    print("Pipeline: A1 Agent + ExpertPanel (3 experts) + ToM + Voting")
    print("=" * 100)

    summary_diffs = {'AUC': [], 'Recall': []}

    for clf_name in ['XGBoost', 'RandomForest', 'Lasso']:
        print(f"\n{clf_name}")
        print(f"  {'':13}", end="")
        for d in disease_names:
            print(f" {d[:10]:>10}", end="")
        print()

        for feat_type in ['expert', 'cura']:
            print(f"  {feat_type:13}", end="")
            for d in disease_names:
                m = results[clf_name][feat_type].get(d, {})
                auc = m.get('AUC', np.nan)
                s = f"{auc:.3f}" if not np.isnan(auc) else "  -- "
                print(f" {s:>10}", end="")
            print()

        # Track diffs
        for d in disease_names:
            me = results[clf_name]['expert'].get(d, {})
            mb = results[clf_name]['cura'].get(d, {})
            e_auc = me.get('AUC', np.nan)
            b_auc = mb.get('AUC', np.nan)
            e_rec = me.get('Recall', np.nan)
            b_rec = mb.get('Recall', np.nan)
            if not np.isnan(b_auc) and not np.isnan(e_auc):
                summary_diffs['AUC'].append(b_auc - e_auc)
            if not np.isnan(b_rec) and not np.isnan(e_rec):
                summary_diffs['Recall'].append(b_rec - e_rec)

    if summary_diffs['AUC']:
        print(f"\nSummary:")
        print(f"  ΔAUC    = {np.mean(summary_diffs['AUC']):+.3f} "
              f"+/- {np.std(summary_diffs['AUC']):.3f}")
        print(f"  ΔRecall = {np.mean(summary_diffs['Recall']):+.3f} "
              f"+/- {np.std(summary_diffs['Recall']):.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="NHANES: Expert vs CURA Advanced Pipeline"
    )
    parser.add_argument("--n_features", type=int, default=13)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    output_dir = Path(__file__).parent / args.output_dir
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 80)
    print("NHANES Multi-Disease Classification (ADVANCED PIPELINE)")
    print("Expert (WHO STEPS) vs CURA (A1 + ExpertPanel + ToM + Voting)")
    print("=" * 80)

    # Load data WITHOUT global imputation -- imputation will be done
    # per-fold inside the CV loop to avoid data leakage.
    print("\n[Step 1] Loading NHANES 2017-2018 Data")
    data = load_dataset(impute=False)

    # Feature discovery with full pipeline
    print("\n[Step 2] Feature Discovery (Advanced Pipeline)")
    features = run_feature_discovery_experiment(data,
                                                n_features=args.n_features)

    expert_indices = features['expert']['indices']
    cura_indices = features['cura']['indices']
    expert_names = features['expert']['names']
    cura_names = features['cura']['names']

    # Classification
    print("\n[Step 3] Classification (9 diseases x 3 classifiers)")
    results, disease_names = run_classification_comparison(
        data['X'], data['disease_labels'],
        expert_indices, cura_indices
    )

    print_table(results, expert_names, cura_names, disease_names)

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
        elif isinstance(obj, np.bool_):
            return bool(obj)
        return obj

    report = {
        'timestamp': timestamp,
        'pipeline': 'A1 Agent + ExpertPanel (3 experts + moderator) + '
                     'Theory of Mind + Majority Voting',
        'config': {
            'n_features': args.n_features,
            'n_diseases': len(disease_names),
            'n_participants': int(data['X'].shape[0]),
            'n_total_features': int(data['X'].shape[1]),
            'data_source': 'NHANES 2017-2018 (CDC)',
            'expert_source': 'WHO STEPS Protocol',
            'classifiers': ['XGBoost', 'RandomForest', 'Lasso'],
            'evaluation': 'Per-disease binary, balanced, 5-fold CV',
            'cura_pipeline': [
                'A1 Agent (initial analysis)',
                'ExpertPanel (3 experts + moderator)',
                'Theory of Mind (inter-agent)',
                'Majority Voting',
            ],
        },
        'disease_names': disease_names,
        'features': {
            'expert': expert_names,
            'cura': cura_names,
            'overlap': features['overlap'],
        },
        'results': to_serial(results),
    }

    report_path = output_dir / f"experiment_report_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    rows = []
    for clf_name in ['XGBoost', 'RandomForest', 'Lasso']:
        for feat_type in ['expert', 'cura']:
            for disease in disease_names:
                m = results[clf_name][feat_type].get(disease, {})
                rows.append({
                    'Classifier': clf_name, 'Features': feat_type,
                    'Disease': disease,
                    'AUC': m.get('AUC', np.nan),
                    'Recall': m.get('Recall', np.nan),
                })

    csv_path = output_dir / f"results_{timestamp}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"\n[Results saved]")
    print(f"  * {report_path}")
    print(f"  * {csv_path}")


if __name__ == "__main__":
    main()
