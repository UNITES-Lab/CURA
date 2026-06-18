#!/usr/bin/env python3
"""
run_experiment.py (Advanced Pipeline)
CT Organ Classification: Expert vs CURA Advanced Pipeline

Uses the FULL CURA pipeline:
  - A1 Agent (radiomics analysis)
  - ExpertPanel (3 experts + moderator, multi-agent debate)
  - Theory of Mind (inter-agent perspective awareness)
  - KG Augmentation (if Neo4j available)
  - Majority voting aggregation

Evaluates 11 organ classes with 3 classifiers.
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

from data_loader import load_dataset, FEATURE_CATEGORIES
from cura_feature_discovery import run_feature_discovery_experiment

from sklearn.base import clone
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.metrics import roc_auc_score, recall_score

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False


def evaluate_multiclass(X, y, feature_indices, classifier, class_names,
                        cv=5, random_state=42):
    """
    Evaluate multi-class classification with per-class AUC and Recall.

    Returns dict with per-class and macro-averaged metrics.
    """
    X_selected = X[:, feature_indices]
    classes = sorted(class_names.keys())
    n_classes = len(classes)

    cv_splitter = StratifiedKFold(n_splits=cv, shuffle=True,
                                  random_state=random_state)

    # Collect per-fold metrics
    fold_aucs = {c: [] for c in classes}
    fold_recalls = {c: [] for c in classes}
    fold_macro_auc = []
    fold_macro_recall = []

    for train_idx, test_idx in cv_splitter.split(X_selected, y):
        X_train, X_test = X_selected[train_idx], X_selected[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Per-fold median imputation (fit on train only to avoid leakage)
        imputer = SimpleImputer(strategy='median')
        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        clf = clone(classifier)
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)

        # Per-class recall
        for c in classes:
            mask = y_test == c
            if mask.sum() > 0:
                rec = recall_score(y_test == c, y_pred == c,
                                   zero_division=0)
                fold_recalls[c].append(rec)

        # Per-class AUC (OVR)
        if hasattr(clf, 'predict_proba'):
            y_prob = clf.predict_proba(X_test)
        elif hasattr(clf, 'decision_function'):
            y_prob = clf.decision_function(X_test)
        else:
            y_prob = None

        if y_prob is not None:
            y_bin = label_binarize(y_test, classes=classes)
            for i, c in enumerate(classes):
                if y_bin[:, i].sum() > 0 and y_bin[:, i].sum() < len(y_bin):
                    try:
                        auc = roc_auc_score(y_bin[:, i], y_prob[:, i])
                        fold_aucs[c].append(auc)
                    except Exception:
                        pass

            try:
                macro_auc = roc_auc_score(y_bin, y_prob,
                                          multi_class='ovr',
                                          average='macro')
                fold_macro_auc.append(macro_auc)
            except Exception:
                pass

        macro_rec = recall_score(y_test, y_pred, average='macro',
                                 zero_division=0)
        fold_macro_recall.append(macro_rec)

    # Aggregate results
    per_class = {}
    for c in classes:
        name = class_names[c]
        per_class[name] = {
            'AUC': float(np.mean(fold_aucs[c])) if fold_aucs[c]
                   else float('nan'),
            'AUC_std': float(np.std(fold_aucs[c])) if fold_aucs[c]
                       else float('nan'),
            'Recall': float(np.mean(fold_recalls[c])) if fold_recalls[c]
                      else float('nan'),
            'Recall_std': float(np.std(fold_recalls[c])) if fold_recalls[c]
                          else float('nan'),
        }

    result = {
        'per_class': per_class,
        'macro_AUC': float(np.mean(fold_macro_auc)) if fold_macro_auc
                     else float('nan'),
        'macro_AUC_std': float(np.std(fold_macro_auc)) if fold_macro_auc
                         else float('nan'),
        'macro_Recall': float(np.mean(fold_macro_recall)),
        'macro_Recall_std': float(np.std(fold_macro_recall)),
    }

    return result


def run_classification_comparison(X, y, class_names,
                                  expert_indices, cura_indices):
    """Run classification with both feature sets and all classifiers."""
    if not XGBOOST_AVAILABLE:
        raise RuntimeError("xgboost required: pip install xgboost")

    classifiers = {
        'LinearSVM': CalibratedClassifierCV(
            LinearSVC(max_iter=5000, random_state=42),
            cv=3,
        ),
        'XGBoost': XGBClassifier(
            n_estimators=100, random_state=42, eval_metric='mlogloss',
            verbosity=0,
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=42,
        ),
    }

    results = {}
    for clf_name, clf in classifiers.items():
        print(f"\nEvaluating {clf_name}...")
        results[clf_name] = {}

        for feat_name, feat_idx in [('expert', expert_indices),
                                     ('cura', cura_indices)]:
            print(f"  {feat_name} features...")
            metrics = evaluate_multiclass(X, y, feat_idx, clf, class_names)
            results[clf_name][feat_name] = metrics

            print(f"    Macro AUC: {metrics['macro_AUC']:.3f} "
                  f"(+/- {metrics['macro_AUC_std']:.3f})")
            print(f"    Macro Recall: {metrics['macro_Recall']:.3f}")

    return results


def print_table(results, class_names, expert_names, cura_names):
    """Print results table."""
    organ_names = [class_names[i] for i in sorted(class_names.keys())]

    print("\n" + "=" * 100)
    print("Table: Expert (IBSI) vs CURA Advanced Pipeline")
    print("=" * 100)

    for clf_name in ['LinearSVM', 'XGBoost', 'RandomForest']:
        print(f"\n{clf_name}")
        print(f"  {'':10}", end="")
        for name in organ_names:
            print(f" {name[:8]:>9}", end="")
        print(f" {'Macro':>9}")

        for feat_type in ['expert', 'cura']:
            print(f"  {feat_type:10}", end="")
            r = results[clf_name][feat_type]
            for name in organ_names:
                auc = r['per_class'].get(name, {}).get('AUC', float('nan'))
                s = f"{auc:.3f}" if not np.isnan(auc) else "  --"
                print(f" {s:>9}", end="")
            print(f" {r['macro_AUC']:>9.3f}")


def _categorize_features(feature_names_list, feature_categories):
    """Count features per category."""
    counts = {}
    for cat_name, cat_features in feature_categories.items():
        cat_set = set(cat_features)
        counts[cat_name] = sum(1 for f in feature_names_list
                               if f in cat_set)
    return counts


def main():
    parser = argparse.ArgumentParser(
        description="CT Organ: Expert vs CURA Advanced Pipeline"
    )
    parser.add_argument("--n_features", type=int, default=15)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    output_dir = Path(__file__).parent / args.output_dir
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 80)
    print("CT Organ Classification (ADVANCED PIPELINE)")
    print("Expert (IBSI Radiomics) vs CURA (A1 + ExpertPanel + ToM + Voting)")
    print("=" * 80)

    # Load data
    print("\n[Step 1] Loading OrganAMNIST Data")
    data = load_dataset()

    # Feature discovery
    print("\n[Step 2] Feature Discovery (Advanced Pipeline)")
    features = run_feature_discovery_experiment(data,
                                                n_features=args.n_features)

    expert_indices = features['expert']['indices']
    cura_indices = features['cura']['indices']
    expert_names = features['expert']['names']
    cura_names = features['cura']['names']

    # Classification
    print("\n[Step 3] Classification (11 organs x 3 classifiers)")
    results = run_classification_comparison(
        data['X'], data['y'], data['class_names'],
        expert_indices, cura_indices
    )

    print_table(results, data['class_names'], expert_names, cura_names)

    # Feature category analysis
    expert_categories = _categorize_features(expert_names,
                                             FEATURE_CATEGORIES)
    cura_categories = _categorize_features(cura_names,
                                             FEATURE_CATEGORIES)

    # Save report
    def to_serial(obj):
        if isinstance(obj, dict):
            return {str(k): to_serial(v) for k, v in obj.items()}
        elif isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.bool_):
            return bool(obj)
        elif isinstance(obj, list):
            return [to_serial(v) for v in obj]
        return obj

    class_names_serial = {str(k): v
                          for k, v in data['class_names'].items()}

    report = {
        'timestamp': timestamp,
        'pipeline': ('A1 Agent + ExpertPanel (3 experts + moderator) + '
                     'Theory of Mind + Majority Voting'),
        'config': {
            'n_features': args.n_features,
            'n_classes': len(data['class_names']),
            'n_images': int(data['n_samples']),
            'n_total_features': len(data['feature_names']),
            'data_source': 'OrganAMNIST (MedMNIST v2) — Abdominal CT',
            'expert_source': 'IBSI Standard Radiomics',
            'classifiers': ['LinearSVM', 'XGBoost', 'RandomForest'],
            'evaluation': '11-class, 5-fold stratified CV',
            'cura_pipeline': [
                'A1 Agent (initial analysis)',
                'ExpertPanel (3 experts + moderator)',
                'Theory of Mind (inter-agent)',
                'Majority Voting',
            ],
        },
        'class_names': class_names_serial,
        'features': {
            'expert': expert_names,
            'cura': cura_names,
            'overlap': features['overlap'],
            'expert_categories': expert_categories,
            'cura_categories': cura_categories,
        },
        'results': to_serial(results),
    }

    report_path = output_dir / f"experiment_report_{timestamp}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)

    # CSV summary
    rows = []
    organ_names = [data['class_names'][i]
                   for i in sorted(data['class_names'].keys())]
    for clf_name in ['LinearSVM', 'XGBoost', 'RandomForest']:
        for feat_type in ['expert', 'cura']:
            r = results[clf_name][feat_type]
            for organ in organ_names:
                m = r['per_class'].get(organ, {})
                rows.append({
                    'Classifier': clf_name, 'Features': feat_type,
                    'Organ': organ,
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
