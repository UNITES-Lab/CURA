#!/usr/bin/env python3
"""
run_experiment.py (Advanced Pipeline)
Phenotype-Disease Classification: Expert vs CURA Advanced Pipeline

Uses the FULL CURA pipeline:
  - A1 Agent (initial data analysis)
  - ExpertPanel (3 experts + moderator, multi-agent debate)
  - Theory of Mind (inter-agent perspective awareness)
  - KG Augmentation (if Neo4j available)
  - Majority voting aggregation

Evaluates 9 rare diseases with 3 classifiers (SVM, LDA, AdaBoost).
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
from sklearn.svm import SVC
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.ensemble import AdaBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, recall_score, f1_score


def evaluate_features(X, y, feature_indices, classifier, cv=5):
    """
    Evaluate a feature set with a classifier using cross-validation.
    Returns both macro-averaged and per-disease metrics.
    """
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

        scaler = StandardScaler()
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)

        clf = classifier.__class__(**classifier.get_params())
        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)

        if hasattr(clf, 'predict_proba'):
            y_prob = clf.predict_proba(X_test)
            try:
                auc = roc_auc_score(y_test, y_prob, multi_class='ovr',
                                    average='macro')
            except Exception:
                auc = 0.5

            for i, disease in enumerate(disease_labels):
                try:
                    y_binary = (y_test == i).astype(int)
                    if y_prob.shape[1] > i and y_binary.sum() > 0:
                        disease_auc = roc_auc_score(y_binary, y_prob[:, i])
                    else:
                        disease_auc = 0.5
                except Exception:
                    disease_auc = 0.5
                per_disease_auc[disease].append(disease_auc)
        else:
            auc = 0.5
            for disease in disease_labels:
                per_disease_auc[disease].append(0.5)

        for i, disease in enumerate(disease_labels):
            y_binary_true = (y_test == i).astype(int)
            y_binary_pred = (y_pred == i).astype(int)
            disease_recall = recall_score(y_binary_true, y_binary_pred,
                                          zero_division=0)
            per_disease_recall[disease].append(disease_recall)

        auc_scores.append(auc)
        recall_scores_list.append(
            recall_score(y_test, y_pred, average='macro', zero_division=0))
        f1_scores_list.append(
            f1_score(y_test, y_pred, average='macro', zero_division=0))

    per_disease_results = {}
    for disease in disease_labels:
        per_disease_results[disease] = {
            'AUC': np.mean(per_disease_auc[disease]),
            'AUC_std': np.std(per_disease_auc[disease]),
            'Recall': np.mean(per_disease_recall[disease]),
            'Recall_std': np.std(per_disease_recall[disease]),
        }

    return {
        'AUC': np.mean(auc_scores),
        'AUC_std': np.std(auc_scores),
        'Recall': np.mean(recall_scores_list),
        'Recall_std': np.std(recall_scores_list),
        'F1': np.mean(f1_scores_list),
        'F1_std': np.std(f1_scores_list),
        'per_disease': per_disease_results,
    }


def run_classification_comparison(X, y, expert_indices, cura_indices):
    """Run classification with both feature sets and all classifiers."""
    classifiers = {
        'SVM': SVC(kernel='rbf', probability=True, random_state=42),
        'LDA': LDA(),
        'AdaBoost': AdaBoostClassifier(n_estimators=100, random_state=42),
    }

    results = {}
    for clf_name, clf in classifiers.items():
        print(f"\nEvaluating {clf_name}...")

        expert_metrics = evaluate_features(X, y, expert_indices, clf)
        cura_metrics = evaluate_features(X, y, cura_indices, clf)

        results[clf_name] = {
            'expert': expert_metrics,
            'cura': cura_metrics,
        }

        e_auc = expert_metrics['AUC']
        b_auc = cura_metrics['AUC']
        marker = " *" if b_auc > e_auc else ""
        print(f"  Expert AUC={e_auc:.3f}  CURA AUC={b_auc:.3f}{marker}")

    return results


def print_table(results, expert_names, cura_names, disease_names):
    """Print results table."""
    print("\n" + "=" * 100)
    print("Table: Expert vs CURA Advanced Pipeline")
    print("Pipeline: A1 Agent + ExpertPanel (3 experts) + ToM + Voting")
    print("=" * 100)

    summary_diffs = {'AUC': [], 'Recall': []}

    for clf_name in ['SVM', 'LDA', 'AdaBoost']:
        expert = results[clf_name]['expert']
        cura = results[clf_name]['cura']

        auc_better = cura['AUC'] > expert['AUC']
        recall_better = cura['Recall'] > expert['Recall']

        e_auc = f"{expert['AUC']:.3f}"
        e_recall = f"{expert['Recall']:.3f}"
        b_auc = (f"**{cura['AUC']:.3f}**" if auc_better
                 else f"{cura['AUC']:.3f}")
        b_recall = (f"**{cura['Recall']:.3f}**" if recall_better
                    else f"{cura['Recall']:.3f}")

        print(f"\n{clf_name}")
        print(f"  {'':13} {'Expert':^25} {'CURA':^25}")
        print(f"  {'':13} {'AUC':>12} {'Recall':>12} {'AUC':>12} "
              f"{'Recall':>12}")
        print(f"  {'':13} {e_auc:>12} {e_recall:>12} {b_auc:>12} "
              f"{b_recall:>12}")

        summary_diffs['AUC'].append(cura['AUC'] - expert['AUC'])
        summary_diffs['Recall'].append(cura['Recall'] - expert['Recall'])

    if summary_diffs['AUC']:
        print(f"\nSummary:")
        print(f"  ΔAUC    = {np.mean(summary_diffs['AUC']):+.3f} "
              f"+/- {np.std(summary_diffs['AUC']):.3f}")
        print(f"  ΔRecall = {np.mean(summary_diffs['Recall']):+.3f} "
              f"+/- {np.std(summary_diffs['Recall']):.3f}")


def main():
    parser = argparse.ArgumentParser(
        description="Phenotype-Disease Classification: Expert vs CURA "
                    "Advanced Pipeline"
    )
    parser.add_argument("--n_features", type=int, default=15)
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()

    output_dir = Path(__file__).parent / args.output_dir
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print("=" * 80)
    print("Phenotype-Disease Classification (ADVANCED PIPELINE)")
    print("Expert (phenotype.hpoa TAS/PCS) vs "
          "CURA (A1 + ExpertPanel + ToM + Voting)")
    print("=" * 80)

    # Load data
    print("\n[Step 1] Loading Real Patient Data (Phenopacket-Store)")
    data = load_dataset()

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
    results = run_classification_comparison(
        data['X'], data['y'],
        expert_indices, cura_indices
    )

    print_table(results, expert_names, cura_names, data['disease_names'])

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
            'n_diseases': len(data['disease_ids']),
            'total_patients': int(data['X'].shape[0]),
            'total_hpo_features': int(data['X'].shape[1]),
            'data_source': 'Phenopacket-Store v0.1.26 (real patient data)',
            'expert_source': 'phenotype.hpoa TAS/PCS annotations',
            'expert_reference': 'Kohler S, et al. NAR 2021. PMID: 33264411',
            'classifiers': ['SVM', 'LDA', 'AdaBoost'],
            'evaluation': '9-class, 5-fold stratified CV',
            'cura_pipeline': [
                'A1 Agent (initial analysis)',
                'ExpertPanel (3 experts + moderator)',
                'Theory of Mind (inter-agent)',
                'Majority Voting',
            ],
        },
        'disease_ids': data['disease_ids'],
        'disease_names': data['disease_names'],
        'n_patients_per_disease': data['n_patients_per_disease'],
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
    for clf_name in ['SVM', 'LDA', 'AdaBoost']:
        for feat_type in ['expert', 'cura']:
            m = results[clf_name][feat_type]
            rows.append({
                'Classifier': clf_name, 'Features': feat_type,
                'AUC': m['AUC'], 'AUC_std': m['AUC_std'],
                'Recall': m['Recall'], 'Recall_std': m['Recall_std'],
                'F1': m['F1'], 'F1_std': m['F1_std'],
            })

    csv_path = output_dir / f"results_{timestamp}.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    print(f"\n[Results saved]")
    print(f"  * {report_path}")
    print(f"  * {csv_path}")

    return results


if __name__ == "__main__":
    main()
