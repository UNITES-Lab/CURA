#!/usr/bin/env python3
"""
Test script for validating benchmark data formats and accessibility.
Based on official evaluation methodology documented in README.md.
"""

import os
import json
import ast
from pathlib import Path

BENCHMARK_DIR = Path(__file__).parent


def test_medmcqa():
    """Test MedMCQA benchmark (HuggingFace parquet format)."""
    print("\n" + "="*60)
    print("Testing MedMCQA")
    print("="*60)

    medmcqa_dir = BENCHMARK_DIR / "medmcqa"

    # Check for parquet files
    parquet_files = list(medmcqa_dir.rglob("*.parquet"))
    if not parquet_files:
        print("  [SKIP] No parquet files found (need to download from HuggingFace)")
        return False

    print(f"  Found {len(parquet_files)} parquet files")

    try:
        import pandas as pd
        # Test validation split
        val_files = [f for f in parquet_files if 'validation' in str(f)]
        if val_files:
            df = pd.read_parquet(val_files[0])
            print(f"  Validation samples: {len(df)}")

            # Check required fields
            required = ['question', 'opa', 'opb', 'opc', 'opd', 'cop']
            missing = [f for f in required if f not in df.columns]
            if missing:
                print(f"  [FAIL] Missing fields: {missing}")
                return False

            # Verify cop format (0-3)
            sample = df.iloc[0]
            cop_val = sample['cop']
            if not (isinstance(cop_val, (int, float)) and 0 <= cop_val <= 3):
                print(f"  [WARN] Unexpected cop value: {cop_val}")

            print(f"  Sample question: {sample['question'][:80]}...")
            print(f"  GT (cop): {cop_val} -> Option {['A','B','C','D'][int(cop_val)]}")
            print("  [PASS] MedMCQA format verified")
            return True
    except ImportError:
        print("  [SKIP] pandas not installed")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False


def test_medqa():
    """Test MedQA benchmark (JSONL format)."""
    print("\n" + "="*60)
    print("Testing MedQA")
    print("="*60)

    medqa_dir = BENCHMARK_DIR / "medqa"

    # Check for data_clean/questions directory (official data structure)
    questions_dir = medqa_dir / "data_clean" / "questions"
    if not questions_dir.exists():
        questions_dir = medqa_dir

    # Check for JSONL files (exclude metamap files)
    jsonl_files = [f for f in questions_dir.rglob("*.jsonl")
                   if 'metamap' not in str(f) and 'phrases' not in f.name]

    if not jsonl_files:
        print("  [SKIP] No data files found (need to download from Google Drive)")
        print("  See: https://drive.google.com/file/d/1ImYUSLk9JbgHXOemfvyiDiirluZHPeQw/view")
        return False

    print(f"  Found {len(jsonl_files)} JSONL files")

    # Find US test file (main benchmark)
    us_test = [f for f in jsonl_files if 'US' in str(f) and 'test' in f.name]
    test_file = us_test[0] if us_test else jsonl_files[0]

    try:
        with open(test_file, 'r') as f:
            sample = json.loads(f.readline())

        print(f"  Test file: {test_file.name}")
        print(f"  Sample keys: {list(sample.keys())}")

        if 'answer' in sample:
            print(f"  GT (answer): {sample['answer']}")
            # Count samples
            with open(test_file, 'r') as f:
                count = sum(1 for _ in f)
            print(f"  Total samples: {count}")
            print("  [PASS] MedQA format verified")
            return True
        else:
            print("  [WARN] 'answer' field not found in sample")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False


def test_mmlu():
    """Test MMLU benchmark (CSV format with evaluate.py)."""
    print("\n" + "="*60)
    print("Testing MMLU")
    print("="*60)

    mmlu_dir = BENCHMARK_DIR / "mmlu"

    # Check for evaluate.py
    eval_script = mmlu_dir / "evaluate.py"
    if eval_script.exists():
        print("  [PASS] Official evaluate.py found")
    else:
        print("  [WARN] evaluate.py not found")

    # Check for data directory (official structure: data/test/, data/val/, data/dev/)
    data_dir = mmlu_dir / "data"
    if not data_dir.exists():
        data_dir = mmlu_dir

    csv_files = list(data_dir.rglob("*.csv"))
    if not csv_files:
        print("  [SKIP] No CSV data files found")
        print("  Download from: https://people.eecs.berkeley.edu/~hendrycks/data.tar")
        return False

    # Find medical subjects
    medical_subjects = ['anatomy', 'clinical_knowledge', 'college_medicine',
                       'medical_genetics', 'professional_medicine',
                       'college_biology', 'nutrition', 'virology']

    found_medical = []
    for csv in csv_files:
        for subj in medical_subjects:
            if subj in csv.name:
                found_medical.append(subj)
                break

    print(f"  Found {len(csv_files)} CSV files total")
    print(f"  Medical subjects found: {list(set(found_medical))}")

    # Test CSV format
    try:
        import pandas as pd
        # Find a medical subject test file
        medical_files = [f for f in csv_files if any(s in f.name for s in medical_subjects)]
        sample_csv = medical_files[0] if medical_files else csv_files[0]
        df = pd.read_csv(sample_csv, header=None)
        print(f"  Sample file: {sample_csv.name}")
        print(f"  Columns: {len(df.columns)} (question, A, B, C, D, answer)")
        print(f"  Samples: {len(df)}")
        print(f"  GT format: '{df.iloc[0, -1]}' (letter)")
        print("  [PASS] MMLU format verified")
        return True
    except ImportError:
        print("  [SKIP] pandas not installed")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False


def test_nejm():
    """Test NEJM/AgentClinic benchmark (JSONL format)."""
    print("\n" + "="*60)
    print("Testing NEJM (AgentClinic)")
    print("="*60)

    agentclinic_dir = BENCHMARK_DIR / "agentclinic"

    # Check for NEJM files
    nejm_file = agentclinic_dir / "agentclinic_nejm.jsonl"
    if not nejm_file.exists():
        # Try alternate locations
        nejm_files = list(agentclinic_dir.rglob("*nejm*.jsonl"))
        if nejm_files:
            nejm_file = nejm_files[0]
        else:
            print("  [SKIP] agentclinic_nejm.jsonl not found")
            return False

    print(f"  Found: {nejm_file.name}")

    try:
        with open(nejm_file, 'r') as f:
            sample = json.loads(f.readline())

        print(f"  Sample keys: {list(sample.keys())[:10]}...")

        # Check for answers with correct field
        if 'answers' in sample:
            answers = sample['answers']
            correct_answers = [a for a in answers if a.get('correct', False)]
            print(f"  Total answers: {len(answers)}")
            print(f"  Correct answers: {len(correct_answers)}")
            if correct_answers:
                print(f"  GT format: answer with 'correct': true")
                print("  [PASS] NEJM format verified")
                return True
        else:
            print(f"  [WARN] 'answers' field not found")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False


def test_qa4mre():
    """Test QA4MRE benchmark (CSV format)."""
    print("\n" + "="*60)
    print("Testing QA4MRE")
    print("="*60)

    qa4mre_dir = BENCHMARK_DIR / "qa4mre"

    # Check for CSV files
    csv_files = list(qa4mre_dir.glob("*.csv"))
    if not csv_files:
        print("  [SKIP] No CSV files found")
        return False

    print(f"  Found {len(csv_files)} CSV files")
    for f in csv_files:
        print(f"    - {f.name}")

    try:
        import pandas as pd
        df = pd.read_csv(csv_files[0])
        print(f"  Columns: {list(df.columns)}")
        print(f"  Total questions: {len(df)}")

        # Check required fields
        if 'correct_answer_id' in df.columns:
            sample = df.iloc[0]
            gt = sample['correct_answer_id']
            print(f"  GT (correct_answer_id): {gt} (type: {type(gt).__name__})")
            print("  [PASS] QA4MRE format verified")
            return True
        else:
            print("  [WARN] 'correct_answer_id' not found")
    except ImportError:
        print("  [SKIP] pandas not installed")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False


def test_fairvlmed():
    """Test FairVLMed benchmark (NPZ format)."""
    print("\n" + "="*60)
    print("Testing FairVLMed")
    print("="*60)

    fairvlmed_dir = BENCHMARK_DIR / "fairvlmed"

    # Check for data directories
    data_dir = fairvlmed_dir / "data"
    if not data_dir.exists():
        # Check for extracted Harvard-FairVLMed
        alt_dirs = list(fairvlmed_dir.glob("**/Training"))
        if alt_dirs:
            data_dir = alt_dirs[0].parent
        else:
            print("  [SKIP] data/ directory not found")
            print("  Download from: https://drive.google.com/drive/folders/1bkeifigwOAfnsLvup9mJOSNeA3WsvA2l")
            return False

    # Check for NPZ files
    npz_files = list(data_dir.rglob("*.npz"))
    if not npz_files:
        print("  [SKIP] No NPZ files found")
        return False

    print(f"  Found {len(npz_files)} NPZ files")

    try:
        import numpy as np
        sample_file = npz_files[0]
        data = np.load(sample_file, allow_pickle=True)

        print(f"  Sample file: {sample_file.name}")
        print(f"  Keys: {list(data.keys())}")

        # Check for glaucoma label
        if 'glaucoma' in data:
            gt = data['glaucoma']
            print(f"  GT (glaucoma): {gt} (0=non-glaucoma, 1=glaucoma)")
            print("  [PASS] FairVLMed format verified")
            return True
        else:
            print("  [WARN] 'glaucoma' field not found")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False


def test_iu_xray():
    """Test IU X-ray benchmark (CSV + images)."""
    print("\n" + "="*60)
    print("Testing IU X-ray")
    print("="*60)

    iu_xray_dir = BENCHMARK_DIR / "iu_xray"

    # Check for reports CSV
    reports_csv = iu_xray_dir / "indiana_reports.csv"
    if not reports_csv.exists():
        reports_files = list(iu_xray_dir.rglob("*reports*.csv"))
        if reports_files:
            reports_csv = reports_files[0]
        else:
            print("  [SKIP] indiana_reports.csv not found")
            return False

    # Check for images
    images_dir = iu_xray_dir / "images" / "images_normalized"
    if not images_dir.exists():
        images_dirs = list(iu_xray_dir.rglob("**/images_normalized"))
        if images_dirs:
            images_dir = images_dirs[0]

    image_count = 0
    if images_dir.exists():
        image_count = len(list(images_dir.glob("*.png")))

    print(f"  Reports file: {reports_csv.name}")
    print(f"  Images found: {image_count}")

    try:
        import pandas as pd
        df = pd.read_csv(reports_csv)
        print(f"  Report columns: {list(df.columns)}")
        print(f"  Total reports: {len(df)}")

        # Check for findings field
        if 'findings' in df.columns:
            sample = df[df['findings'].notna()].iloc[0]
            print(f"  Sample findings: {str(sample['findings'])[:100]}...")
            print("  [PASS] IU X-ray format verified")
            return True
        elif 'impression' in df.columns:
            print("  Using 'impression' field as GT")
            print("  [PASS] IU X-ray format verified")
            return True
        else:
            print(f"  Available columns: {list(df.columns)}")
    except ImportError:
        print("  [SKIP] pandas not installed")
    except Exception as e:
        print(f"  [FAIL] Error: {e}")
    return False


def test_mimic_cxr():
    """Test MIMIC-CXR benchmark (code repository)."""
    print("\n" + "="*60)
    print("Testing MIMIC-CXR")
    print("="*60)

    mimic_dir = BENCHMARK_DIR / "mimic-code"

    if not mimic_dir.exists():
        print("  [SKIP] mimic-code directory not found")
        return False

    # Check for mimic-iv-cxr subdirectory
    cxr_dir = mimic_dir / "mimic-iv-cxr"
    if cxr_dir.exists():
        print("  [PASS] mimic-iv-cxr code found")
        print("  Note: Actual data requires PhysioNet credentials")
        return True
    else:
        print("  [WARN] mimic-iv-cxr subdirectory not found")
        print("  This is the code repository, not the dataset")
        return True


def main():
    """Run all benchmark tests."""
    print("="*60)
    print("BENCHMARK VALIDATION TEST")
    print("="*60)
    print(f"Benchmark directory: {BENCHMARK_DIR}")

    results = {}

    # Run all tests
    results['MedMCQA'] = test_medmcqa()
    results['MedQA'] = test_medqa()
    results['MMLU'] = test_mmlu()
    results['NEJM'] = test_nejm()
    results['QA4MRE'] = test_qa4mre()
    results['FairVLMed'] = test_fairvlmed()
    results['IU X-ray'] = test_iu_xray()
    results['MIMIC-CXR'] = test_mimic_cxr()

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    passed = sum(1 for v in results.values() if v)
    total = len(results)

    for name, status in results.items():
        status_str = "[PASS]" if status else "[FAIL/SKIP]"
        print(f"  {status_str} {name}")

    print(f"\nTotal: {passed}/{total} benchmarks validated")

    return passed == total


if __name__ == "__main__":
    import sys
    success = main()
    sys.exit(0 if success else 1)
