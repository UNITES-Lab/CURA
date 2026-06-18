#!/usr/bin/env python3
"""
Full Pipeline Benchmark Runner.

Runs benchmarks with configurable pipeline modes:
- Baseline: Direct LLM prompting
- KG-Augmented: Add KG triples to context
- Expert Panel: Multi-agent discussion
- Full Pipeline: KG + Expert Panel

Usage:
    python benchmark/run_benchmark.py --benchmark medqa --mode full --n_samples 10
    python benchmark/run_benchmark.py --benchmark mmlu --mode kg --n_samples 50
    python benchmark/run_benchmark.py --benchmark all --mode baseline --n_samples 5
"""

import os
import sys
import json
import argparse
import random
import time
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Any
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import wraps
import threading

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

import pandas as pd
import numpy as np
import base64
from PIL import Image
import io
import tempfile

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# CURA imports
from cura.kg.kg_augmented_qa import KGAugmentedQA, answer_with_kg
from cura.kg.kg_config import set_active_kg, KGType, BAYESIAN_AGGREGATION_ENABLED
from cura.expert_panel import ExpertPanel, run_expert_discussion
from cura.aggregation.bayesian import BayesianAggregator, BayesianResult
from cura.aggregation.calibration import compute_ece, CalibrationResult, generate_reliability_diagram_data
from cura.aggregation.selective import compute_selective_metrics, risk_coverage_curve, SelectiveResult
from cura.aggregation.conformal import run_conformal_evaluation
from cura.llm import get_llm as cura_get_llm
from cura.theory_of_mind import UserToM, PerspectiveReconciler


BENCHMARK_DIR = Path(__file__).parent

# Thread-safe print lock
_print_lock = threading.Lock()

def safe_print(*args, **kwargs):
    """Thread-safe print function."""
    with _print_lock:
        print(*args, **kwargs)


# =============================================================================
# Retry Decorator with Exponential Backoff
# =============================================================================

def retry_with_backoff(
    max_retries: int = 5,
    base_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
):
    """
    Decorator for retrying API calls with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts
        base_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        exponential_base: Base for exponential backoff
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    error_msg = str(e).lower()

                    # Check if it's a retryable error
                    retryable_errors = [
                        "rate limit", "429", "too many requests",
                        "timeout", "timed out", "connection",
                        "server error", "500", "502", "503", "504",
                        "overloaded", "capacity"
                    ]

                    is_retryable = any(err in error_msg for err in retryable_errors)

                    if not is_retryable or attempt == max_retries:
                        raise

                    # Calculate delay with exponential backoff
                    delay = min(base_delay * (exponential_base ** attempt), max_delay)
                    # Add jitter to prevent thundering herd
                    delay = delay * (0.5 + random.random())

                    safe_print(f"    [Retry {attempt + 1}/{max_retries}] {type(e).__name__}: {str(e)[:100]}...")
                    safe_print(f"    Waiting {delay:.1f}s before retry...")
                    time.sleep(delay)

            raise last_exception
        return wrapper
    return decorator


# =============================================================================
# Per-Benchmark Configuration
# =============================================================================

# Based on benchmark analysis:
# - MedMCQA: KG helps (+20% accuracy)
# - MedQA: KG neutral, but helps in full pipeline
# - MMLU: KG hurts (-10%), small KG coverage
# - NEJM: KG hurts (-30%), complex clinical cases
# - QA4MRE: KG hurts (-20%), reading comprehension needs document context

BENCHMARK_CONFIG = {
    # Text-only benchmarks
    "medmcqa": {
        "kg_type": KGType.MEDMCQA_KG,
        "use_kg": True,  # KG helps +20%
        "description": "Medical entrance exam questions",
        "is_vision": False,
    },
    "medqa": {
        "kg_type": KGType.MEDQA_KG,
        "use_kg": True,  # Neutral alone, but helps in full pipeline
        "description": "USMLE-style medical questions",
        "is_vision": False,
    },
    "mmlu": {
        "kg_type": KGType.MMLU_KG,
        "use_kg": True,  # KG helps +2% (91% vs 89% baseline)
        "description": "Multi-task medical knowledge",
        "is_vision": False,
    },
    "nejm": {
        "kg_type": KGType.MEDQA_KG,  # Uses MedQA KG
        "use_kg": False,  # KG hurts performance on full dataset (89.2% vs 90.0%)
        "description": "NEJM clinical case challenges",
        "is_vision": False,
    },
    "qa4mre": {
        "kg_type": KGType.MEDQA_KG,  # Uses MedQA KG for Alzheimer's
        "use_kg": False,  # Reading comprehension needs document context, not KG
        "description": "QA4MRE Alzheimer's reading comprehension",
        "is_vision": False,
    },
    # Vision benchmarks
    "fairvlmed": {
        "kg_type": KGType.MEDQA_KG,  # Fallback KG
        "use_kg": False,  # Vision-based, KG less useful
        "description": "Glaucoma detection from fundus images",
        "is_vision": True,
        "task_type": "classification",
    },
    "iu_xray": {
        "kg_type": KGType.MEDQA_KG,  # Fallback KG
        "use_kg": False,  # Report generation task
        "description": "Chest X-ray report generation",
        "is_vision": True,
        "task_type": "generation",
    },
    "mimic_cxr": {
        "kg_type": KGType.MEDQA_KG,  # Fallback KG
        "use_kg": False,  # Report generation task
        "description": "MIMIC chest X-ray report generation",
        "is_vision": True,
        "task_type": "generation",
    },
    "vqa_rad": {
        "kg_type": KGType.MEDQA_KG,  # Fallback KG
        "use_kg": False,  # Vision-based, KG less useful
        "description": "VQA-RAD radiology visual question answering",
        "is_vision": True,
        "task_type": "vqa",
    },
}


# =============================================================================
# Answer Extraction Helper
# =============================================================================

import re

def extract_answer_from_text(text: str, labels: list[str]) -> str:
    """
    Extract the final answer from text.

    Priority:
    1. Double bracket format: [[X]]
    2. Structured format: **FINAL ANSWER: [X]** (from moderator)
    3. Common patterns like "correct answer is X", "the answer is X"
    4. Fallback: first standalone label occurrence in text
    """
    text_upper = text.upper()
    labels_pattern = "|".join(re.escape(l.upper()) for l in labels)

    # Priority 1: Double bracket format [[X]]
    bracket_match = re.search(rf"\[\[({labels_pattern})\]\]", text_upper)
    if bracket_match:
        found = bracket_match.group(1)
        for label in labels:
            if label.upper() == found:
                return label

    # Priority 2: Structured format **FINAL ANSWER: [X]**
    structured_match = re.search(
        rf"\*\*FINAL\s+ANSWER:\s*\[?({labels_pattern})\]?\*\*",
        text_upper
    )
    if structured_match:
        found = structured_match.group(1)
        for label in labels:
            if label.upper() == found:
                return label

    # Priority 2: Common answer patterns
    patterns = [
        rf"FINAL\s+ANSWER[:\s]+\[?({labels_pattern})\]?",  # Final answer: B or [B]
        rf"(?:THE\s+)?CORRECT\s+(?:ANSWER|OPTION)\s*(?:IS|:)\s*\[?({labels_pattern})\]?",
        rf"THE\s+ANSWER\s+IS\s*\[?({labels_pattern})\]?",
        rf"ANSWER[:\s]+\[?({labels_pattern})\]?",
    ]

    for pattern in patterns:
        match = re.search(pattern, text_upper)
        if match:
            found = match.group(1)
            for label in labels:
                if label.upper() == found:
                    return label

    # Priority 3: Look at the end of text (last 100 chars)
    end_text = text_upper[-100:] if len(text_upper) > 100 else text_upper
    end_match = re.search(rf"\b({labels_pattern})\b\s*$", end_text)
    if end_match:
        found = end_match.group(1)
        for label in labels:
            if label.upper() == found:
                return label

    # Fallback: find standalone label (with word boundary or followed by ) or .)
    for label in labels:
        # Match: "B)" or "B." or standalone "B" with word boundaries
        pattern = rf'\b{re.escape(label.upper())}\s*[\)\.]|\b{re.escape(label.upper())}\b'
        if re.search(pattern, text_upper):
            return label

    return labels[0] if labels else ""


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class BenchmarkSample:
    """A single benchmark sample."""
    id: str
    question: str
    options: list[str]
    ground_truth: str  # Letter or index
    context: str = ""  # Optional document context
    image_path: str | None = None  # Optional image path for vision tasks
    metadata: dict = field(default_factory=dict)


@dataclass
class PredictionResult:
    """Result of a single prediction."""
    sample_id: str
    question: str
    ground_truth: str
    prediction: str
    is_correct: bool
    mode: str
    kg_used: bool = False
    kg_triples: list[str] = field(default_factory=list)
    expert_opinions: list[dict] = field(default_factory=list)
    reasoning: str = ""
    latency_ms: float = 0.0
    # Bayesian aggregation fields (when enabled)
    bayesian_used: bool = False
    posterior_probabilities: dict[str, float] = field(default_factory=dict)
    uncertainty: float = 0.0
    confidence: float = 0.0
    safety_flag: bool = False


@dataclass
class BenchmarkResult:
    """Result of a benchmark run."""
    benchmark: str
    mode: str
    n_samples: int
    n_correct: int
    accuracy: float
    avg_latency_ms: float
    predictions: list[PredictionResult] = field(default_factory=list)
    timestamp: str = ""
    config: dict = field(default_factory=dict)
    # Calibration metrics (when Bayesian aggregation is used)
    ece: float = 0.0  # Expected Calibration Error
    mce: float = 0.0  # Maximum Calibration Error
    brier_score: float = 0.0  # Brier score
    calibration_data: dict = field(default_factory=dict)  # For reliability diagram


# =============================================================================
# Benchmark Data Loaders
# =============================================================================

def load_medmcqa(n_samples: int = 100, split: str = "validation") -> list[BenchmarkSample]:
    """Load MedMCQA samples."""
    parquet_files = list((BENCHMARK_DIR / "medmcqa").rglob(f"*{split}*.parquet"))
    if not parquet_files:
        raise FileNotFoundError("MedMCQA parquet files not found")

    df = pd.read_parquet(parquet_files[0])
    if 0 < n_samples < len(df):
        df = df.sample(n=n_samples, random_state=42)

    samples = []
    for idx, row in df.iterrows():
        options = [row['opa'], row['opb'], row['opc'], row['opd']]
        gt_idx = int(row['cop'])
        gt_letter = ['A', 'B', 'C', 'D'][gt_idx]

        samples.append(BenchmarkSample(
            id=str(idx),
            question=row['question'],
            options=options,
            ground_truth=gt_letter,
            metadata={"subject": row.get('subject_name', 'unknown')},
        ))
    return samples


def load_medqa(n_samples: int = 100) -> list[BenchmarkSample]:
    """Load MedQA samples."""
    test_file = BENCHMARK_DIR / "medqa" / "data_clean" / "questions" / "US" / "test.jsonl"
    if not test_file.exists():
        raise FileNotFoundError("MedQA test.jsonl not found")

    with open(test_file, 'r') as f:
        lines = f.readlines()

    random.seed(42)
    if 0 < n_samples < len(lines):
        lines = random.sample(lines, n_samples)

    samples = []
    for i, line in enumerate(lines):
        data = json.loads(line)
        options_dict = data['options']
        option_keys = sorted(options_dict.keys())
        options = [options_dict[k] for k in option_keys]

        # Find GT letter
        gt_answer = data['answer']
        gt_letter = None
        for k, v in options_dict.items():
            if v == gt_answer:
                gt_letter = k
                break

        samples.append(BenchmarkSample(
            id=str(i),
            question=data['question'],
            options=options,
            ground_truth=gt_letter or 'A',
            metadata={"answer_text": gt_answer},
        ))
    return samples


def load_mmlu(n_samples: int = 100, subject: str = "medical") -> list[BenchmarkSample]:
    """Load MMLU samples.

    Args:
        n_samples: Number of samples (-1 for all)
        subject: Subject filter. Use "medical" for all medical subjects,
                 or specific subject name like "clinical_knowledge"
    """
    data_dir = BENCHMARK_DIR / "mmlu" / "data" / "test"

    # Medical subjects list
    medical_subjects = [
        "anatomy", "clinical_knowledge", "college_biology",
        "college_medicine", "medical_genetics", "professional_medicine",
        "nutrition", "virology"
    ]

    if subject == "medical":
        # Load all medical subjects
        csv_files = []
        for subj in medical_subjects:
            files = list(data_dir.glob(f"{subj}_test.csv"))
            csv_files.extend(files)
    else:
        csv_files = list(data_dir.glob(f"*{subject}*.csv"))

    if not csv_files:
        csv_files = list(data_dir.glob("*.csv"))

    if not csv_files:
        raise FileNotFoundError("MMLU CSV files not found")

    # Combine multiple files if needed
    dfs = []
    for f in csv_files:
        df = pd.read_csv(f, header=None)
        df['subject'] = f.stem
        dfs.append(df)

    df = pd.concat(dfs, ignore_index=True)
    if 0 < n_samples < len(df):
        df = df.sample(n=n_samples, random_state=42)

    samples = []
    for idx, row in df.iterrows():
        options = [str(row[1]), str(row[2]), str(row[3]), str(row[4])]
        gt_letter = str(row[5])

        samples.append(BenchmarkSample(
            id=str(idx),
            question=str(row[0]),
            options=options,
            ground_truth=gt_letter,
            metadata={"subject": row.get('subject', 'unknown')},
        ))
    return samples


def load_nejm(n_samples: int = 50) -> list[BenchmarkSample]:
    """Load NEJM samples."""
    nejm_file = BENCHMARK_DIR / "agentclinic" / "agentclinic_nejm_extended.jsonl"
    if not nejm_file.exists():
        raise FileNotFoundError("NEJM jsonl not found")

    with open(nejm_file, 'r') as f:
        lines = f.readlines()

    random.seed(42)
    if 0 < n_samples < len(lines):
        lines = random.sample(lines, n_samples)

    samples = []
    for i, line in enumerate(lines):
        data = json.loads(line)
        answers = data['answers']
        options = [a.get('text', a.get('answer', '')) for a in answers]

        # Find correct answer and convert to letter
        gt_idx = 0
        for j, ans in enumerate(answers):
            if ans.get('correct', False):
                gt_idx = j
                break

        # Convert index to letter (0 -> A, 1 -> B, etc.)
        gt_letter = chr(ord('A') + gt_idx)

        samples.append(BenchmarkSample(
            id=str(i),
            question=data['question'],
            options=options,
            ground_truth=gt_letter,
            metadata={"patient_info": data.get('patient_info', '')},
        ))
    return samples


def load_qa4mre(n_samples: int = 40) -> list[BenchmarkSample]:
    """Load QA4MRE Alzheimer's reading comprehension samples."""
    csv_file = BENCHMARK_DIR / "qa4mre" / "2013.alzheimers.EN_train.csv"
    if not csv_file.exists():
        raise FileNotFoundError(f"QA4MRE CSV not found: {csv_file}")

    df = pd.read_csv(csv_file)

    random.seed(42)
    if 0 < n_samples < len(df):
        df = df.sample(n=n_samples, random_state=42)

    samples = []
    for idx, row in df.iterrows():
        # Parse answer options (stored as string repr with numpy arrays)
        # Use eval with numpy's array function
        answer_opts = eval(row['answer_options'], {"array": np.array, "dtype": None, "object": object})
        options = list(answer_opts['answer_str'])

        # Ground truth: correct_answer_id is 1-indexed
        gt_idx = int(row['correct_answer_id']) - 1
        gt_letter = ['A', 'B', 'C', 'D', 'E'][gt_idx]

        # Full document context
        doc_context = str(row.get('document_str', ''))

        samples.append(BenchmarkSample(
            id=str(idx),
            question=row['question_str'],
            options=options,
            ground_truth=gt_letter,
            context=doc_context,
            metadata={"topic": row.get('topic_name', 'Alzheimer')},
        ))
    return samples


def load_fairvlmed(n_samples: int = 50, split: str = "Test") -> list[BenchmarkSample]:
    """Load FairVLMed glaucoma detection samples."""
    data_dir = BENCHMARK_DIR / "fairvlmed" / "data" / split
    if not data_dir.exists():
        raise FileNotFoundError(f"FairVLMed {split} directory not found: {data_dir}")

    npz_files = list(data_dir.glob("*.npz"))
    if not npz_files:
        raise FileNotFoundError("FairVLMed NPZ files not found")

    random.seed(42)
    if 0 < n_samples < len(npz_files):
        npz_files = random.sample(npz_files, n_samples)

    # Create temp directory for images
    temp_dir = Path(tempfile.mkdtemp(prefix="fairvlmed_"))

    samples = []
    for i, npz_file in enumerate(npz_files):
        data = np.load(npz_file)
        image_array = data['slo_fundus']  # 664x512 uint8 image
        glaucoma_label = int(data['glaucoma'])  # 0 or 1

        # Save image to temp file
        img = Image.fromarray(image_array)
        image_path = temp_dir / f"{npz_file.stem}.png"
        img.save(image_path)

        # Convert to MCQ format
        gt_letter = "A" if glaucoma_label == 1 else "B"

        samples.append(BenchmarkSample(
            id=npz_file.stem,
            question="Based on this fundus image, does this patient have glaucoma?",
            options=["Yes, glaucoma is present", "No, glaucoma is not present"],
            ground_truth=gt_letter,
            image_path=str(image_path),
            metadata={"original_label": glaucoma_label, "temp_dir": str(temp_dir)},
        ))

    return samples


def load_iu_xray(n_samples: int = 50) -> list[BenchmarkSample]:
    """Load IU X-ray report generation samples (converted to MCQ)."""
    data_dir = BENCHMARK_DIR / "iu_xray"
    reports_csv = data_dir / "indiana_reports.csv"
    projections_csv = data_dir / "indiana_projections.csv"

    # Try multiple image directories
    image_dirs = [
        data_dir / "images" / "images_normalized",
        data_dir / "image",
    ]
    image_dir = None
    for d in image_dirs:
        if d.exists():
            image_dir = d
            break

    if not reports_csv.exists():
        raise FileNotFoundError(f"IU X-ray reports CSV not found: {reports_csv}")

    df_reports = pd.read_csv(reports_csv)
    # Filter to samples with findings
    df_reports = df_reports.dropna(subset=['findings'])
    df_reports = df_reports[df_reports['findings'].str.len() > 10]

    # Load projections to get image filenames
    df_proj = None
    if projections_csv.exists():
        df_proj = pd.read_csv(projections_csv)
        # Get frontal images only
        df_proj = df_proj[df_proj['projection'] == 'Frontal']

    # Keep full dataset for distractors
    df_full = df_reports.copy()

    random.seed(42)
    if 0 < n_samples < len(df_reports):
        df_reports = df_reports.sample(n=n_samples, random_state=42)

    samples = []
    for idx, row in df_reports.iterrows():
        uid = row['uid']
        findings = str(row['findings']).strip()
        impression = str(row.get('impression', '')).strip()

        # Find image path using projections file
        image_path = None
        if df_proj is not None and image_dir is not None:
            proj_row = df_proj[df_proj['uid'] == uid]
            if not proj_row.empty:
                filename = proj_row.iloc[0]['filename']
                candidate = image_dir / filename
                if candidate.exists():
                    image_path = str(candidate)

        # Fallback: search in image directory by uid prefix
        if not image_path and image_dir is not None:
            matches = list(image_dir.glob(f"{uid}_IM-*-1001.dcm.png"))
            if not matches:
                matches = list(image_dir.glob(f"{uid}_IM-*.png"))
            if matches:
                image_path = str(matches[0])

        if not image_path:
            continue  # Skip samples without images

        # Create MCQ from findings
        # Generate distractors from full dataset (not just sampled)
        other_findings = df_full[df_full['uid'] != uid]['findings'].dropna().tolist()
        if len(other_findings) < 3:
            continue

        distractors = random.sample(other_findings, 3)

        # Truncate options if too long
        options = [findings[:300]] + [d[:300] for d in distractors[:3]]
        random.shuffle(options)

        gt_idx = options.index(findings[:300])
        gt_letter = ['A', 'B', 'C', 'D'][gt_idx]

        samples.append(BenchmarkSample(
            id=str(uid),
            question="Based on this chest X-ray, which finding best describes the image?",
            options=options,
            ground_truth=gt_letter,
            image_path=image_path,
            metadata={"original_findings": findings, "impression": impression},
        ))

    return samples


def load_mimic_cxr(n_samples: int = 50) -> list[BenchmarkSample]:
    """Load MIMIC-CXR report generation samples (converted to MCQ)."""
    data_dir = BENCHMARK_DIR / "mimic-code" / "mimic-iv-cxr"

    # Try to find CSV or JSONL file
    csv_files = list(data_dir.rglob("*.csv"))
    jsonl_files = list(data_dir.rglob("*.jsonl"))

    if not csv_files and not jsonl_files:
        raise FileNotFoundError(f"MIMIC-CXR data files not found in: {data_dir}")

    # Try CSV first
    df = None
    if csv_files:
        for csv_file in csv_files:
            try:
                df = pd.read_csv(csv_file)
                if 'findings' in df.columns or 'report' in df.columns:
                    break
            except Exception:
                continue

    if df is None and jsonl_files:
        # Try JSONL
        records = []
        with open(jsonl_files[0], 'r') as f:
            for line in f:
                records.append(json.loads(line))
        df = pd.DataFrame(records)

    if df is None:
        raise FileNotFoundError("Could not load MIMIC-CXR data")

    # Find the text column
    text_col = None
    for col in ['findings', 'report', 'impression', 'text']:
        if col in df.columns:
            text_col = col
            break

    if text_col is None:
        raise ValueError(f"No text column found in MIMIC-CXR data. Columns: {df.columns.tolist()}")

    # Filter valid samples
    df = df.dropna(subset=[text_col])
    df = df[df[text_col].str.len() > 10]

    # Keep full dataset for distractors
    df_full = df.copy()

    random.seed(42)
    if 0 < n_samples < len(df):
        df = df.sample(n=n_samples, random_state=42)

    # Find image directory
    image_dir = data_dir / "files"
    if not image_dir.exists():
        image_dir = data_dir / "images"

    samples = []
    for idx, row in df.iterrows():
        findings = str(row[text_col]).strip()

        # Try to find image path from metadata
        image_path = None
        if 'dicom_id' in row:
            matches = list(image_dir.rglob(f"*{row['dicom_id']}*.jpg"))
            if matches:
                image_path = str(matches[0])
        elif 'study_id' in row:
            matches = list(image_dir.rglob(f"*{row['study_id']}*/*.jpg"))
            if matches:
                image_path = str(matches[0])

        if not image_path:
            # Try any image in the directory
            all_images = list(image_dir.rglob("*.jpg"))[:1]
            if all_images:
                image_path = str(all_images[0])

        if not image_path:
            continue  # Skip samples without images

        # Create MCQ from findings (use full dataset for distractors)
        other_findings = df_full[df_full.index != idx][text_col].dropna().tolist()
        if len(other_findings) < 3:
            continue

        distractors = random.sample(other_findings, 3)

        # Truncate options if too long
        options = [findings[:300]] + [d[:300] for d in distractors[:3]]
        random.shuffle(options)

        gt_idx = options.index(findings[:300])
        gt_letter = ['A', 'B', 'C', 'D'][gt_idx]

        samples.append(BenchmarkSample(
            id=str(idx),
            question="Based on this chest X-ray, which finding best describes the image?",
            options=options,
            ground_truth=gt_letter,
            image_path=image_path,
            metadata={"original_findings": findings},
        ))

    return samples


def load_vqa_rad(n_samples: int = 100) -> list[BenchmarkSample]:
    """
    Load VQA-RAD radiology visual QA samples.

    VQA-RAD is a radiology VQA dataset with 3,515 QA pairs on 315 images.
    Questions are either closed-ended (yes/no) or open-ended.

    Data source: https://huggingface.co/datasets/flaviagiammarino/vqa-rad
    """
    data_dir = BENCHMARK_DIR / "vqa_rad"
    test_file = data_dir / "test.json"

    if not test_file.exists():
        # Try to download
        print("VQA-RAD data not found. Attempting to download...")
        try:
            from datasets import load_dataset

            dataset = load_dataset("flaviagiammarino/vqa-rad", split="test")

            # Create images directory
            images_dir = data_dir / "images"
            images_dir.mkdir(parents=True, exist_ok=True)

            # Process and save
            samples_data = []
            for idx, item in enumerate(dataset):
                # Save image
                image = item["image"]
                image_path = images_dir / f"vqa_rad_{idx}.png"
                image.save(image_path)

                # Determine answer type from answer text (HF dataset lacks this field)
                answer = item["answer"]
                answer_type = "CLOSED" if answer.lower() in ["yes", "no"] else "OPEN"

                samples_data.append({
                    "id": str(idx),
                    "question": item["question"],
                    "answer": answer,
                    "image_path": str(image_path),
                    "answer_type": answer_type,
                })

            # Save metadata
            with open(test_file, "w") as f:
                json.dump(samples_data, f, indent=2)

            print(f"Downloaded {len(samples_data)} VQA-RAD samples")

        except ImportError:
            raise FileNotFoundError(
                "VQA-RAD data not found and 'datasets' not installed. "
                "Please run: pip install datasets"
            )
        except Exception as e:
            raise FileNotFoundError(f"Failed to download VQA-RAD: {e}")

    # Load from JSON
    with open(test_file, 'r') as f:
        all_samples = json.load(f)

    random.seed(42)
    if 0 < n_samples < len(all_samples):
        all_samples = random.sample(all_samples, n_samples)

    samples = []
    for item in all_samples:
        answer = item["answer"]
        # Determine answer type from actual answer text (metadata may be unreliable)
        answer_type = "CLOSED" if answer.lower() in ["yes", "no"] else "OPEN"

        # For closed-ended (yes/no) questions, create binary MCQ
        if answer_type == "CLOSED":
            options = ["Yes", "No"]
            gt_letter = "A" if answer.lower() == "yes" else "B"
        else:
            # For open-ended questions, create MCQ with the answer and distractors
            # Use other answers as distractors
            other_answers = [s["answer"] for s in all_samples
                           if s["id"] != item["id"] and s["answer"].lower() not in ["yes", "no"]]
            if len(other_answers) < 3:
                other_answers = ["Not applicable", "Unable to determine", "Insufficient information"]

            distractors = random.sample(other_answers, min(3, len(other_answers)))
            options = [answer] + distractors
            random.shuffle(options)
            gt_idx = options.index(answer)
            gt_letter = ['A', 'B', 'C', 'D'][gt_idx]

        # Check if image exists
        image_path = item.get("image_path", "")
        if not image_path or not Path(image_path).exists():
            # Try to find in images directory
            images_dir = data_dir / "images"
            candidate = images_dir / f"vqa_rad_{item['id']}.png"
            if candidate.exists():
                image_path = str(candidate)
            else:
                continue  # Skip if no image

        samples.append(BenchmarkSample(
            id=item["id"],
            question=item["question"],
            options=options,
            ground_truth=gt_letter,
            image_path=image_path,
            metadata={"answer_type": answer_type, "original_answer": answer},
        ))

    return samples


# =============================================================================
# Image Encoding Helper
# =============================================================================

def encode_image_to_base64(image_path: str) -> str:
    """Encode an image file to base64 string."""
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_image_media_type(image_path: str) -> str:
    """Get the media type for an image based on file extension."""
    ext = Path(image_path).suffix.lower()
    media_types = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }
    return media_types.get(ext, "image/png")


# =============================================================================
# Reconciliation Helper
# =============================================================================

def _build_updated_opinions(
    original_opinions: list[dict],
    reconciliation_result,
) -> list[dict]:
    """
    Merge reconciliation results back into expert opinions for re-aggregation.

    For reconciled experts: replace `response` with a synthetic parseable text
    containing the updated answer and confidence.
    For non-reconciled experts: keep the original opinion unchanged.

    Args:
        original_opinions: Original expert_opinions list from ExpertPanel.discuss()
        reconciliation_result: ReconciliationResult from PerspectiveReconciler.reconcile()

    Returns:
        Updated list of opinion dicts suitable for BayesianAggregator.aggregate()
    """
    # Build lookup: expert_name -> updated opinion from reconciliation
    updated_map = {}
    for updated in reconciliation_result.updated_opinions:
        name = updated.get("expert_name", "")
        if name and updated.get("updated_answer"):
            updated_map[name] = updated

    result = []
    for opinion in original_opinions:
        name = opinion["expert_name"]
        if name in updated_map:
            u = updated_map[name]
            conf_pct = int(u["updated_confidence"] * 100)
            synthetic_response = (
                f"FINAL ANSWER: [{u['updated_answer']}]\n"
                f"Confidence: {conf_pct}%\n"
                f"Reasoning: {u.get('reconciliation_response', '')[:500]}"
            )
            updated_opinion = dict(opinion)
            updated_opinion["response"] = synthetic_response
            result.append(updated_opinion)
        else:
            result.append(opinion)

    return result


# =============================================================================
# Pipeline Modes
# =============================================================================

# Default model for benchmarks
DEFAULT_MODEL = "azure-gpt-4.1"

def get_llm(model: str | None = None):
    """Get LLM instance.

    Args:
        model: Model name. Supports:
            - OpenAI: gpt-4, gpt-4o
            - Azure: azure-gpt-4.1
            - Anthropic: claude-sonnet-4-5, claude-opus-4-5
            - Gemini: gemini-*
            - Ollama: llama, mistral, qwen, deepseek
    """
    model = model or DEFAULT_MODEL
    return cura_get_llm(model=model, temperature=0)


@retry_with_backoff(max_retries=5, base_delay=20.0, max_delay=120.0)
def run_baseline(sample: BenchmarkSample, llm) -> PredictionResult:
    """Run baseline direct LLM prediction (supports both text and vision)."""
    start_time = time.time()

    # Format options - always use letters
    all_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    labels = all_labels[:len(sample.options)]

    options_str = "\n".join([f"{labels[i]}) {opt}" for i, opt in enumerate(sample.options)])

    labels_str = "/".join(labels)
    prompt = f"""Answer this medical question. Put your final answer in double brackets, like [[A]] or [[B]].

Question: {sample.question}

{options_str}

Answer with [[{labels_str}]]:"""

    if sample.context:
        # For reading comprehension tasks like QA4MRE, use full context
        prompt = f"""Read the following passage carefully and answer the question based ONLY on the information provided in the passage.

=== PASSAGE ===
{sample.context}

=== QUESTION ===
{sample.question}

=== OPTIONS ===
{options_str}

Put your final answer in double brackets, like [[A]] or [[B]]:"""

    # Handle vision samples
    if sample.image_path:
        image_base64 = encode_image_to_base64(sample.image_path)
        media_type = get_image_media_type(sample.image_path)

        # Create multimodal message content
        message_content = [
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:{media_type};base64,{image_base64}",
                    "detail": "high"
                }
            },
            {
                "type": "text",
                "text": prompt
            }
        ]
        response = llm.invoke([HumanMessage(content=message_content)])
    else:
        response = llm.invoke([HumanMessage(content=prompt)])

    # Extract prediction using smart extraction
    pred = extract_answer_from_text(response.content, labels)

    latency = (time.time() - start_time) * 1000

    return PredictionResult(
        sample_id=sample.id,
        question=sample.question,
        ground_truth=sample.ground_truth,
        prediction=pred,
        is_correct=(pred == sample.ground_truth),
        mode="baseline",
        latency_ms=latency,
    )


@retry_with_backoff(max_retries=5, base_delay=20.0, max_delay=120.0)
def run_kg_augmented(sample: BenchmarkSample, kg_type: str = "medqa_kg", model: str | None = None) -> PredictionResult:
    """Run KG-augmented prediction."""
    start_time = time.time()

    # Set appropriate KG
    kg_map = {
        "medqa": KGType.MEDQA_KG,
        "medmcqa": KGType.MEDMCQA_KG,
        "mmlu": KGType.MMLU_KG,
        "nejm": KGType.MEDQA_KG,
    }
    set_active_kg(kg_map.get(kg_type, KGType.MEDQA_KG))

    # Format question with options - always use letters
    all_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    labels = all_labels[:len(sample.options)]

    options_str = "\n".join([f"{labels[i]}) {opt}" for i, opt in enumerate(sample.options)])
    full_question = f"{sample.question}\n\nOptions:\n{options_str}"

    # Run KG-augmented QA
    try:
        result = answer_with_kg(
            question=full_question,
            use_kg=True,
            model=model,
        )
        reasoning = result.reasoning
        answer_text = result.answer

        # Extract prediction using smart extraction
        pred = extract_answer_from_text(answer_text, labels)

        kg_triples = []
        if result.kg_context and result.kg_context.reranked_knowledge:
            kg_triples = result.kg_context.reranked_knowledge.reranked_triples[:5]

    except Exception as e:
        print(f"    KG failed: {e}, falling back to baseline")
        llm = get_llm(model)
        return run_baseline(sample, llm)

    latency = (time.time() - start_time) * 1000

    return PredictionResult(
        sample_id=sample.id,
        question=sample.question,
        ground_truth=sample.ground_truth,
        prediction=pred,
        is_correct=(pred == sample.ground_truth),
        mode="kg",
        kg_used=True,
        kg_triples=kg_triples,
        reasoning=reasoning[:500] if reasoning else "",
        latency_ms=latency,
    )


@retry_with_backoff(max_retries=5, base_delay=20.0, max_delay=120.0)
def run_expert_panel_mode(
    sample: BenchmarkSample,
    num_experts: int = 2,
    model: str | None = None,
    benchmark: str | None = None,
    use_bayesian: bool = False,
    use_tom: bool | None = None,
    use_user_tom: bool = False,
    use_reconciliation: bool = False,
) -> PredictionResult:
    """Run expert panel prediction with optional Bayesian aggregation, Theory of Mind,
    UserToM inference, and Tier 2 reconciliation."""
    start_time = time.time()

    # Format question with options
    # Format options - always use letters
    all_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    labels = all_labels[:len(sample.options)]

    options_str = "\n".join([f"{labels[i]}) {opt}" for i, opt in enumerate(sample.options)])

    # Add context if available (for reading comprehension tasks) - use full context
    additional_context = ""
    if sample.context:
        # Reading comprehension mode - structured reasoning with document citation
        full_question = f"""This is a READING COMPREHENSION task. Answer based ONLY on the provided document.

=== DOCUMENT ===
{sample.context}

=== QUESTION ===
{sample.question}

=== OPTIONS ===
{options_str}

=== INSTRUCTIONS ===
You MUST follow this structured reasoning process:

1. **Question Analysis**: What exactly is the question asking for?
   - If asking for "gene symbol": Look for official gene names (e.g., GSK3, BACE1), NOT protein names (e.g., GSK3β)
   - If asking for "protein": Must be an actual protein, NOT a DNA sequence or element
   - If asking for "method/technique": Find the specific method mentioned in the document

2. **Document Search**: Find and QUOTE the exact sentence(s) from the document that contain the answer.

3. **Option Verification**: Check each option against the document quote.

4. **Final Answer**: State your answer with [[X]] format.

IMPORTANT: Do NOT rely on general knowledge. The answer MUST be supported by text in the document."""
    else:
        # Standard mode for non-reading comprehension tasks
        benchmark_note = ""
        if benchmark:
            benchmark_note = "This is a benchmark evaluation. Please analyze carefully and choose the answer you believe is correct.\n\n"

        full_question = f"{benchmark_note}{sample.question}\n\nOptions:\n{options_str}\n\nWhich option is correct? Provide the letter."

    # --- UserToM: infer user mental state and add as context for experts ---
    user_tom_context = ""
    if use_user_tom:
        try:
            user_tom = UserToM(model=model)
            mental_state = user_tom.infer(sample.question)
            user_tom_context = user_tom.format_context_for_experts(mental_state)
            safe_print(f"    [UserToM] expertise={mental_state.expertise_level}, depth={mental_state.recommended_depth}")
        except Exception as e:
            safe_print(f"    [UserToM] inference failed: {e}, continuing without")

    if user_tom_context:
        additional_context = (additional_context + "\n\n" + user_tom_context).strip() if additional_context else user_tom_context

    # Bayesian aggregation fields (defaults)
    bayesian_used = False
    posterior_probabilities = {}
    uncertainty = 0.0
    confidence = 0.0
    safety_flag = False

    try:
        # Use ExpertPanel directly with temperature=0 for reproducible benchmark results
        panel = ExpertPanel(
            model=model,
            num_experts=num_experts,
            include_moderator=True,
            temperature=0,  # Use temperature=0 for deterministic results
            use_tom=use_tom,
        )
        result = panel.discuss(
            question=full_question,
            additional_context=additional_context,
            image_path=sample.image_path,
        )

        synthesis = result.get("synthesis", "")
        expert_opinions = result.get("expert_opinions", [])

        pred = extract_answer_from_text(synthesis, labels)

        # Bayesian aggregation: provides calibration metrics and catches
        # moderator synthesis errors (when moderator disagrees with unanimous experts)
        if use_bayesian:
            try:
                aggregator = BayesianAggregator(llm=get_llm(model))
                bayesian_result = aggregator.aggregate(result, labels)
                bayesian_used = True
                posterior_probabilities = bayesian_result.posterior_probabilities
                uncertainty = bayesian_result.uncertainty
                confidence = bayesian_result.confidence
                safety_flag = bayesian_result.safety_flag

                safe_print(f"    [Bayesian] pred={pred}, bayesian={bayesian_result.selected_answer}, conf={confidence:.2f}, uncertainty={uncertainty:.2f}")

                # --- Tier 2 Reconciliation: if uncertainty is high, reconcile ---
                if use_reconciliation:
                    try:
                        reconciler = PerspectiveReconciler(model=model)
                        distinct_answers = len(set(
                            op.chosen_answer for op in bayesian_result.expert_opinions
                            if op.chosen_answer and op.expert_name != "Moderator"
                        ))
                        if reconciler.should_reconcile(uncertainty, distinct_answers):
                            safe_print(f"    [Reconciliation] Triggered (uncertainty={uncertainty:.2f}, distinct={distinct_answers})")
                            expert_system_prompts = result.get("expert_system_prompts", {})
                            recon_result = reconciler.reconcile(expert_opinions, expert_system_prompts)

                            if recon_result.triggered and recon_result.updated_opinions:
                                updated_opinions = _build_updated_opinions(expert_opinions, recon_result)
                                updated_result = dict(result)
                                updated_result["expert_opinions"] = updated_opinions
                                bayesian_result_2 = aggregator.aggregate(updated_result, labels)
                                expert_answers_2 = [op.chosen_answer for op in bayesian_result_2.expert_opinions
                                                    if op.chosen_answer and op.expert_name != "Moderator"]
                                unique_2 = set(expert_answers_2)
                                if len(unique_2) == 1 and len(expert_answers_2) >= 2:
                                    pred = expert_answers_2[0]
                                posterior_probabilities = bayesian_result_2.posterior_probabilities
                                uncertainty = bayesian_result_2.uncertainty
                                confidence = bayesian_result_2.confidence
                                safety_flag = bayesian_result_2.safety_flag
                                safe_print(f"    [Reconciliation] Re-aggregated: pred={pred}, conf={confidence:.2f}, uncertainty={uncertainty:.2f}")
                    except Exception as e:
                        safe_print(f"    [Reconciliation] failed: {e}")

            except Exception as e:
                safe_print(f"    [Bayesian] aggregation failed: {e}, keeping moderator answer")

    except Exception as e:
        print(f"    Expert panel failed: {e}, falling back to baseline")
        llm = get_llm(model)
        return run_baseline(sample, llm)

    latency = (time.time() - start_time) * 1000

    return PredictionResult(
        sample_id=sample.id,
        question=sample.question,
        ground_truth=sample.ground_truth,
        prediction=pred,
        is_correct=(pred == sample.ground_truth),
        mode="expert_panel",
        expert_opinions=expert_opinions,
        reasoning=synthesis[:500] if synthesis else "",
        latency_ms=latency,
        bayesian_used=bayesian_used,
        posterior_probabilities=posterior_probabilities,
        uncertainty=uncertainty,
        confidence=confidence,
        safety_flag=safety_flag,
    )


@retry_with_backoff(max_retries=5, base_delay=20.0, max_delay=120.0)
def run_expert_debate_mode(sample: BenchmarkSample, model: str | None = None, benchmark: str | None = None, max_rounds: int = 3) -> PredictionResult:
    """Run expert debate mode - two experts debate until they agree."""
    start_time = time.time()

    # Format options
    all_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    labels = all_labels[:len(sample.options)]
    options_str = "\n".join([f"{labels[i]}) {opt}" for i, opt in enumerate(sample.options)])

    benchmark_note = "This is a benchmark evaluation. Please analyze carefully and choose the answer you believe is correct.\n\n"

    # Include context for reading comprehension tasks
    if sample.context:
        base_question = f"""Read the following passage carefully and answer the question based ONLY on the information provided in the passage.

=== PASSAGE ===
{sample.context}

=== QUESTION ===
{benchmark_note}{sample.question}

=== OPTIONS ===
{options_str}"""
    else:
        base_question = f"{benchmark_note}{sample.question}\n\nOptions:\n{options_str}"

    llm = get_llm(model)

    # Prepare image content if available
    image_content = None
    if sample.image_path:
        image_base64 = encode_image_to_base64(sample.image_path)
        media_type = get_image_media_type(sample.image_path)
        image_content = {
            "type": "image_url",
            "image_url": {
                "url": f"data:{media_type};base64,{image_base64}",
                "detail": "high"
            }
        }

    def make_message(text: str) -> HumanMessage:
        """Create message with optional image."""
        if image_content:
            return HumanMessage(content=[image_content, {"type": "text", "text": text}])
        return HumanMessage(content=text)

    # Expert definitions
    expert1_system = """You are a Senior Ophthalmologist with 20 years of clinical experience.
You must provide your answer in this format:
**My Answer: [X]**
Then explain your reasoning."""

    expert2_system = """You are a Professor of Medical Imaging and AI in Healthcare.
You must provide your answer in this format:
**My Answer: [X]**
Then explain your reasoning."""

    debate_history = []
    expert1_answer = None
    expert2_answer = None

    try:
        # Round 1: Independent analysis (no anchoring bias)
        safe_print(f"    [Round 1] Both experts analyzing independently...")
        independent_prompt = f"{base_question}\n\nAnalyze carefully and provide your answer with **My Answer: [X]** format."

        # Both experts analyze independently
        resp1 = llm.invoke([SystemMessage(content=expert1_system), make_message(independent_prompt)])
        expert1_answer = extract_answer_from_text(resp1.content, labels)
        debate_history.append({"expert": "Ophthalmologist", "round": 1, "answer": expert1_answer, "reasoning": resp1.content[:500]})

        resp2 = llm.invoke([SystemMessage(content=expert2_system), make_message(independent_prompt)])
        expert2_answer = extract_answer_from_text(resp2.content, labels)
        debate_history.append({"expert": "Professor", "round": 1, "answer": expert2_answer, "reasoning": resp2.content[:500]})

        safe_print(f"    [Round 1] Expert1: {expert1_answer}, Expert2: {expert2_answer} (independent)")

        # Continue debate if they disagree
        current_round = 2
        prev_resp1 = resp1.content
        prev_resp2 = resp2.content

        while expert1_answer != expert2_answer and current_round <= max_rounds:
            safe_print(f"    [Round {current_round}] Experts disagree ({expert1_answer} vs {expert2_answer}), debating...")

            # Both experts see each other's arguments and respond
            debate_prompt1 = f"""{base_question}

=== DEBATE ===
Your previous answer: {expert1_answer}
Your reasoning: {prev_resp1[:600]}

The Professor's answer: {expert2_answer}
Professor's reasoning: {prev_resp2[:600]}

You disagree with the Professor. Review their argument carefully.
- If their reasoning is more convincing, you may change your answer.
- If you believe you are correct, explain why their argument is flawed.

Provide your final answer with **My Answer: [X]** format."""

            debate_prompt2 = f"""{base_question}

=== DEBATE ===
Your previous answer: {expert2_answer}
Your reasoning: {prev_resp2[:600]}

The Ophthalmologist's answer: {expert1_answer}
Ophthalmologist's reasoning: {prev_resp1[:600]}

You disagree with the Ophthalmologist. Review their argument carefully.
- If their reasoning is more convincing, you may change your answer.
- If you believe you are correct, explain why their argument is flawed.

Provide your final answer with **My Answer: [X]** format."""

            # Both respond to each other's arguments
            resp1 = llm.invoke([SystemMessage(content=expert1_system), make_message(debate_prompt1)])
            resp2 = llm.invoke([SystemMessage(content=expert2_system), make_message(debate_prompt2)])

            expert1_answer = extract_answer_from_text(resp1.content, labels)
            expert2_answer = extract_answer_from_text(resp2.content, labels)

            debate_history.append({"expert": "Ophthalmologist", "round": current_round, "answer": expert1_answer, "reasoning": resp1.content[:500]})
            debate_history.append({"expert": "Professor", "round": current_round, "answer": expert2_answer, "reasoning": resp2.content[:500]})

            prev_resp1 = resp1.content
            prev_resp2 = resp2.content

            safe_print(f"    [Round {current_round}] Expert1: {expert1_answer}, Expert2: {expert2_answer}")
            current_round += 1

        # Final answer: use consensus or last expert1 answer if no consensus
        if expert1_answer == expert2_answer:
            final_answer = expert1_answer
            consensus = True
        else:
            # No consensus after max rounds - use majority from debate history or expert1's final answer
            final_answer = expert1_answer
            consensus = False
            safe_print(f"    [No consensus after {max_rounds} rounds] Using Expert1's answer: {final_answer}")

    except Exception as e:
        safe_print(f"    Expert debate failed: {e}, falling back to baseline")
        return run_baseline(sample, llm)

    latency = (time.time() - start_time) * 1000

    return PredictionResult(
        sample_id=sample.id,
        question=sample.question,
        ground_truth=sample.ground_truth,
        prediction=final_answer,
        is_correct=(final_answer == sample.ground_truth),
        mode="expert_debate",
        expert_opinions=debate_history,
        reasoning=f"Consensus: {consensus}, Rounds: {current_round-1}, Final: {final_answer}",
        latency_ms=latency,
    )


@retry_with_backoff(max_retries=5, base_delay=20.0, max_delay=120.0)
def run_full_pipeline(
    sample: BenchmarkSample,
    kg_type: str = "medqa_kg",
    num_experts: int = 2,
    model: str | None = None,
    use_bayesian: bool = False,
    use_tom: bool | None = None,
    use_user_tom: bool = False,
    use_reconciliation: bool = False,
) -> PredictionResult:
    """Run full pipeline: KG + Expert Panel with optional Bayesian aggregation, ToM,
    UserToM inference, and Tier 2 reconciliation."""
    start_time = time.time()

    # Set appropriate KG
    kg_map = {
        "medqa": KGType.MEDQA_KG,
        "medmcqa": KGType.MEDMCQA_KG,
        "mmlu": KGType.MMLU_KG,
        "nejm": KGType.MEDQA_KG,
    }
    set_active_kg(kg_map.get(kg_type, KGType.MEDQA_KG))

    # Format question with options - always use letters
    all_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H']
    labels = all_labels[:len(sample.options)]

    options_str = "\n".join([f"{labels[i]}) {opt}" for i, opt in enumerate(sample.options)])

    # Step 1: Get KG context
    kg_triples = []
    kg_context_str = ""
    try:
        qa = KGAugmentedQA(model=model)
        kg_context = qa.retrieve_kg_context(sample.question)
        if kg_context.reranked_knowledge:
            kg_triples = kg_context.reranked_knowledge.reranked_triples[:5]
            kg_context_str = "\n".join([f"- {t}" for t in kg_triples])
        qa.close()
    except Exception as e:
        print(f"    KG retrieval failed: {e}")

    # Step 2: Run expert panel with KG context
    # Add context if available (for reading comprehension tasks like NEJM/QA4MRE)
    additional_context = ""
    if sample.context:
        # Reading comprehension mode - structured reasoning with document citation
        full_question = f"""This is a READING COMPREHENSION task. Answer based ONLY on the provided document.

=== DOCUMENT ===
{sample.context}

=== QUESTION ===
{sample.question}

=== OPTIONS ===
{options_str}

=== INSTRUCTIONS ===
You MUST follow this structured reasoning process:

1. **Question Analysis**: What exactly is the question asking for?
   - If asking for "gene symbol": Look for official gene names (e.g., GSK3, BACE1), NOT protein names (e.g., GSK3β)
   - If asking for "protein": Must be an actual protein, NOT a DNA sequence or element
   - If asking for "method/technique": Find the specific method mentioned in the document

2. **Document Search**: Find and QUOTE the exact sentence(s) from the document that contain the answer.

3. **Option Verification**: Check each option against the document quote.

4. **Final Answer**: State your answer with [[X]] format.

IMPORTANT: Do NOT rely on general knowledge. The answer MUST be supported by text in the document."""
    else:
        # Standard mode for non-reading comprehension tasks
        benchmark_note = "This is a benchmark evaluation. Please analyze carefully and choose the answer you believe is correct.\n\n"
        full_question = f"{benchmark_note}{sample.question}\n\nOptions:\n{options_str}"
    # Pass KG context as supplementary reference for expert panel
    if kg_context_str:
        additional_context = f"Related medical knowledge (for reference):\n{kg_context_str}"

    # --- UserToM: infer user mental state and add as context for experts ---
    if use_user_tom:
        try:
            user_tom = UserToM(model=model)
            mental_state = user_tom.infer(sample.question)
            user_tom_context = user_tom.format_context_for_experts(mental_state)
            safe_print(f"    [UserToM] expertise={mental_state.expertise_level}, depth={mental_state.recommended_depth}")
            if user_tom_context:
                additional_context = (additional_context + "\n\n" + user_tom_context).strip() if additional_context else user_tom_context
        except Exception as e:
            safe_print(f"    [UserToM] inference failed: {e}, continuing without")

    # Bayesian aggregation fields (defaults)
    bayesian_used = False
    posterior_probabilities = {}
    uncertainty = 0.0
    confidence = 0.0
    safety_flag = False

    try:
        question_text = full_question + "\n\nWhich option is correct? Provide the letter."

        # Always run expert panel with moderator (same flow for all conditions)
        panel = ExpertPanel(num_experts=num_experts, model=model, temperature=0,
                            use_tom=use_tom, include_moderator=True)
        result = panel.discuss(
            question=question_text,
            additional_context=additional_context,
            image_path=sample.image_path,
        )
        synthesis = result.get("synthesis", "")
        expert_opinions = result.get("expert_opinions", [])
        pred = extract_answer_from_text(synthesis, labels)

        # Bayesian aggregation: provides calibration metrics and catches
        # moderator synthesis errors (when moderator disagrees with unanimous experts)
        if use_bayesian:
            try:
                aggregator = BayesianAggregator(llm=get_llm(model))
                bayesian_result = aggregator.aggregate(result, labels)
                bayesian_used = True
                posterior_probabilities = bayesian_result.posterior_probabilities
                uncertainty = bayesian_result.uncertainty
                confidence = bayesian_result.confidence
                safety_flag = bayesian_result.safety_flag

                safe_print(f"    [Bayesian] pred={pred}, bayesian={bayesian_result.selected_answer}, conf={confidence:.2f}, uncertainty={uncertainty:.2f}")

                # --- Tier 2 Reconciliation: if uncertainty is high, reconcile ---
                if use_reconciliation:
                    try:
                        reconciler = PerspectiveReconciler(model=model)
                        distinct_answers = len(set(
                            op.chosen_answer for op in bayesian_result.expert_opinions
                            if op.chosen_answer and op.expert_name != "Moderator"
                        ))
                        if reconciler.should_reconcile(uncertainty, distinct_answers):
                            safe_print(f"    [Reconciliation] Triggered (uncertainty={uncertainty:.2f}, distinct={distinct_answers})")
                            expert_system_prompts = result.get("expert_system_prompts", {})
                            recon_result = reconciler.reconcile(expert_opinions, expert_system_prompts)

                            if recon_result.triggered and recon_result.updated_opinions:
                                updated_opinions = _build_updated_opinions(expert_opinions, recon_result)
                                updated_result = dict(result)
                                updated_result["expert_opinions"] = updated_opinions
                                bayesian_result_2 = aggregator.aggregate(updated_result, labels)
                                # Post-reconciliation: allow expert consensus to override
                                expert_answers_2 = [op.chosen_answer for op in bayesian_result_2.expert_opinions
                                                    if op.chosen_answer and op.expert_name != "Moderator"]
                                unique_2 = set(expert_answers_2)
                                if len(unique_2) == 1 and len(expert_answers_2) >= 2:
                                    pred = expert_answers_2[0]
                                posterior_probabilities = bayesian_result_2.posterior_probabilities
                                uncertainty = bayesian_result_2.uncertainty
                                confidence = bayesian_result_2.confidence
                                safety_flag = bayesian_result_2.safety_flag
                                safe_print(f"    [Reconciliation] Re-aggregated: pred={pred}, conf={confidence:.2f}, uncertainty={uncertainty:.2f}")
                    except Exception as e:
                        safe_print(f"    [Reconciliation] failed: {e}")

            except Exception as e:
                safe_print(f"    [Bayesian] aggregation failed: {e}, keeping moderator answer")

    except Exception as e:
        print(f"    Expert panel failed: {e}, falling back to KG-only")
        return run_kg_augmented(sample, kg_type, model=model)

    latency = (time.time() - start_time) * 1000

    return PredictionResult(
        sample_id=sample.id,
        question=sample.question,
        ground_truth=sample.ground_truth,
        prediction=pred,
        is_correct=(pred == sample.ground_truth),
        mode="full",
        kg_used=True,
        kg_triples=kg_triples,
        expert_opinions=expert_opinions,
        reasoning=synthesis[:500] if synthesis else "",
        latency_ms=latency,
        bayesian_used=bayesian_used,
        posterior_probabilities=posterior_probabilities,
        uncertainty=uncertainty,
        confidence=confidence,
        safety_flag=safety_flag,
    )


# =============================================================================
# Main Benchmark Runner
# =============================================================================

def run_benchmark(
    benchmark: str,
    mode: str = "baseline",
    n_samples: int = 10,
    num_experts: int = 2,
    verbose: bool = True,
    force_kg: bool | None = None,
    model: str | None = None,
    num_workers: int = 10,
    use_bayesian: bool = False,
    use_tom: bool | None = None,
    use_user_tom: bool = False,
    use_reconciliation: bool = False,
) -> BenchmarkResult:
    """
    Run a benchmark with specified mode.

    Args:
        benchmark: Benchmark name (medqa, medmcqa, mmlu, nejm)
        mode: Pipeline mode (baseline, kg, expert_panel, full, auto)
              - auto: Uses expert_panel for benchmarks where KG hurts,
                      uses full pipeline for benchmarks where KG helps
        n_samples: Number of samples to evaluate
        num_experts: Number of experts for panel modes
        verbose: Print progress
        force_kg: Override KG usage (None=use config default, True=force KG, False=skip KG)
        model: LLM model name (default: azure-gpt-4.1)
        num_workers: Number of parallel workers (default: 10)
        use_bayesian: Enable Bayesian belief aggregation for expert panel (default: False)
        use_tom: Enable inter-agent Theory of Mind (Tier 1) (default: None = use config)
        use_user_tom: Enable User-Directed Theory of Mind (default: False)
        use_reconciliation: Enable Tier 2 perspective reconciliation (default: False)

    Returns:
        BenchmarkResult with accuracy and predictions
    """
    # Get benchmark config
    if benchmark not in BENCHMARK_CONFIG:
        raise ValueError(f"Unknown benchmark: {benchmark}")

    config = BENCHMARK_CONFIG[benchmark]
    kg_type = benchmark  # Use benchmark name as kg_type key
    use_kg = config["use_kg"] if force_kg is None else force_kg

    # Handle "auto" mode - select best mode based on config
    actual_mode = mode
    if mode == "auto":
        if use_kg:
            actual_mode = "full"  # KG + Expert Panel
        else:
            actual_mode = "expert_panel"  # Expert Panel only

    model_name = model or DEFAULT_MODEL
    print(f"\n{'='*60}")
    print(f"Benchmark: {benchmark.upper()}")
    print(f"Mode: {mode}" + (f" -> {actual_mode}" if mode == "auto" else ""))
    print(f"Model: {model_name}")
    print(f"KG Enabled: {use_kg} (config default: {config['use_kg']})")
    print(f"Bayesian Aggregation: {use_bayesian}")
    print(f"Theory of Mind: {use_tom}")
    print(f"User ToM: {use_user_tom}")
    print(f"Reconciliation: {use_reconciliation}")
    print(f"Samples: {n_samples}")
    print(f"Workers: {num_workers}")
    print(f"{'='*60}")

    # Load data based on benchmark
    loaders = {
        # Text benchmarks
        "medmcqa": lambda: load_medmcqa(n_samples),
        "medqa": lambda: load_medqa(n_samples),
        "mmlu": lambda: load_mmlu(n_samples),
        "nejm": lambda: load_nejm(n_samples),
        "qa4mre": lambda: load_qa4mre(n_samples),
        # Vision benchmarks
        "fairvlmed": lambda: load_fairvlmed(n_samples),
        "iu_xray": lambda: load_iu_xray(n_samples),
        "mimic_cxr": lambda: load_mimic_cxr(n_samples),
        "vqa_rad": lambda: load_vqa_rad(n_samples),
    }
    samples = loaders[benchmark]()
    is_vision = config.get("is_vision", False)
    print(f"Loaded {len(samples)} samples" + (" (vision)" if is_vision else ""))

    # Progress tracking
    completed = [0]
    correct = [0]
    total = len(samples)
    progress_lock = threading.Lock()

    def process_sample(idx: int, sample: BenchmarkSample) -> PredictionResult:
        """Process a single sample (worker function)."""
        # Each thread gets its own LLM instance for baseline mode
        thread_llm = get_llm(model) if actual_mode == "baseline" else None

        try:
            if actual_mode == "baseline":
                result = run_baseline(sample, thread_llm)
            elif actual_mode == "kg":
                if not use_kg:
                    if thread_llm is None:
                        thread_llm = get_llm(model)
                    result = run_baseline(sample, thread_llm)
                else:
                    result = run_kg_augmented(sample, kg_type, model=model)
            elif actual_mode == "expert_panel":
                result = run_expert_panel_mode(sample, num_experts, model=model, benchmark=benchmark, use_bayesian=use_bayesian, use_tom=use_tom, use_user_tom=use_user_tom, use_reconciliation=use_reconciliation)
            elif actual_mode == "expert_debate":
                result = run_expert_debate_mode(sample, model=model, benchmark=benchmark)
            elif actual_mode == "full":
                if use_kg:
                    result = run_full_pipeline(sample, kg_type, num_experts, model=model, use_bayesian=use_bayesian, use_tom=use_tom, use_user_tom=use_user_tom, use_reconciliation=use_reconciliation)
                else:
                    result = run_expert_panel_mode(sample, num_experts, model=model, benchmark=benchmark, use_bayesian=use_bayesian, use_tom=use_tom, use_user_tom=use_user_tom, use_reconciliation=use_reconciliation)
                    result.mode = "full"
            else:
                raise ValueError(f"Unknown mode: {actual_mode}")

            # Update progress
            with progress_lock:
                completed[0] += 1
                if result.is_correct:
                    correct[0] += 1
                current_acc = correct[0] / completed[0] * 100

            if verbose:
                status = "✓" if result.is_correct else "✗"
                safe_print(f"[{completed[0]}/{total}] Sample {sample.id}: {result.prediction} vs {result.ground_truth} {status} | Acc: {current_acc:.1f}% | {result.latency_ms:.0f}ms")

            return result

        except Exception as e:
            with progress_lock:
                completed[0] += 1

            safe_print(f"[{completed[0]}/{total}] Sample {sample.id}: ERROR - {e}")
            return PredictionResult(
                sample_id=sample.id,
                question=sample.question,
                ground_truth=sample.ground_truth,
                prediction="ERROR",
                is_correct=False,
                mode=mode,
            )

    # Run predictions in parallel
    predictions = [None] * len(samples)
    print(f"\nStarting parallel processing with {num_workers} workers...")

    with ThreadPoolExecutor(max_workers=num_workers) as executor:
        future_to_idx = {
            executor.submit(process_sample, i, sample): i
            for i, sample in enumerate(samples)
        }

        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            try:
                predictions[idx] = future.result()
            except Exception as e:
                safe_print(f"[ERROR] Sample {idx} failed: {e}")
                predictions[idx] = PredictionResult(
                    sample_id=samples[idx].id,
                    question=samples[idx].question,
                    ground_truth=samples[idx].ground_truth,
                    prediction="ERROR",
                    is_correct=False,
                    mode=mode,
                )

    # Filter out None values (shouldn't happen, but just in case)
    predictions = [p for p in predictions if p is not None]

    # Calculate metrics
    n_correct = sum(1 for p in predictions if p is not None and p.is_correct)
    accuracy = n_correct / len(predictions) if predictions else 0.0
    avg_latency = sum(p.latency_ms for p in predictions) / len(predictions) if predictions else 0.0

    # Calculate calibration metrics (ECE) if Bayesian aggregation was used
    ece = 0.0
    mce = 0.0
    brier_score = 0.0
    calibration_data = {}

    bayesian_predictions = [p for p in predictions if p.bayesian_used and p.confidence > 0]
    if bayesian_predictions:
        confidences = [p.confidence for p in bayesian_predictions]
        preds = [p.prediction for p in bayesian_predictions]
        truths = [p.ground_truth for p in bayesian_predictions]

        calibration_result = compute_ece(confidences, preds, truths)
        ece = calibration_result.ece
        mce = calibration_result.mce
        brier_score = calibration_result.brier_score
        calibration_data = generate_reliability_diagram_data(calibration_result)
        print(f"\n[Calibration] ECE={ece:.4f}, MCE={mce:.4f}, Brier={brier_score:.4f} (n={len(bayesian_predictions)})")

    result = BenchmarkResult(
        benchmark=benchmark,
        mode=mode if mode != "auto" else f"auto->{actual_mode}",
        n_samples=len(samples),
        n_correct=n_correct,
        accuracy=accuracy,
        avg_latency_ms=avg_latency,
        predictions=predictions,
        timestamp=datetime.now().isoformat(),
        config={
            "num_experts": num_experts,
            "kg_type": kg_type,
            "use_kg": use_kg,
            "kg_default": config["use_kg"],
            "use_bayesian": use_bayesian,
        },
        ece=ece,
        mce=mce,
        brier_score=brier_score,
        calibration_data=calibration_data,
    )

    # Print summary
    print(f"\n{'='*60}")
    print(f"RESULTS: {benchmark.upper()} ({mode})")
    print(f"{'='*60}")
    print(f"Accuracy: {n_correct}/{len(samples)} = {accuracy*100:.1f}%")
    if ece > 0:
        print(f"ECE (↓): {ece:.4f}")
    print(f"Avg Latency: {avg_latency:.0f}ms")

    return result


def save_results(results: list[BenchmarkResult], output_dir: Path):
    """Save benchmark results to JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)

    for result in results:
        filename = f"{result.benchmark}_{result.mode}_{result.timestamp.replace(':', '-')}.json"
        filepath = output_dir / filename

        # Convert to dict
        result_dict = asdict(result)

        with open(filepath, 'w') as f:
            json.dump(result_dict, f, indent=2, default=str)

        print(f"Saved: {filepath}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Run medical benchmarks with CURA pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Text Benchmarks (included in 'all'):
  medmcqa  : KG enabled by default (helps +20%)
  medqa    : KG enabled by default (helps in full pipeline)
  mmlu     : KG disabled by default (hurts -10%)
  nejm     : KG disabled by default (hurts -30%)

Vision Benchmarks (use 'all_vision' to run, not official eval):
  fairvlmed: Glaucoma detection from fundus images
  iu_xray  : Chest X-ray findings matching (simplified from report generation)
  mimic_cxr: MIMIC chest X-ray findings matching (simplified from report generation)

Examples:
  python benchmark/run_benchmark.py --benchmark all --mode auto --n_samples 10
  python benchmark/run_benchmark.py --benchmark mmlu --mode full --force-kg
  python benchmark/run_benchmark.py --benchmark medmcqa --mode kg --n_samples 50
  python benchmark/run_benchmark.py --benchmark all_vision --mode baseline --n_samples 20
        """
    )
    parser.add_argument("--benchmark", type=str, default="medmcqa",
                       choices=["medqa", "medmcqa", "mmlu", "nejm", "qa4mre",
                                "fairvlmed", "iu_xray", "mimic_cxr", "vqa_rad",
                                "all", "all_text", "all_vision"],
                       help="Benchmark to run")
    parser.add_argument("--mode", type=str, default="baseline",
                       choices=["baseline", "kg", "expert_panel", "expert_debate", "full", "auto"],
                       help="Pipeline mode (expert_debate: two experts debate until consensus)")
    parser.add_argument("--n_samples", type=int, default=10,
                       help="Number of samples to evaluate")
    parser.add_argument("--num_experts", type=int, default=2,
                       help="Number of experts for panel modes")
    parser.add_argument("--output_dir", type=str, default="benchmark/results",
                       help="Output directory for results")
    parser.add_argument("--quiet", action="store_true",
                       help="Reduce output verbosity")
    parser.add_argument("--force-kg", action="store_true",
                       help="Force enable KG even if disabled by default")
    parser.add_argument("--no-kg", action="store_true",
                       help="Force disable KG even if enabled by default")
    parser.add_argument("--model", type=str, default=None,
                       help="LLM model (default: azure-gpt-4.1). Examples: gpt-4o, claude-sonnet-4-5, claude-opus-4-5")
    parser.add_argument("--num_workers", type=int, default=10,
                       help="Number of parallel workers (default: 10)")
    parser.add_argument("--bayesian", action="store_true",
                       help="Enable Bayesian belief aggregation for expert panel (calibrated uncertainty)")
    parser.add_argument("--monte-carlo", action="store_true",
                       help="Enable Monte Carlo path exploration for KG (stochastic path finding)")
    parser.add_argument("--tom", action="store_true",
                       help="Enable Theory of Mind: inter-agent perspective modeling in expert panel")
    parser.add_argument("--no-tom", action="store_true",
                       help="Force disable Theory of Mind even if enabled in config")
    parser.add_argument("--user-tom", action="store_true",
                       help="Enable User-Directed Theory of Mind: infer user mental state before expert panel")
    parser.add_argument("--reconciliation", action="store_true",
                       help="Enable Tier 2 perspective reconciliation: reconcile disagreeing experts after Bayesian aggregation")
    parser.add_argument("--eval_selective", action="store_true",
                       help="Run selective prediction analysis on Bayesian predictions (coverage-accuracy tradeoff)")
    parser.add_argument("--selective_threshold", type=float, default=0.5,
                       help="Confidence threshold for selective prediction (default: 0.5)")
    parser.add_argument("--eval_conformal", action="store_true",
                       help="Run split conformal prediction evaluation (implies --bayesian)")
    parser.add_argument("--conformal_alpha", type=float, default=0.10,
                       help="Conformal miscoverage rate alpha (default: 0.10)")
    parser.add_argument("--conformal_seed", type=int, default=42,
                       help="Random seed for conformal calibration/test split (default: 42)")

    args = parser.parse_args()

    # Determine force_kg value
    force_kg = None
    if args.force_kg:
        force_kg = True
    elif args.no_kg:
        force_kg = False

    # Handle Monte Carlo path finding flag
    if args.monte_carlo:
        os.environ["MC_PATH_FINDING_ENABLED"] = "true"
        print("[Config] Monte Carlo path exploration enabled")

    # Handle Bayesian aggregation flag
    use_bayesian = args.bayesian or BAYESIAN_AGGREGATION_ENABLED
    if use_bayesian:
        print("[Config] Bayesian belief aggregation enabled")

    # Handle Theory of Mind flag
    use_tom = None  # None = use global config default
    if args.tom:
        use_tom = True
        print("[Config] Theory of Mind enabled")
    elif args.no_tom:
        use_tom = False
        print("[Config] Theory of Mind disabled")

    # Handle User-Directed ToM flag
    use_user_tom = args.user_tom
    if use_user_tom:
        print("[Config] User-Directed Theory of Mind enabled")

    # Handle Reconciliation flag
    use_reconciliation = args.reconciliation
    if use_reconciliation:
        # Reconciliation requires Bayesian aggregation
        if not use_bayesian:
            use_bayesian = True
            print("[Config] Bayesian aggregation auto-enabled (required by reconciliation)")
        print("[Config] Tier 2 perspective reconciliation enabled")

    # Handle selective prediction flag
    if args.eval_selective:
        if not use_bayesian:
            use_bayesian = True
            print("[Config] Bayesian aggregation auto-enabled (required by selective prediction)")
        print(f"[Config] Selective prediction evaluation enabled (threshold={args.selective_threshold})")

    # Handle conformal prediction flag
    if args.eval_conformal:
        if not use_bayesian:
            use_bayesian = True
            print("[Config] Bayesian aggregation auto-enabled (required by conformal prediction)")
        print(f"[Config] Conformal prediction evaluation enabled (alpha={args.conformal_alpha}, seed={args.conformal_seed})")

    results = []

    # Define benchmark groups
    text_benchmarks = ["medmcqa", "medqa", "mmlu", "nejm", "qa4mre"]
    vision_benchmarks = ["fairvlmed", "iu_xray", "mimic_cxr", "vqa_rad"]

    if args.benchmark == "all":
        benchmarks = text_benchmarks  # Vision benchmarks excluded by default
    elif args.benchmark == "all_text":
        benchmarks = text_benchmarks
    elif args.benchmark == "all_vision":
        benchmarks = vision_benchmarks
    else:
        benchmarks = [args.benchmark]

    for benchmark in benchmarks:
        try:
            result = run_benchmark(
                benchmark=benchmark,
                mode=args.mode,
                n_samples=args.n_samples,
                num_experts=args.num_experts,
                verbose=not args.quiet,
                force_kg=force_kg,
                model=args.model,
                num_workers=args.num_workers,
                use_bayesian=use_bayesian,
                use_tom=use_tom,
                use_user_tom=use_user_tom,
                use_reconciliation=use_reconciliation,
            )
            results.append(result)
        except Exception as e:
            print(f"[ERROR] {benchmark}: {e}")

    # Save results
    if results:
        save_results(results, Path(args.output_dir))

    # Print final summary
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"{'Benchmark':12} {'Mode':12} {'Accuracy':>10} {'ECE↓':>8}")
    print(f"{'-'*60}")
    for r in results:
        ece_str = f"{r.ece:.4f}" if r.ece > 0 else "N/A"
        print(f"{r.benchmark:12} {r.mode:12} {r.accuracy*100:>9.1f}% {ece_str:>8}")

    # =========================================================================
    # Post-processing: Selective Prediction & Conformal Coverage
    # =========================================================================

    for r in results:
        bayesian_preds = [p for p in r.predictions if p.bayesian_used and p.confidence > 0]
        if not bayesian_preds:
            if args.eval_selective or args.eval_conformal:
                print(f"\n[WARN] {r.benchmark}: No Bayesian predictions available for selective/conformal evaluation.")
            continue

        sel_output_dir = Path("experiments") / "selective_prediction" / r.benchmark
        sel_output_dir.mkdir(parents=True, exist_ok=True)

        # --- Selective prediction ---
        if args.eval_selective:
            confidences = [p.confidence for p in bayesian_preds]
            predictions_list = [p.prediction for p in bayesian_preds]
            truths_list = [p.ground_truth for p in bayesian_preds]

            sel_result = compute_selective_metrics(
                confidences, predictions_list, truths_list,
                threshold=args.selective_threshold,
            )
            rc_curve = risk_coverage_curve(confidences, predictions_list, truths_list)

            print(f"\n{'='*60}")
            print(f"SELECTIVE PREDICTION: {r.benchmark.upper()}")
            print(f"{'='*60}")
            print(f"  Threshold:          {sel_result.threshold:.3f}")
            print(f"  Coverage:           {sel_result.coverage:.3f} ({sel_result.n_answered}/{sel_result.n_total})")
            print(f"  Selective Accuracy: {sel_result.selective_accuracy:.4f}")
            print(f"  Selective Risk:     {sel_result.selective_risk:.4f}")
            print(f"  AUROC:              {sel_result.auroc:.4f}")
            print(f"  Risk-Coverage AUC:  {sel_result.risk_coverage_auc:.4f}")
            print(f"  ECE (answered):     {sel_result.ece_answered:.4f}")
            print(f"  Brier (answered):   {sel_result.brier_answered:.4f}")

            sel_json = {
                "benchmark": r.benchmark,
                "mode": r.mode,
                "overall_accuracy": r.accuracy,
                "selective": {
                    "threshold": sel_result.threshold,
                    "n_total": sel_result.n_total,
                    "n_answered": sel_result.n_answered,
                    "n_abstained": sel_result.n_abstained,
                    "coverage": sel_result.coverage,
                    "selective_accuracy": sel_result.selective_accuracy,
                    "selective_risk": sel_result.selective_risk,
                    "auroc": sel_result.auroc,
                    "risk_coverage_auc": sel_result.risk_coverage_auc,
                    "ece_answered": sel_result.ece_answered,
                    "brier_answered": sel_result.brier_answered,
                },
                "risk_coverage_curve": rc_curve,
            }
            sel_filepath = sel_output_dir / f"selective_{r.benchmark}_{r.mode}.json"
            with open(sel_filepath, "w") as f:
                json.dump(sel_json, f, indent=2, default=str)
            print(f"  Saved: {sel_filepath}")

        # --- Conformal prediction ---
        if args.eval_conformal:
            posterior_list = [p.posterior_probabilities for p in bayesian_preds]
            predictions_list = [p.prediction for p in bayesian_preds]
            truths_list = [p.ground_truth for p in bayesian_preds]

            conformal_results = run_conformal_evaluation(
                posterior_probs=posterior_list,
                ground_truths=truths_list,
                predictions=predictions_list,
                alphas=[0.05, args.conformal_alpha, 0.20],
                cal_fraction=0.5,
                seed=args.conformal_seed,
            )

            print(f"\n{'='*60}")
            print(f"CONFORMAL PREDICTION: {r.benchmark.upper()}")
            print(f"{'='*60}")
            print(f"  Seed: {conformal_results['seed']}  |  n_cal: {conformal_results['n_cal']}  |  n_test: {conformal_results['n_test']}")
            for alpha_val, alpha_data in conformal_results["per_alpha"].items():
                test_data = alpha_data["test"]
                cal_data = alpha_data["calibration"]
                print(f"  alpha={alpha_val:.2f}: q_hat={cal_data['q_hat']:.4f}  "
                      f"coverage={test_data['empirical_coverage']:.3f} (target>={1-alpha_val:.2f})  "
                      f"avg_set_size={test_data['avg_set_size']:.2f}  "
                      f"dist={test_data['set_size_distribution']}")

            conf_filepath = sel_output_dir / f"conformal_{r.benchmark}_{r.mode}.json"
            with open(conf_filepath, "w") as f:
                json.dump(conformal_results, f, indent=2, default=str)
            print(f"  Saved: {conf_filepath}")


if __name__ == "__main__":
    main()
