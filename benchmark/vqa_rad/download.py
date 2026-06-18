#!/usr/bin/env python3
"""
Download VQA-RAD Dataset.

VQA-RAD is a radiology visual question answering dataset containing
3,515 QA pairs on 315 radiology images (CT, MRI, X-ray).

Reference:
- Lau et al., "A Dataset of Clinically Generated Visual Questions and Answers
  about Radiology Images", Scientific Data, 2018.

Data source:
- https://osf.io/89kps/ (Original)
- https://huggingface.co/datasets/flaviagiammarino/vqa-rad (Hugging Face)
"""

import os
import json
from pathlib import Path

DATA_DIR = Path(__file__).parent


def download_vqa_rad():
    """Download VQA-RAD dataset from Hugging Face."""
    try:
        from datasets import load_dataset

        print("Downloading VQA-RAD from Hugging Face...")
        dataset = load_dataset("flaviagiammarino/vqa-rad")

        # Save to local directory
        test_data = dataset["test"]

        # Create images directory
        images_dir = DATA_DIR / "images"
        images_dir.mkdir(exist_ok=True)

        # Process and save
        samples = []
        for idx, item in enumerate(test_data):
            # Save image
            image = item["image"]
            image_path = images_dir / f"vqa_rad_{idx}.png"
            image.save(image_path)

            samples.append({
                "id": str(idx),
                "question": item["question"],
                "answer": item["answer"],
                "image_path": str(image_path),
                "question_type": item.get("question_type", ""),
                "answer_type": item.get("answer_type", ""),
            })

        # Save metadata
        with open(DATA_DIR / "test.json", "w") as f:
            json.dump(samples, f, indent=2)

        print(f"Downloaded {len(samples)} test samples to {DATA_DIR}")
        return True

    except ImportError:
        print("Please install datasets: pip install datasets")
        return False
    except Exception as e:
        print(f"Download failed: {e}")
        return False


def check_data_exists():
    """Check if VQA-RAD data exists locally."""
    test_file = DATA_DIR / "test.json"
    images_dir = DATA_DIR / "images"
    return test_file.exists() and images_dir.exists()


if __name__ == "__main__":
    if check_data_exists():
        print("VQA-RAD data already exists.")
    else:
        download_vqa_rad()
