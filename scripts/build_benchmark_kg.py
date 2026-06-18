#!/usr/bin/env python3
"""
Build Knowledge Graph from Benchmark Data (LLM4KG).

This script implements the "LLM → KG" component of the Co-Evolutionary LLM-KG
Synergy framework from the paper. It uses LLM to extract knowledge
triples from medical benchmark questions.

Pipeline:
    1. Load benchmark questions (MedQA, MedMCQA, MMLU, etc.)
    2. Extract biomedical entities from each question using LLM
    3. Extract relations between entity pairs using Chain-of-Thought prompting
    4. Generate and deduplicate knowledge triples
    5. Save triples.txt and metadata.json

Based on DALK (EMNLP 2024 Findings) methodology for LLM-based KG construction.

Usage:
    # Build KG from MedQA training data (first 1000 examples)
    python scripts/build_benchmark_kg.py --benchmark medqa --limit 1000

    # Build KG from all text benchmarks
    python scripts/build_benchmark_kg.py --benchmark all --limit 10000

    # Dry run to see what would be processed
    python scripts/build_benchmark_kg.py --benchmark medqa --limit 100 --dry-run

Output:
    data/kg/{benchmark}_kg/
    ├── triples.txt           # Tab-separated triples (head, relation, tail)
    ├── metadata.json         # Build statistics and sample data
    └── entity_embeddings.pkl # Generated after running regenerate_embeddings.py

Author: Anonymous
"""

import os
import sys
import json
import argparse
import asyncio
from pathlib import Path
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import Optional, Iterator
from collections import defaultdict

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from tqdm import tqdm
from langchain_core.messages import HumanMessage, SystemMessage

from cura.llm import get_llm


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class Triple:
    """A knowledge graph triple (head, relation, tail)."""
    head: str
    relation: str
    tail: str
    source_question_id: str = ""
    confidence: float = 1.0

    def to_tsv(self) -> str:
        """Convert to tab-separated format for triples.txt."""
        return f"{self.head}\t{self.relation}\t{self.tail}"

    def __hash__(self):
        """Hash for deduplication."""
        return hash((self.head.lower(), self.relation.lower(), self.tail.lower()))

    def __eq__(self, other):
        """Equality for deduplication."""
        if not isinstance(other, Triple):
            return False
        return (
            self.head.lower() == other.head.lower() and
            self.relation.lower() == other.relation.lower() and
            self.tail.lower() == other.tail.lower()
        )


@dataclass
class ExtractedEntity:
    """An entity extracted from text."""
    name: str
    entity_type: str = "Unknown"


@dataclass
class KGBuildResult:
    """Result of KG building process."""
    benchmark: str
    examples_processed: int
    total_triples: int
    unique_triples: int
    total_entities: int
    build_time_seconds: float
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    errors: list[str] = field(default_factory=list)


# =============================================================================
# Prompts for Entity and Relation Extraction
# =============================================================================

ENTITY_EXTRACTION_PROMPT = """Extract all biomedical entities from the following medical question and answer choices.

Question: {question}
Choices: {choices}

Instructions:
1. Extract diseases, symptoms, drugs, genes, anatomical structures, procedures, lab tests, and other medical concepts
2. Include entities from both the question stem and answer choices
3. Be comprehensive but precise - only extract actual medical/biomedical entities
4. Output each entity on a new line with format: entity_name | entity_type

Example output:
Hypertension | Disease
Metformin | Drug
Serum creatinine | Lab Test

Extracted entities:"""


RELATION_EXTRACTION_PROMPT = """Given the medical context and two entities, determine the relationship between them.

Medical Context:
{context}

Entity 1: {entity1} (Type: {type1})
Entity 2: {entity2} (Type: {type2})

Common medical relationships:
- causes, caused_by
- treats, treated_by
- symptom_of, has_symptom
- indicates, indicated_by
- associated_with
- contraindicated_for
- diagnoses, diagnosed_by
- produces, produced_by
- inhibits, inhibited_by
- located_in, contains
- type_of, subtype_of
- used_for, requires
- increases, decreases
- mechanism_of

Instructions:
1. Analyze the medical context to understand how these entities relate
2. Think step by step about the relationship
3. Choose the most specific and accurate relationship
4. If no clear relationship exists, output "no_relation"

Let's think step by step:"""


RELATION_FINAL_PROMPT = """Based on your analysis, provide ONLY the relationship predicate.

Analysis: {reasoning}

Relationship between "{entity1}" and "{entity2}" (output only the predicate, e.g., "treats", "causes", "symptom_of"):"""


# =============================================================================
# Benchmark Data Loaders
# =============================================================================

def load_medqa_data(limit: int = None) -> Iterator[dict]:
    """
    Load MedQA USMLE-style questions from HuggingFace.

    Dataset structure (openlifescienceai/medqa):
        - item['data']['Question']: question text
        - item['data']['Options']: dict with A, B, C, D options
        - item['data']['Correct Option']: correct answer letter

    Returns iterator of dicts with 'id', 'question', 'choices', 'answer' keys.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets")

    print("Loading MedQA dataset from HuggingFace...")
    dataset = load_dataset("openlifescienceai/medqa", split="train")

    count = 0
    for i, item in enumerate(dataset):
        if limit and count >= limit:
            break

        # Extract from nested 'data' field (openlifescienceai/medqa format)
        data = item.get("data", {})
        if isinstance(data, dict):
            question = data.get("Question", "")
            choices = data.get("Options", {})
            answer = data.get("Correct Option", "")
        else:
            # Fallback for other formats
            question = item.get("question", item.get("sent1", ""))
            if "options" in item:
                choices = item["options"]
            elif "ending0" in item:
                choices = {
                    "A": item.get("ending0", ""),
                    "B": item.get("ending1", ""),
                    "C": item.get("ending2", ""),
                    "D": item.get("ending3", ""),
                }
            else:
                choices = {}
            answer = item.get("answer_idx", item.get("label", ""))

        # Skip empty questions
        if not question:
            continue

        yield {
            "id": f"medqa_{i}",
            "question": question,
            "choices": choices,
            "answer": answer,
        }
        count += 1


def load_medmcqa_data(limit: int = None) -> Iterator[dict]:
    """
    Load MedMCQA (AIIMS/AIIPG) questions from HuggingFace.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets")

    print("Loading MedMCQA dataset from HuggingFace...")
    dataset = load_dataset("openlifescienceai/medmcqa", split="train")

    count = 0
    for i, item in enumerate(dataset):
        if limit and count >= limit:
            break

        question = item.get("question", "")
        choices = {
            "A": item.get("opa", ""),
            "B": item.get("opb", ""),
            "C": item.get("opc", ""),
            "D": item.get("opd", ""),
        }

        yield {
            "id": f"medmcqa_{i}",
            "question": question,
            "choices": choices,
            "answer": item.get("cop", ""),
        }
        count += 1


def load_mmlu_medical_data(limit: int = None) -> Iterator[dict]:
    """
    Load MMLU medical subjects from HuggingFace.

    Includes: anatomy, clinical_knowledge, medical_genetics,
              professional_medicine, college_biology, college_medicine
    """
    try:
        from datasets import load_dataset
    except ImportError:
        raise ImportError("Please install datasets: pip install datasets")

    medical_subjects = [
        "anatomy",
        "clinical_knowledge",
        "medical_genetics",
        "professional_medicine",
        "college_biology",
        "college_medicine",
    ]

    print("Loading MMLU medical subjects from HuggingFace...")

    count = 0
    for subject in medical_subjects:
        if limit and count >= limit:
            break

        try:
            dataset = load_dataset("cais/mmlu", subject, split="test")
        except Exception as e:
            print(f"  Warning: Could not load {subject}: {e}")
            continue

        for i, item in enumerate(dataset):
            if limit and count >= limit:
                break

            question = item.get("question", "")
            choices_list = item.get("choices", [])
            choices = {
                chr(65 + j): c for j, c in enumerate(choices_list)
            }

            yield {
                "id": f"mmlu_{subject}_{i}",
                "question": question,
                "choices": choices,
                "answer": chr(65 + item.get("answer", 0)),
                "subject": subject,
            }
            count += 1


def get_benchmark_loader(benchmark: str):
    """Get the appropriate data loader for a benchmark."""
    loaders = {
        "medqa": load_medqa_data,
        "medmcqa": load_medmcqa_data,
        "mmlu": load_mmlu_medical_data,
    }

    if benchmark not in loaders:
        raise ValueError(f"Unknown benchmark: {benchmark}. Available: {list(loaders.keys())}")

    return loaders[benchmark]


# =============================================================================
# LLM-based Entity Extraction
# =============================================================================

class EntityExtractor:
    """
    Extract biomedical entities from medical questions using LLM.

    This is the first stage of the LLM4KG pipeline - identifying what
    entities exist in the text before extracting relationships.
    """

    def __init__(self, model: str = None):
        """
        Initialize the entity extractor.

        Args:
            model: LLM model to use (default: from CURA_LLM env var)
        """
        model = model or os.getenv("CURA_LLM", "azure-gpt-4.1")
        self.llm = get_llm(model=model, temperature=0.0)

    def extract(self, question: str, choices: dict) -> list[ExtractedEntity]:
        """
        Extract entities from a question and its choices.

        Args:
            question: The medical question text
            choices: Dict of choice letter -> choice text

        Returns:
            List of extracted entities
        """
        # Format choices for prompt
        choices_str = "\n".join([f"{k}: {v}" for k, v in choices.items()])

        prompt = ENTITY_EXTRACTION_PROMPT.format(
            question=question,
            choices=choices_str,
        )

        messages = [
            SystemMessage(content="You are a biomedical entity extraction expert."),
            HumanMessage(content=prompt),
        ]

        try:
            response = self.llm.invoke(messages)
            return self._parse_entities(response.content)
        except Exception as e:
            print(f"    Entity extraction error: {e}")
            return []

    def _parse_entities(self, response: str) -> list[ExtractedEntity]:
        """Parse LLM response into entity list."""
        entities = []

        for line in response.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            # Parse "entity_name | entity_type" format
            if "|" in line:
                parts = line.split("|")
                name = parts[0].strip()
                entity_type = parts[1].strip() if len(parts) > 1 else "Unknown"
            else:
                # Handle numbered list format (1. entity)
                import re
                match = re.match(r"^\d+\.\s*(.+)$", line)
                if match:
                    name = match.group(1).strip()
                else:
                    name = line
                entity_type = "Unknown"

            if name and len(name) > 1:
                entities.append(ExtractedEntity(name=name, entity_type=entity_type))

        return entities


# =============================================================================
# LLM-based Relation Extraction
# =============================================================================

class RelationExtractor:
    """
    Extract relations between entity pairs using Chain-of-Thought prompting.

    This is the core of the LLM4KG pipeline - using LLM reasoning to
    determine how medical entities are related to each other.
    """

    def __init__(self, model: str = None):
        """
        Initialize the relation extractor.

        Args:
            model: LLM model to use
        """
        model = model or os.getenv("CURA_LLM", "azure-gpt-4.1")
        self.llm = get_llm(model=model, temperature=0.3)

    def extract(
        self,
        entity1: ExtractedEntity,
        entity2: ExtractedEntity,
        context: str,
    ) -> Optional[str]:
        """
        Extract the relationship between two entities.

        Uses Chain-of-Thought prompting:
        1. First prompt asks LLM to reason about the relationship
        2. Second prompt extracts just the relationship predicate

        Args:
            entity1: First entity
            entity2: Second entity
            context: Medical context (question + choices)

        Returns:
            Relationship predicate string, or None if no relation
        """
        # Step 1: Chain-of-thought reasoning
        cot_prompt = RELATION_EXTRACTION_PROMPT.format(
            context=context,
            entity1=entity1.name,
            type1=entity1.entity_type,
            entity2=entity2.name,
            type2=entity2.entity_type,
        )

        messages = [
            SystemMessage(content="You are a medical knowledge graph expert."),
            HumanMessage(content=cot_prompt),
        ]

        try:
            cot_response = self.llm.invoke(messages)
            reasoning = cot_response.content
        except Exception as e:
            print(f"    CoT reasoning error: {e}")
            return None

        # Step 2: Extract final relation
        final_prompt = RELATION_FINAL_PROMPT.format(
            reasoning=reasoning,
            entity1=entity1.name,
            entity2=entity2.name,
        )

        messages.append(HumanMessage(content=final_prompt))

        try:
            final_response = self.llm.invoke(messages)
            relation = self._clean_relation(final_response.content)

            if relation and relation.lower() != "no_relation":
                return relation
            return None

        except Exception as e:
            print(f"    Relation extraction error: {e}")
            return None

    def _clean_relation(self, response: str) -> str:
        """Clean and normalize the relation predicate."""
        # Take first line, remove quotes and extra whitespace
        relation = response.strip().split("\n")[0]
        relation = relation.strip('"\'').strip()

        # Replace spaces with underscores for consistency
        relation = relation.replace(" ", "_").lower()

        # Remove any trailing punctuation
        relation = relation.rstrip(".,;:")

        return relation


# =============================================================================
# Knowledge Graph Builder
# =============================================================================

class KGBuilder:
    """
    Build Knowledge Graph from benchmark data using LLM.

    Orchestrates the full LLM4KG pipeline:
    1. Load benchmark questions
    2. Extract entities from each question
    3. Extract relations between entity pairs
    4. Deduplicate and save triples
    """

    def __init__(
        self,
        model: str = None,
        max_entities_per_question: int = 10,
        max_pairs_per_question: int = 15,
    ):
        """
        Initialize the KG builder.

        Args:
            model: LLM model to use
            max_entities_per_question: Max entities to extract per question
            max_pairs_per_question: Max entity pairs to process per question
        """
        self.entity_extractor = EntityExtractor(model=model)
        self.relation_extractor = RelationExtractor(model=model)
        self.max_entities = max_entities_per_question
        self.max_pairs = max_pairs_per_question

        # Statistics
        self.stats = defaultdict(int)

    def build_from_benchmark(
        self,
        benchmark: str,
        limit: int = None,
        output_dir: str = None,
        dry_run: bool = False,
    ) -> KGBuildResult:
        """
        Build KG from a benchmark dataset.

        Args:
            benchmark: Benchmark name (medqa, medmcqa, mmlu)
            limit: Max number of examples to process
            output_dir: Output directory (default: data/kg/{benchmark}_kg)
            dry_run: If True, only show what would be done

        Returns:
            KGBuildResult with statistics
        """
        import time
        start_time = time.time()

        # Setup output directory
        if output_dir is None:
            output_dir = Path(__file__).parent.parent / "data" / "kg" / f"{benchmark}_kg"
        else:
            output_dir = Path(output_dir)

        print(f"\n{'='*60}")
        print(f"Building Knowledge Graph from {benchmark.upper()}")
        print(f"{'='*60}")
        print(f"Output directory: {output_dir}")
        print(f"Limit: {limit or 'all'}")
        print(f"Dry run: {dry_run}")

        if dry_run:
            print("\n[DRY RUN] Would process examples and save to output directory")
            return KGBuildResult(
                benchmark=benchmark,
                examples_processed=0,
                total_triples=0,
                unique_triples=0,
                total_entities=0,
                build_time_seconds=0,
            )

        # Create output directory
        output_dir.mkdir(parents=True, exist_ok=True)

        # Load data
        loader = get_benchmark_loader(benchmark)
        data = list(loader(limit=limit))
        print(f"Loaded {len(data)} examples")

        # Process examples
        all_triples: set[Triple] = set()
        all_entities: set[str] = set()
        errors: list[str] = []

        for item in tqdm(data, desc="Processing examples"):
            try:
                triples = self._process_example(item)
                for t in triples:
                    all_triples.add(t)
                    all_entities.add(t.head)
                    all_entities.add(t.tail)
            except Exception as e:
                error_msg = f"Error processing {item['id']}: {e}"
                errors.append(error_msg)
                if len(errors) <= 5:
                    print(f"\n  {error_msg}")

        # Save results
        self._save_triples(all_triples, output_dir)
        self._save_metadata(
            benchmark=benchmark,
            examples_processed=len(data),
            triples=all_triples,
            entities=all_entities,
            output_dir=output_dir,
        )

        build_time = time.time() - start_time

        result = KGBuildResult(
            benchmark=benchmark,
            examples_processed=len(data),
            total_triples=self.stats["total_triples"],
            unique_triples=len(all_triples),
            total_entities=len(all_entities),
            build_time_seconds=build_time,
            errors=errors[:10],  # Keep first 10 errors
        )

        # Print summary
        print(f"\n{'='*60}")
        print("BUILD COMPLETE")
        print(f"{'='*60}")
        print(f"Examples processed: {result.examples_processed}")
        print(f"Total triples extracted: {result.total_triples}")
        print(f"Unique triples: {result.unique_triples}")
        print(f"Unique entities: {result.total_entities}")
        print(f"Build time: {result.build_time_seconds:.1f}s")
        print(f"Errors: {len(errors)}")
        print(f"\nOutput saved to: {output_dir}")

        return result

    def _process_example(self, item: dict) -> list[Triple]:
        """
        Process a single example to extract triples.

        Args:
            item: Dict with 'id', 'question', 'choices' keys

        Returns:
            List of extracted triples
        """
        question = item["question"]
        choices = item.get("choices", {})
        question_id = item["id"]

        # Build full context
        choices_str = "\n".join([f"{k}: {v}" for k, v in choices.items()])
        context = f"Question: {question}\nChoices:\n{choices_str}"

        # Step 1: Extract entities
        entities = self.entity_extractor.extract(question, choices)
        entities = entities[:self.max_entities]  # Limit entities

        if len(entities) < 2:
            return []  # Need at least 2 entities for relations

        # Step 2: Extract relations between entity pairs
        triples = []
        pair_count = 0

        for i, e1 in enumerate(entities):
            for j, e2 in enumerate(entities):
                if i >= j:  # Skip self-pairs and duplicates
                    continue
                if pair_count >= self.max_pairs:
                    break

                relation = self.relation_extractor.extract(e1, e2, context)

                if relation:
                    triple = Triple(
                        head=e1.name,
                        relation=relation,
                        tail=e2.name,
                        source_question_id=question_id,
                    )
                    triples.append(triple)
                    self.stats["total_triples"] += 1

                pair_count += 1

            if pair_count >= self.max_pairs:
                break

        return triples

    def _save_triples(self, triples: set[Triple], output_dir: Path) -> None:
        """Save triples to triples.txt file."""
        triples_path = output_dir / "triples.txt"

        # Sort for consistent ordering
        sorted_triples = sorted(triples, key=lambda t: (t.head.lower(), t.relation, t.tail.lower()))

        with open(triples_path, "w", encoding="utf-8") as f:
            for triple in sorted_triples:
                f.write(triple.to_tsv() + "\n")

        print(f"Saved {len(sorted_triples)} triples to {triples_path}")

    def _save_metadata(
        self,
        benchmark: str,
        examples_processed: int,
        triples: set[Triple],
        entities: set[str],
        output_dir: Path,
    ) -> None:
        """Save build metadata to metadata.json."""
        metadata_path = output_dir / "metadata.json"

        # Get sample triples and entities
        sorted_triples = sorted(triples, key=lambda t: t.head.lower())
        sorted_entities = sorted(entities, key=str.lower)

        metadata = {
            "benchmark": benchmark,
            "examples_processed": examples_processed,
            "total_triples": len(triples),
            "total_entities": len(entities),
            "build_timestamp": datetime.now().isoformat(),
            "sample_triples": [
                [t.head, t.relation, t.tail] for t in sorted_triples[:10]
            ],
            "sample_entities": sorted_entities[:20],
        }

        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)

        print(f"Saved metadata to {metadata_path}")


# =============================================================================
# Main Entry Point
# =============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Build Knowledge Graph from medical benchmark data using LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This script implements the LLM → KG component of the Co-Evolutionary LLM-KG
Synergy framework. It extracts knowledge triples from medical questions using:

1. Entity Extraction: LLM identifies biomedical entities in questions
2. Relation Extraction: Chain-of-Thought prompting determines relationships
3. Triple Generation: Creates (head, relation, tail) knowledge triples

Examples:
    # Build KG from first 1000 MedQA questions
    python scripts/build_benchmark_kg.py --benchmark medqa --limit 1000

    # Build from MedMCQA with custom output directory
    python scripts/build_benchmark_kg.py --benchmark medmcqa --limit 5000 \\
        --output-dir data/kg/medmcqa_kg_v2

    # Process all benchmarks
    python scripts/build_benchmark_kg.py --benchmark all --limit 3000

After building, run regenerate_embeddings.py to create entity embeddings:
    python scripts/regenerate_embeddings.py --kg-type medqa_kg
        """
    )

    parser.add_argument(
        "--benchmark",
        type=str,
        default="medqa",
        choices=["medqa", "medmcqa", "mmlu", "all"],
        help="Benchmark to build KG from (default: medqa)"
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=1000,
        help="Max number of examples to process (default: 1000)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory (default: data/kg/{benchmark}_kg)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="LLM model to use (default: from CURA_LLM env var)"
    )
    parser.add_argument(
        "--max-entities",
        type=int,
        default=10,
        help="Max entities to extract per question (default: 10)"
    )
    parser.add_argument(
        "--max-pairs",
        type=int,
        default=15,
        help="Max entity pairs to process per question (default: 15)"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without actually processing"
    )

    args = parser.parse_args()

    # Handle "all" benchmark option
    if args.benchmark == "all":
        benchmarks = ["medqa", "medmcqa", "mmlu"]
        results = []

        for benchmark in benchmarks:
            try:
                builder = KGBuilder(
                    model=args.model,
                    max_entities_per_question=args.max_entities,
                    max_pairs_per_question=args.max_pairs,
                )
                result = builder.build_from_benchmark(
                    benchmark=benchmark,
                    limit=args.limit,
                    output_dir=args.output_dir,
                    dry_run=args.dry_run,
                )
                results.append(result)
            except Exception as e:
                print(f"\n[ERROR] Failed to build {benchmark} KG: {e}")

        # Print aggregate summary
        if results:
            print(f"\n{'='*60}")
            print("AGGREGATE BUILD SUMMARY")
            print(f"{'='*60}")
            total_triples = sum(r.unique_triples for r in results)
            total_entities = sum(r.total_entities for r in results)
            total_time = sum(r.build_time_seconds for r in results)
            print(f"Benchmarks processed: {len(results)}")
            print(f"Total unique triples: {total_triples}")
            print(f"Total unique entities: {total_entities}")
            print(f"Total build time: {total_time:.1f}s")
    else:
        # Single benchmark
        builder = KGBuilder(
            model=args.model,
            max_entities_per_question=args.max_entities,
            max_pairs_per_question=args.max_pairs,
        )
        builder.build_from_benchmark(
            benchmark=args.benchmark,
            limit=args.limit,
            output_dir=args.output_dir,
            dry_run=args.dry_run,
        )


if __name__ == "__main__":
    main()
