#!/usr/bin/env python3
"""
Script to regenerate entity embeddings using sentence-transformers.

This script extracts entities from the triples file and generates
normalized embeddings using the all-mpnet-base-v2 model.

Usage:
    python scripts/regenerate_embeddings.py [--dry-run]

Note: This does NOT call any LLM API - it only uses local sentence-transformer model.
"""

import argparse
import pickle
from pathlib import Path
from tqdm import tqdm


def load_triples(triples_path: Path) -> tuple[list, set]:
    """Load triples and extract unique entities."""
    triples = []
    entities = set()

    print(f"Loading triples from {triples_path}...")
    with open(triples_path, "r") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                h, r, t = parts
                triples.append((h, r, t))
                entities.add(h)
                entities.add(t)

    return triples, entities


def generate_embeddings(entities: list[str], model_name: str = "sentence-transformers/all-mpnet-base-v2"):
    """Generate embeddings for entities using sentence-transformers."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("ERROR: sentence-transformers not installed.")
        print("Please install: pip install sentence-transformers")
        return None

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Generating embeddings for {len(entities)} entities...")
    embeddings = model.encode(
        entities,
        batch_size=256,
        show_progress_bar=True,
        normalize_embeddings=True
    )

    return embeddings


def main():
    parser = argparse.ArgumentParser(description="Regenerate entity embeddings")
    parser.add_argument("--dry-run", action="store_true", help="Only show what would be done")
    parser.add_argument("--kg-type", default="ad_kg", help="KG type (ad_kg, clinical_kg, etc.)")
    args = parser.parse_args()

    # Paths
    base_path = Path(__file__).parent.parent
    data_path = base_path / "data" / "kg" / args.kg_type
    triples_path = data_path / "triples.txt"
    embeddings_path = data_path / "entity_embeddings.pkl"

    if not triples_path.exists():
        print(f"ERROR: Triples file not found: {triples_path}")
        return 1

    # Load entities
    triples, entities = load_triples(triples_path)
    entities_list = sorted(list(entities))

    print(f"\nStatistics:")
    print(f"  Triples: {len(triples):,}")
    print(f"  Unique entities: {len(entities_list):,}")
    print(f"  Sample entities: {entities_list[:5]}")

    if args.dry_run:
        print(f"\n[DRY RUN] Would generate embeddings and save to: {embeddings_path}")
        return 0

    # Generate embeddings
    embeddings = generate_embeddings(entities_list)
    if embeddings is None:
        return 1

    print(f"\nEmbeddings shape: {embeddings.shape}")

    # Save
    print(f"Saving to {embeddings_path}...")

    # Backup existing
    if embeddings_path.exists():
        backup_path = embeddings_path.with_suffix(".pkl.bak")
        print(f"  Backing up existing to {backup_path}")
        embeddings_path.rename(backup_path)

    emb_dict = {
        "entities": entities_list,
        "embeddings": embeddings.tolist(),
    }

    with open(embeddings_path, "wb") as f:
        pickle.dump(emb_dict, f)

    print(f"Done! Saved {len(entities_list)} entity embeddings.")

    # Verify
    print("\nVerifying saved embeddings...")
    with open(embeddings_path, "rb") as f:
        loaded = pickle.load(f)
    print(f"  Entities: {len(loaded['entities'])}")
    print(f"  Embeddings: {len(loaded['embeddings'])}")

    return 0


if __name__ == "__main__":
    exit(main())
