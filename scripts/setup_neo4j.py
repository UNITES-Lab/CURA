#!/usr/bin/env python3
"""
Neo4j Setup and KG Import Script.

This script:
1. Starts Neo4j in Docker (if not running)
2. Imports triples from KG files into Neo4j
3. Creates indexes for efficient querying

Usage:
    python scripts/setup_neo4j.py                    # Setup all enabled KGs
    python scripts/setup_neo4j.py --kg medqa_kg      # Setup specific KG
    python scripts/setup_neo4j.py --stop             # Stop Neo4j container
    python scripts/setup_neo4j.py --status           # Check status
"""

import os
import sys
import time
import argparse
import subprocess
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Neo4j Docker configuration
NEO4J_CONTAINER_NAME = "cura-neo4j"
NEO4J_HTTP_PORT = 7474
NEO4J_BOLT_PORT = 7687
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "changeme")  # Set via environment variable
NEO4J_IMAGE = "neo4j:5.15.0"

# Paths
CURA_ROOT = Path(__file__).parent.parent
DATA_DIR = CURA_ROOT / "data" / "kg"


def run_command(cmd: list, capture=True) -> tuple[int, str, str]:
    """Run a shell command and return (returncode, stdout, stderr)."""
    try:
        result = subprocess.run(
            cmd,
            capture_output=capture,
            text=True,
            timeout=300
        )
        return result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired:
        return -1, "", "Command timed out"
    except Exception as e:
        return -1, "", str(e)


def is_docker_running() -> bool:
    """Check if Docker daemon is running."""
    code, _, _ = run_command(["docker", "info"])
    return code == 0


def is_neo4j_container_running() -> bool:
    """Check if Neo4j container is running."""
    code, stdout, _ = run_command([
        "docker", "ps", "--filter", f"name={NEO4J_CONTAINER_NAME}",
        "--format", "{{.Names}}"
    ])
    return code == 0 and NEO4J_CONTAINER_NAME in stdout


def is_neo4j_container_exists() -> bool:
    """Check if Neo4j container exists (running or stopped)."""
    code, stdout, _ = run_command([
        "docker", "ps", "-a", "--filter", f"name={NEO4J_CONTAINER_NAME}",
        "--format", "{{.Names}}"
    ])
    return code == 0 and NEO4J_CONTAINER_NAME in stdout


def start_neo4j_container() -> bool:
    """Start Neo4j container using Docker."""
    print("\n[Neo4j] Starting Neo4j container...")

    if not is_docker_running():
        print("  [ERROR] Docker is not running")
        return False

    if is_neo4j_container_running():
        print("  [OK] Neo4j container already running")
        return True

    # If container exists but not running, start it
    if is_neo4j_container_exists():
        print("  [INFO] Starting existing container...")
        code, _, stderr = run_command(["docker", "start", NEO4J_CONTAINER_NAME])
        if code != 0:
            print(f"  [ERROR] Failed to start container: {stderr}")
            return False
    else:
        # Create and start new container
        print("  [INFO] Creating new Neo4j container...")
        cmd = [
            "docker", "run", "-d",
            "--name", NEO4J_CONTAINER_NAME,
            "-p", f"{NEO4J_HTTP_PORT}:7474",
            "-p", f"{NEO4J_BOLT_PORT}:7687",
            "-e", f"NEO4J_AUTH=neo4j/{NEO4J_PASSWORD}",
            "-e", "NEO4J_PLUGINS=[\"apoc\"]",
            "-e", "NEO4J_dbms_security_procedures_unrestricted=apoc.*",
            "--restart", "unless-stopped",
            NEO4J_IMAGE
        ]

        code, stdout, stderr = run_command(cmd)
        if code != 0:
            print(f"  [ERROR] Failed to create container: {stderr}")
            return False

    # Wait for Neo4j to be ready
    print("  [INFO] Waiting for Neo4j to be ready...")
    for i in range(60):  # Wait up to 60 seconds
        time.sleep(2)
        try:
            from neo4j import GraphDatabase
            driver = GraphDatabase.driver(
                f"bolt://localhost:{NEO4J_BOLT_PORT}",
                auth=("neo4j", NEO4J_PASSWORD)
            )
            with driver.session() as session:
                session.run("RETURN 1")
            driver.close()
            print("  [OK] Neo4j is ready!")
            return True
        except Exception:
            if i % 5 == 0:
                print(f"  [INFO] Still waiting... ({i*2}s)")

    print("  [ERROR] Neo4j failed to start within timeout")
    return False


def stop_neo4j_container() -> bool:
    """Stop Neo4j container."""
    print("\n[Neo4j] Stopping Neo4j container...")

    if not is_neo4j_container_running():
        print("  [INFO] Container not running")
        return True

    code, _, stderr = run_command(["docker", "stop", NEO4J_CONTAINER_NAME])
    if code != 0:
        print(f"  [ERROR] Failed to stop container: {stderr}")
        return False

    print("  [OK] Container stopped")
    return True


def get_neo4j_driver():
    """Get Neo4j driver connection."""
    from neo4j import GraphDatabase
    return GraphDatabase.driver(
        f"bolt://localhost:{NEO4J_BOLT_PORT}",
        auth=("neo4j", NEO4J_PASSWORD)
    )


def create_database(driver, db_name: str) -> bool:
    """Create a Neo4j database if it doesn't exist."""
    try:
        with driver.session(database="system") as session:
            # Check if database exists
            result = session.run("SHOW DATABASES")
            existing_dbs = [record["name"] for record in result]

            if db_name in existing_dbs:
                print(f"    Database '{db_name}' already exists")
                return True

            # Create database
            session.run(f"CREATE DATABASE {db_name} IF NOT EXISTS")
            print(f"    Created database '{db_name}'")

            # Wait for database to be ready
            time.sleep(2)
            return True

    except Exception as e:
        # Community edition doesn't support multiple databases
        if "Unsupported administration command" in str(e) or "enterprise" in str(e).lower():
            print(f"    [WARN] Multi-database not supported (using 'neo4j' database)")
            return True
        print(f"    [ERROR] Failed to create database: {e}")
        return False


def import_triples_to_neo4j(driver, kg_name: str, triples_path: Path, db_name: str = "neo4j", clear_all: bool = False) -> bool:
    """
    Import triples from a text file into Neo4j.

    Triples format: head<TAB>relation<TAB>tail

    Each triple is tagged with kg_type property to support multiple KGs in same database.
    """
    print(f"\n[Neo4j] Importing {kg_name} triples...")

    if not triples_path.exists():
        print(f"  [ERROR] Triples file not found: {triples_path}")
        return False

    # Read triples
    triples = []
    with open(triples_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) == 3:
                triples.append(parts)

    print(f"  [INFO] Found {len(triples)} triples to import")

    if not triples:
        print("  [WARN] No triples to import")
        return True

    try:
        with driver.session(database=db_name) as session:
            if clear_all:
                # Clear ALL data (for first KG in batch)
                print("  [INFO] Clearing ALL existing data...")
                session.run("MATCH (n) DETACH DELETE n")
            else:
                # Only clear data for this specific KG type
                print(f"  [INFO] Clearing existing {kg_name} data...")
                session.run(
                    "MATCH (n:Entity {kg_type: $kg_type}) DETACH DELETE n",
                    kg_type=kg_name
                )

            # Import in batches
            batch_size = 1000
            total_imported = 0

            for i in range(0, len(triples), batch_size):
                batch = triples[i:i + batch_size]

                # Create nodes and relationships with kg_type property
                query = """
                UNWIND $triples AS triple
                MERGE (h:Entity {name: triple[0], kg_type: $kg_type})
                MERGE (t:Entity {name: triple[2], kg_type: $kg_type})
                MERGE (h)-[r:RELATION {type: triple[1], kg_type: $kg_type}]->(t)
                """

                session.run(query, triples=batch, kg_type=kg_name)
                total_imported += len(batch)

                if total_imported % 5000 == 0 or total_imported == len(triples):
                    print(f"  [INFO] Imported {total_imported}/{len(triples)} triples...")

            # Create indexes for faster queries
            print("  [INFO] Creating indexes...")
            session.run("CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)")
            session.run("CREATE INDEX entity_kg_type IF NOT EXISTS FOR (n:Entity) ON (n.kg_type)")

            print(f"  [OK] Successfully imported {total_imported} triples")
            return True

    except Exception as e:
        print(f"  [ERROR] Import failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def verify_import(driver, db_name: str = "neo4j") -> dict:
    """Verify the import by counting nodes and relationships."""
    try:
        with driver.session(database=db_name) as session:
            # Count nodes
            result = session.run("MATCH (n:Entity) RETURN count(n) as count")
            node_count = result.single()["count"]

            # Count relationships
            result = session.run("MATCH ()-[r:RELATION]->() RETURN count(r) as count")
            rel_count = result.single()["count"]

            # Sample some data
            result = session.run("""
                MATCH (h:Entity)-[r:RELATION]->(t:Entity)
                RETURN h.name as head, r.type as relation, t.name as tail
                LIMIT 5
            """)
            samples = [(r["head"], r["relation"], r["tail"]) for r in result]

            return {
                "nodes": node_count,
                "relationships": rel_count,
                "samples": samples
            }
    except Exception as e:
        return {"error": str(e)}


def setup_kg(kg_name: str, clear_all: bool = False) -> bool:
    """Setup a specific KG in Neo4j.

    Args:
        kg_name: Name of the KG to setup
        clear_all: If True, clear ALL data before import (use for first KG in batch)
    """
    kg_path = DATA_DIR / kg_name
    triples_path = kg_path / "triples.txt"

    if not kg_path.exists():
        print(f"  [ERROR] KG directory not found: {kg_path}")
        return False

    if not triples_path.exists():
        print(f"  [ERROR] Triples file not found: {triples_path}")
        return False

    driver = get_neo4j_driver()

    try:
        # Create database (may fallback to default 'neo4j' for community edition)
        db_name = kg_name.replace("-", "_")
        create_database(driver, db_name)

        # For community edition, we use the default database
        actual_db = "neo4j"

        # Import triples
        if not import_triples_to_neo4j(driver, kg_name, triples_path, actual_db, clear_all=clear_all):
            return False

        # Verify
        stats = verify_import(driver, actual_db)
        if "error" in stats:
            print(f"  [ERROR] Verification failed: {stats['error']}")
            return False

        print(f"\n  [STATS] Nodes: {stats['nodes']}, Relationships: {stats['relationships']}")
        print("  [SAMPLES]:")
        for h, r, t in stats["samples"]:
            print(f"    {h} --[{r}]--> {t}")

        return True

    finally:
        driver.close()


def get_available_kgs() -> list[str]:
    """Get list of available KGs with triples.txt."""
    kgs = []
    if DATA_DIR.exists():
        for kg_dir in DATA_DIR.iterdir():
            if kg_dir.is_dir() and (kg_dir / "triples.txt").exists():
                kgs.append(kg_dir.name)
    return sorted(kgs)


def show_status():
    """Show current Neo4j and KG status."""
    print("\n" + "=" * 60)
    print("NEO4J STATUS")
    print("=" * 60)

    # Docker status
    print(f"\nDocker running: {is_docker_running()}")
    print(f"Neo4j container exists: {is_neo4j_container_exists()}")
    print(f"Neo4j container running: {is_neo4j_container_running()}")

    # Available KGs
    print(f"\nAvailable KGs:")
    for kg in get_available_kgs():
        triples_path = DATA_DIR / kg / "triples.txt"
        with open(triples_path) as f:
            count = sum(1 for _ in f)
        print(f"  - {kg}: {count} triples")

    # Neo4j database stats
    if is_neo4j_container_running():
        try:
            driver = get_neo4j_driver()
            stats = verify_import(driver)
            driver.close()

            if "error" not in stats:
                print(f"\nNeo4j Database:")
                print(f"  Nodes: {stats['nodes']}")
                print(f"  Relationships: {stats['relationships']}")
        except Exception as e:
            print(f"\n[WARN] Could not connect to Neo4j: {e}")


def main():
    parser = argparse.ArgumentParser(description="Neo4j Setup and KG Import")
    parser.add_argument("--kg", type=str, help="Specific KG to setup (default: all)")
    parser.add_argument("--stop", action="store_true", help="Stop Neo4j container")
    parser.add_argument("--status", action="store_true", help="Show status")
    parser.add_argument("--start-only", action="store_true", help="Only start Neo4j, don't import")
    args = parser.parse_args()

    if args.status:
        show_status()
        return 0

    if args.stop:
        return 0 if stop_neo4j_container() else 1

    print("\n" + "#" * 60)
    print("# NEO4J SETUP AND KG IMPORT")
    print("#" * 60)

    # Start Neo4j
    if not start_neo4j_container():
        print("\n[FAILED] Could not start Neo4j")
        return 1

    if args.start_only:
        print("\n[OK] Neo4j started (import skipped)")
        return 0

    # Get KGs to setup
    if args.kg:
        kgs = [args.kg]
    else:
        kgs = get_available_kgs()

    if not kgs:
        print("\n[WARN] No KGs found to import")
        return 0

    print(f"\nKGs to setup: {kgs}")

    # Setup each KG
    success_count = 0
    for i, kg in enumerate(kgs):
        print(f"\n{'='*60}")
        print(f"Setting up: {kg}")
        print("=" * 60)

        # Clear all data only for the first KG, subsequent KGs just add their data
        clear_all = (i == 0)
        if setup_kg(kg, clear_all=clear_all):
            success_count += 1
        else:
            print(f"[FAILED] Could not setup {kg}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Successfully setup: {success_count}/{len(kgs)} KGs")

    if success_count == len(kgs):
        print("\n[SUCCESS] All KGs imported to Neo4j!")
        print(f"\nNeo4j is running at:")
        print(f"  Browser: http://localhost:{NEO4J_HTTP_PORT}")
        print(f"  Bolt:    bolt://localhost:{NEO4J_BOLT_PORT}")
        print(f"  Auth:    neo4j / {NEO4J_PASSWORD}")
        return 0
    else:
        return 1


if __name__ == "__main__":
    sys.exit(main())
