#!/usr/bin/env python3
"""Example script demonstrating the neural knowledge graph."""

import tempfile
from pathlib import Path

from src.storage import GraphStorage
from src.traversal import TraversalEngine
from src.initializer import GraphInitializer
from src.models import KnowledgeOrigin


def main():
    # Use a temporary database for this demo
    with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
        db_path = f.name

    print(f"Using temporary database: {db_path}\n")

    # Initialize components
    storage = GraphStorage(db_path)
    engine = TraversalEngine(storage)
    initializer = GraphInitializer(storage)

    # Load sample claude.md
    sample_path = Path(__file__).parent / "data" / "sample_claude.md"
    if sample_path.exists():
        print(f"Initializing from {sample_path}...")
        node_count = initializer.initialize_from_claude_md(sample_path)
        print(f"Created {node_count} nodes\n")
    else:
        # Create inline sample
        print("Creating sample knowledge...")
        sample_md = """
# Sample Project

A demo project for testing.

## Authentication

Uses JWT tokens for auth.
Access tokens expire in 15 minutes.

## Database

PostgreSQL for storage.
Redis for caching.
"""
        node_count = initializer.initialize_from_markdown(sample_md, "inline")
        print(f"Created {node_count} nodes\n")

    # Show graph status
    print("=" * 50)
    print("GRAPH STATUS")
    print("=" * 50)
    print(f"Nodes: {storage.get_node_count()}")
    print(f"Edges: {storage.get_edge_count()}")

    # Show top nodes
    print("\nTop nodes by connectivity:")
    for node in storage.get_top_nodes(limit=5):
        print(f"  [{node.effective_level:.2f}] {node.keywords[:3]} - {node.preview[:40]}...")

    # Demonstrate query
    print("\n" + "=" * 50)
    print("QUERY: 'authentication jwt'")
    print("=" * 50)

    results = engine.unified_query(["authentication", "jwt"])
    if results:
        for i, node in enumerate(results, 1):
            print(f"\n--- Result {i} ---")
            print(f"Keywords: {node.keywords}")
            print(f"Content: {node.content[:200]}...")
    else:
        print("No results found.")

    # Demonstrate adding knowledge
    print("\n" + "=" * 50)
    print("ADDING NEW KNOWLEDGE")
    print("=" * 50)

    node_id = initializer.add_knowledge(
        content="The JWT secret is rotated weekly via AWS Secrets Manager",
        origin=KnowledgeOrigin.DISCOVERY,
        provenance="code exploration",
        related_keywords=["jwt", "secret", "aws"],
    )
    print(f"Added node: {node_id[:8]}...")

    # Query again to see new knowledge
    print("\n" + "=" * 50)
    print("QUERY AFTER ADDING: 'jwt secret'")
    print("=" * 50)

    results = engine.unified_query(["jwt", "secret"])
    if results:
        for i, node in enumerate(results, 1):
            print(f"\n--- Result {i} ---")
            print(f"Source: {node.source_metadata.provenance}")
            print(f"Content: {node.content[:200]}...")
    else:
        print("No results found.")

    # Demonstrate browsing connections
    print("\n" + "=" * 50)
    print("BROWSING CONNECTIONS")
    print("=" * 50)

    top_node = storage.get_top_nodes(limit=1)[0]
    connected = storage.get_connected_nodes(top_node.id, limit=5)
    print(f"\nConnections from top node ({top_node.keywords[:2]}):")
    for meta, weight in connected:
        print(f"  [{weight:.2f}] {meta.keywords[:3]} - {meta.preview[:30]}...")

    # Cleanup
    Path(db_path).unlink(missing_ok=True)
    print("\n\nDemo complete!")


if __name__ == "__main__":
    main()
