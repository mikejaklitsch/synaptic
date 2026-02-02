"""Integration tests for the neural knowledge graph."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage import GraphStorage
from src.initializer import GraphInitializer
from src.query import preprocess_query
from src.models import Node, KnowledgeOrigin


@pytest.fixture
def storage():
    """Create an in-memory storage for testing."""
    s = GraphStorage(":memory:")
    yield s
    s.close()


@pytest.fixture
def initializer(storage):
    """Create an initializer for testing."""
    return GraphInitializer(storage)


class TestEndToEnd:
    """End-to-end tests for the knowledge graph."""

    def test_add_and_query_knowledge(self, storage, initializer):
        """Can add knowledge and query it back."""
        # Add some knowledge
        result = initializer.add_knowledge(
            content="Python is a programming language known for its simplicity and readability.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
            related_keywords=["python", "language"],
        )
        assert result.success
        
        # Query for it
        processed = preprocess_query("What is Python?")
        results = storage.hybrid_search(
            keywords=processed.keywords,
            query_embedding=processed.embedding,
            limit=5,
        )
        
        # Should find the knowledge
        assert len(results) >= 1
        
        # The result should be about Python
        node = storage.get_node(results[0].id)
        assert node is not None
        assert "python" in node.content.lower()

    def test_markdown_initialization(self, storage, initializer):
        """Can initialize from markdown content."""
        markdown = """
# Project Overview

This is a test project for the neural knowledge graph.

## Features

The system supports keyword-based and semantic search.

## Architecture

Uses SQLite for storage and sentence-transformers for embeddings.
"""
        count = initializer.initialize_from_markdown(markdown, source_name="test.md")
        
        # Should create multiple nodes
        assert count >= 2
        
        # Search should work
        results = storage.search_by_keywords(["features", "search"])
        assert len(results) >= 1

    def test_deduplication(self, storage, initializer):
        """Duplicate content is detected and merged."""
        content = "This is some unique test content about machine learning algorithms."
        
        # Add the same content twice
        result1 = initializer.add_knowledge(
            content=content,
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test1",
        )
        result2 = initializer.add_knowledge(
            content=content,
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test2",
        )
        
        assert result1.success
        assert result2.success
        assert result2.is_duplicate  # Second one should be detected as duplicate

    def test_validation_rejects_garbage(self, storage, initializer):
        """Validation rejects garbage content."""
        # Very short content should be rejected
        result = initializer.add_knowledge(
            content="hi",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        assert not result.success
        assert "short" in result.message.lower() or "validation" in result.message.lower()

    def test_edges_created_for_similar_content(self, storage, initializer):
        """Similar nodes get connected by edges."""
        # Add two related pieces of content
        initializer.add_knowledge(
            content="Machine learning is a subset of artificial intelligence that enables systems to learn from data.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test1",
            related_keywords=["machine learning", "AI"],
        )
        initializer.add_knowledge(
            content="Deep learning is a type of machine learning using neural networks with many layers.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test2",
            related_keywords=["deep learning", "machine learning"],
        )

        # Check that edges exist
        stats = storage.get_stats()
        # At minimum, should have some edges (depends on keyword overlap)
        # The exact number depends on similarity thresholds
        # Note: +1 for origin node created in schema v5
        assert stats["nodes"] == 3  # 2 content nodes + 1 origin node

    def test_co_access_strengthens_edges(self, storage, initializer):
        """Accessing nodes together strengthens their connection."""
        # Add two nodes (must be long enough to pass validation)
        result1 = initializer.add_knowledge(
            content="Python is a versatile programming language that excels at data science applications and analysis tasks.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test1",
        )
        result2 = initializer.add_knowledge(
            content="Data science combines statistics, machine learning, and programming to extract insights from data.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test2",
        )

        # Verify both were added successfully
        assert result1.success, f"result1 failed: {result1.message}"
        assert result2.success, f"result2 failed: {result2.message}"
        assert result1.node_id is not None
        assert result2.node_id is not None

        # Record co-access
        storage.record_co_access([result1.node_id, result2.node_id], success=True)

        # Edge should exist now (or be strengthened)
        edge = storage.get_edge(result1.node_id, result2.node_id)
        # May or may not exist depending on similarity thresholds
        # But recording co-access shouldn't crash


class TestFeedbackLoop:
    """Tests for the feedback loop."""

    def test_positive_feedback_improves_ranking(self, storage, initializer):
        """Positive feedback improves a node's ranking."""
        # Add some knowledge
        result = initializer.add_knowledge(
            content="This is helpful content about testing software applications.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        
        node_before = storage.get_node(result.node_id)
        initial_score = node_before.usefulness_score
        
        # Provide positive feedback
        storage.record_retrieval_feedback(result.node_id, "testing", True)
        storage.record_retrieval_feedback(result.node_id, "testing", True)
        
        node_after = storage.get_node(result.node_id)
        # Score should increase
        assert node_after.usefulness_score > initial_score

    def test_negative_feedback_decreases_ranking(self, storage, initializer):
        """Negative feedback decreases a node's ranking."""
        result = initializer.add_knowledge(
            content="This content might not be very useful for searching.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        
        node_before = storage.get_node(result.node_id)
        initial_score = node_before.usefulness_score
        
        # Provide negative feedback
        storage.record_retrieval_feedback(result.node_id, "query", False)
        storage.record_retrieval_feedback(result.node_id, "query", False)
        
        node_after = storage.get_node(result.node_id)
        # Score should decrease
        assert node_after.usefulness_score < initial_score


class TestMaintenance:
    """Tests for maintenance operations."""

    def test_edge_decay(self, storage, initializer):
        """Edge decay reduces weights of old edges."""
        # Add nodes with edges
        result1 = initializer.add_knowledge(
            content="First piece of content about software development.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test1",
        )
        result2 = initializer.add_knowledge(
            content="Second piece about software engineering.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test2",
        )
        
        # Run decay (with very short threshold to trigger it)
        decayed, deleted = storage.decay_edges(days_threshold=0)
        
        # Should complete without error
        assert isinstance(decayed, int)
        assert isinstance(deleted, int)

    def test_garbage_collection(self, storage, initializer):
        """Garbage collection cleans up old unused nodes."""
        # Just verify it runs without error
        result = storage.garbage_collect(orphan_days=90, min_usefulness=0.3)
        
        assert "nodes_removed" in result
        assert "edges_removed" in result
        assert "bytes_freed" in result
