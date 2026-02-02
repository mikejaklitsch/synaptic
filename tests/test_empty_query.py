"""Test that empty queries return no results."""

import unittest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.storage import GraphStorage
from src.traversal import TraversalEngine
from src.models import Node, KnowledgeOrigin


class TestEmptyQuery(unittest.TestCase):

    def test_empty_query_returns_nothing(self):
        """Empty query lists should return no results."""
        storage = GraphStorage(":memory:")
        engine = TraversalEngine(storage)

        # Add some content
        node = Node.create(
            content="Python is a programming language",
            keywords=["python", "programming", "language"],
            origin=KnowledgeOrigin.INITIALIZATION,
            provenance="test"
        )
        storage.add_node(node)

        # Empty list query
        results = engine.unified_query([])
        self.assertEqual(len(results), 0, "Empty list query should return no results")

        # Whitespace-only query
        results = engine.unified_query(["", "   ", "\t"])
        self.assertEqual(len(results), 0, "Whitespace-only query should return no results")

        # Quick lookup with empty keywords
        results = engine.quick_lookup([])
        self.assertEqual(len(results), 0, "Empty quick_lookup should return no results")

    def test_start_traversal_empty_keywords(self):
        """start_traversal should return empty result for empty keywords."""
        storage = GraphStorage(":memory:")
        engine = TraversalEngine(storage)

        # Add some content
        node = Node.create(
            content="Test content",
            keywords=["test"],
            origin=KnowledgeOrigin.INITIALIZATION,
            provenance="test"
        )
        storage.add_node(node)

        # Empty keywords
        result = engine.start_traversal([])
        self.assertTrue(result.traversal_complete)
        self.assertEqual(len(result.candidates), 0)

    def test_valid_query_still_works(self):
        """Ensure valid queries still return results."""
        storage = GraphStorage(":memory:")
        engine = TraversalEngine(storage)

        # Add some content
        node = Node.create(
            content="Python is a great programming language for data science",
            keywords=["python", "programming", "data", "science"],
            origin=KnowledgeOrigin.INITIALIZATION,
            provenance="test"
        )
        storage.add_node(node)

        # Valid query should work
        results = engine.unified_query(["python"])
        self.assertGreaterEqual(len(results), 1, "Valid query should return results")


if __name__ == "__main__":
    unittest.main(verbosity=2)
