"""Tests for the neural knowledge graph core functionality."""

import tempfile
import os
import unittest
from pathlib import Path

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import Node, Edge, KnowledgeOrigin
from src.storage import GraphStorage
from src.traversal import TraversalEngine, TraversalConfig
from src.initializer import GraphInitializer


class TestStorage(unittest.TestCase):
    """Tests for GraphStorage."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_create_and_retrieve_node(self):
        node = Node.create(
            content="Test content about Python programming",
            keywords=["python", "programming", "test"],
            origin=KnowledgeOrigin.INITIALIZATION,
            provenance="test",
        )
        self.storage.add_node(node)

        retrieved = self.storage.get_node(node.id)
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.content, node.content)
        self.assertEqual(retrieved.keywords, node.keywords)

    def test_node_not_found(self):
        retrieved = self.storage.get_node("nonexistent-id")
        self.assertIsNone(retrieved)

    def test_update_node_preserves_history(self):
        node = Node.create(
            content="Original content",
            keywords=["test"],
            origin=KnowledgeOrigin.INITIALIZATION,
            provenance="test",
        )
        self.storage.add_node(node)

        self.storage.update_node_content(node.id, "Updated content", reason="test update")

        retrieved = self.storage.get_node(node.id)
        self.assertEqual(retrieved.content, "Updated content")

        history = self.storage.get_node_history(node.id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].content, "Original content")

    def test_create_edge(self):
        node1 = Node.create("Node 1", ["a"], KnowledgeOrigin.INITIALIZATION, "test")
        node2 = Node.create("Node 2", ["b"], KnowledgeOrigin.INITIALIZATION, "test")
        self.storage.add_node(node1)
        self.storage.add_node(node2)

        edge = Edge(source_id=node1.id, target_id=node2.id, weight=0.8)
        self.storage.add_edge(edge)

        # Check bidirectional
        edges_from_1 = self.storage.get_edges_from(node1.id)
        edges_from_2 = self.storage.get_edges_from(node2.id)

        self.assertEqual(len(edges_from_1), 1)
        self.assertEqual(len(edges_from_2), 1)
        self.assertEqual(edges_from_1[0].weight, 0.8)

    def test_effective_level_computation(self):
        node1 = Node.create("Hub node", ["hub"], KnowledgeOrigin.INITIALIZATION, "test")
        node2 = Node.create("Leaf node 1", ["leaf"], KnowledgeOrigin.INITIALIZATION, "test")
        node3 = Node.create("Leaf node 2", ["leaf"], KnowledgeOrigin.INITIALIZATION, "test")

        self.storage.add_node(node1)
        self.storage.add_node(node2)
        self.storage.add_node(node3)

        self.storage.add_edge(Edge(source_id=node1.id, target_id=node2.id, weight=0.9))
        self.storage.add_edge(Edge(source_id=node1.id, target_id=node3.id, weight=0.8))

        # Hub should have higher effective level due to more connections
        hub_level = self.storage.compute_effective_level(node1.id)
        leaf_level = self.storage.compute_effective_level(node2.id)

        self.assertGreater(hub_level, leaf_level)

    def test_search_by_keywords(self):
        node1 = Node.create(
            "Python is great for data science",
            ["python", "data", "science"],
            KnowledgeOrigin.INITIALIZATION,
            "test"
        )
        node2 = Node.create(
            "JavaScript for web development",
            ["javascript", "web", "frontend"],
            KnowledgeOrigin.INITIALIZATION,
            "test"
        )
        self.storage.add_node(node1)
        self.storage.add_node(node2)

        results = self.storage.search_by_keywords(["python", "data"])
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].id, node1.id)

    def test_top_nodes(self):
        # Create nodes with different connectivity
        hub = Node.create("Hub", ["hub"], KnowledgeOrigin.INITIALIZATION, "test")
        leaf1 = Node.create("Leaf 1", ["leaf"], KnowledgeOrigin.INITIALIZATION, "test")
        leaf2 = Node.create("Leaf 2", ["leaf"], KnowledgeOrigin.INITIALIZATION, "test")

        self.storage.add_node(hub)
        self.storage.add_node(leaf1)
        self.storage.add_node(leaf2)

        self.storage.add_edge(Edge(source_id=hub.id, target_id=leaf1.id, weight=0.9))
        self.storage.add_edge(Edge(source_id=hub.id, target_id=leaf2.id, weight=0.8))

        top = self.storage.get_top_nodes(limit=3)
        self.assertEqual(len(top), 3)
        # Hub should be first due to highest connectivity
        self.assertEqual(top[0].id, hub.id)


class TestTraversal(unittest.TestCase):
    """Tests for TraversalEngine."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)
        self.engine = TraversalEngine(self.storage)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_start_traversal_empty_graph(self):
        result = self.engine.start_traversal(["test"])
        self.assertTrue(result.traversal_complete)
        self.assertEqual(len(result.candidates), 0)

    def test_start_traversal_with_nodes(self):
        node = Node.create(
            "Test node about authentication",
            ["auth", "security", "login"],
            KnowledgeOrigin.INITIALIZATION,
            "test"
        )
        self.storage.add_node(node)

        result = self.engine.start_traversal(["auth", "login"])
        self.assertFalse(result.traversal_complete)
        self.assertGreaterEqual(len(result.candidates), 1)

    def test_quick_lookup(self):
        node = Node.create(
            "Database connection pooling explanation",
            ["database", "connection", "pooling"],
            KnowledgeOrigin.INITIALIZATION,
            "test"
        )
        self.storage.add_node(node)

        results = self.engine.quick_lookup(["database", "pooling"])
        self.assertGreaterEqual(len(results), 1)
        self.assertIn("pooling", results[0].content.lower())

    def test_unified_query(self):
        # Create a small graph
        node1 = Node.create(
            "API authentication using JWT tokens",
            ["api", "auth", "jwt"],
            KnowledgeOrigin.INITIALIZATION,
            "test"
        )
        node2 = Node.create(
            "JWT token structure and validation",
            ["jwt", "token", "validation"],
            KnowledgeOrigin.INITIALIZATION,
            "test"
        )
        self.storage.add_node(node1)
        self.storage.add_node(node2)

        # Create edge
        self.storage.add_edge(Edge(source_id=node1.id, target_id=node2.id, weight=0.9))

        results = self.engine.unified_query(["jwt", "auth"])
        self.assertGreaterEqual(len(results), 1)


class TestInitializer(unittest.TestCase):
    """Tests for GraphInitializer."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)
        self.initializer = GraphInitializer(self.storage)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_initialize_from_markdown(self):
        markdown = """
# Project Overview

This is a test project for demonstration.

## Architecture

The system uses a microservices architecture with the following components:
- API Gateway
- Auth Service
- User Service

## Configuration

Environment variables are used for configuration.
"""
        count = self.initializer.initialize_from_markdown(markdown, "test.md")
        self.assertGreaterEqual(count, 2)  # At least overview, architecture, and config sections

        # Check nodes were created
        self.assertGreaterEqual(self.storage.get_node_count(), 2)

    def test_add_knowledge(self):
        # First add some base knowledge
        self.initializer.initialize_from_markdown(
            "# Auth\n\nAuthentication system overview with user sessions.",
            "base.md"
        )

        # Add new knowledge (content must be at least 50 chars)
        result = self.initializer.add_knowledge(
            content="JWT tokens expire after 24 hours in this system. Users must refresh their session periodically.",
            origin=KnowledgeOrigin.DISCOVERY,
            provenance="codebase exploration",
            related_keywords=["jwt", "auth", "expiry"],
        )

        self.assertTrue(result.success, f"add_knowledge failed: {result.message}")
        node = self.storage.get_node(result.node_id)
        self.assertIsNotNone(node)
        self.assertIn("JWT", node.content)

    def test_chunked_text_initialization(self):
        long_text = "This is a test. " * 500  # Create long text

        count = self.initializer.initialize_from_text(
            long_text,
            source_name="long_doc.txt",
            chunk_size=500,
            chunk_overlap=50,
        )

        self.assertGreaterEqual(count, 1)
        self.assertGreaterEqual(self.storage.get_node_count(), 1)


class TestEdgeFormation(unittest.TestCase):
    """Tests for edge formation between nodes."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)
        self.initializer = GraphInitializer(self.storage)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_edges_created_on_initialization(self):
        markdown = """
# Authentication

User authentication using OAuth2.

## Token Management

JWT tokens for session management.
OAuth2 tokens for external APIs.
"""
        self.initializer.initialize_from_markdown(markdown, "auth.md")

        # Should have created edges between related sections
        edge_count = self.storage.get_edge_count()
        self.assertGreater(edge_count, 0)


class TestIntegration(unittest.TestCase):
    """Integration tests for the full system."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)
        self.engine = TraversalEngine(self.storage)
        self.initializer = GraphInitializer(self.storage)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_full_workflow(self):
        # 1. Initialize from markdown
        markdown = """
# E-commerce Platform

Online shopping platform built with Python.

## Product Catalog

Products are stored in PostgreSQL.
Each product has: name, price, description, inventory.

## Shopping Cart

Cart uses Redis for session storage.
Items persist for 7 days.

## Checkout

Payment processing via Stripe API.
Orders are validated before processing.
"""
        self.initializer.initialize_from_markdown(markdown, "project.md")

        # 2. Add some discovered knowledge
        self.initializer.add_knowledge(
            content="The Stripe webhook endpoint is /api/webhooks/stripe",
            origin=KnowledgeOrigin.DISCOVERY,
            provenance="code exploration",
            related_keywords=["stripe", "webhook", "payment"],
        )

        # 3. Query the graph
        results = self.engine.unified_query(["payment", "stripe"])
        self.assertGreaterEqual(len(results), 1)

        # Should find checkout or stripe-related content
        content_combined = " ".join(n.content.lower() for n in results)
        self.assertTrue("stripe" in content_combined or "payment" in content_combined)

        # 4. Query for something else
        cart_results = self.engine.unified_query(["cart", "redis"])
        self.assertGreaterEqual(len(cart_results), 1)

    def test_graph_grows_over_time(self):
        # Start with basic knowledge
        self.initializer.initialize_from_markdown("# Start\n\nInitial content about the system architecture.", "start.md")
        initial_count = self.storage.get_node_count()

        # Add more knowledge (must pass validation: min 50 chars, min 3 keywords)
        result = self.initializer.add_knowledge(
            "This is a new discovery about the system architecture and database connections in our application.",
            KnowledgeOrigin.DISCOVERY,
            "exploration"
        )

        # Verify knowledge was added successfully
        self.assertTrue(result.success, f"add_knowledge failed: {result.message}")

        # Graph should have grown
        self.assertGreater(self.storage.get_node_count(), initial_count)


if __name__ == "__main__":
    unittest.main(verbosity=2)
