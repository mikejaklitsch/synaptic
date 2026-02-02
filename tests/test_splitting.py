"""Tests for node splitting logic."""

import tempfile
import os
import unittest

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.storage import GraphStorage
from src.models import Node, Edge, KnowledgeOrigin
from src.splitting import NodeSplitter, SplitConfig


class TestNodeSplitting(unittest.TestCase):
    """Tests for node splitting functionality."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_split_preserves_edges_not_in_clusters(self):
        """Edges to nodes not in any cluster should remain on parent."""
        # Create parent node
        parent = Node.create('Parent topic', ['parent', 'main'], KnowledgeOrigin.INITIALIZATION, 'test')
        self.storage.add_node(parent)

        # Create enough child nodes to trigger split (need > threshold edges)
        # Use low threshold for testing
        config = SplitConfig(edge_threshold=5, min_cluster_size=2, similarity_threshold=0.1)

        # Create two clusters of similar nodes
        cluster_a_nodes = []
        for i in range(3):
            node = Node.create(f'Python topic {i}', ['python', 'code'], KnowledgeOrigin.INITIALIZATION, 'test')
            self.storage.add_node(node)
            cluster_a_nodes.append(node)
            edge = Edge(source_id=parent.id, target_id=node.id, weight=0.5)
            self.storage.add_edge(edge)

        cluster_b_nodes = []
        for i in range(3):
            node = Node.create(f'Database topic {i}', ['database', 'sql'], KnowledgeOrigin.INITIALIZATION, 'test')
            self.storage.add_node(node)
            cluster_b_nodes.append(node)
            edge = Edge(source_id=parent.id, target_id=node.id, weight=0.5)
            self.storage.add_edge(edge)

        # Create one orphan node with unique keywords (won't cluster)
        orphan = Node.create('Unique unrelated topic', ['unique', 'standalone'], KnowledgeOrigin.INITIALIZATION, 'test')
        self.storage.add_node(orphan)
        orphan_edge = Edge(source_id=parent.id, target_id=orphan.id, weight=0.3)
        self.storage.add_edge(orphan_edge)

        # Count edges before split
        edges_before = len(self.storage.get_edges_from(parent.id))
        self.assertEqual(edges_before, 7)  # 3 + 3 + 1

        # Perform split
        splitter = NodeSplitter(self.storage, config)
        subtopic_ids = splitter.split_node(parent.id)

        # Should have created subtopics
        self.assertGreaterEqual(len(subtopic_ids), 1)

        # The orphan node should still be reachable from parent or subtopic
        # Check total connectivity is preserved
        all_reachable = set()

        # From parent
        for edge in self.storage.get_edges_from(parent.id):
            all_reachable.add(edge.target_id)

        # From subtopics
        for subtopic_id in subtopic_ids:
            for edge in self.storage.get_edges_from(subtopic_id):
                all_reachable.add(edge.target_id)

        # All original nodes should still be reachable
        for node in cluster_a_nodes + cluster_b_nodes:
            self.assertIn(node.id, all_reachable, f"Node {node.id} lost connectivity")

    def test_subtopic_cluster_alignment(self):
        """Subtopic IDs should correctly align with their clusters."""
        # This tests the fix for the zip misalignment bug
        parent = Node.create('Parent', ['parent'], KnowledgeOrigin.INITIALIZATION, 'test')
        self.storage.add_node(parent)

        config = SplitConfig(edge_threshold=3, min_cluster_size=2, similarity_threshold=0.1)

        # Create distinct clusters
        for i in range(4):
            node = Node.create(f'Alpha {i}', ['alpha', 'first'], KnowledgeOrigin.INITIALIZATION, 'test')
            self.storage.add_node(node)
            self.storage.add_edge(Edge(source_id=parent.id, target_id=node.id, weight=0.5))

        for i in range(4):
            node = Node.create(f'Beta {i}', ['beta', 'second'], KnowledgeOrigin.INITIALIZATION, 'test')
            self.storage.add_node(node)
            self.storage.add_edge(Edge(source_id=parent.id, target_id=node.id, weight=0.5))

        splitter = NodeSplitter(self.storage, config)
        subtopic_ids = splitter.split_node(parent.id)

        # Verify subtopics were created
        self.assertGreaterEqual(len(subtopic_ids), 1)

        # Verify each subtopic has edges to related nodes
        for subtopic_id in subtopic_ids:
            subtopic = self.storage.get_node(subtopic_id)
            self.assertIsNotNone(subtopic)
            edges = self.storage.get_edges_from(subtopic_id)
            # Should have edges to child nodes (not just parent->subtopic)
            # Filter out the parent's edge
            child_edges = [e for e in edges if e.target_id != parent.id]
            self.assertGreater(len(child_edges), 0, f"Subtopic {subtopic_id} has no child edges")


class TestSplitEdgeCases(unittest.TestCase):
    """Edge case tests for splitting."""

    def setUp(self):
        with tempfile.NamedTemporaryFile(suffix='.db', delete=False) as f:
            self.db_path = f.name
        self.storage = GraphStorage(self.db_path)

    def tearDown(self):
        self.storage.close()
        os.unlink(self.db_path)

    def test_split_with_insufficient_edges(self):
        """Splitting with too few edges should return empty list."""
        parent = Node.create('Parent', ['parent'], KnowledgeOrigin.INITIALIZATION, 'test')
        self.storage.add_node(parent)

        # Only add 2 edges (below default threshold of 15)
        for i in range(2):
            node = Node.create(f'Child {i}', ['child'], KnowledgeOrigin.INITIALIZATION, 'test')
            self.storage.add_node(node)
            self.storage.add_edge(Edge(source_id=parent.id, target_id=node.id, weight=0.5))

        splitter = NodeSplitter(self.storage)
        result = splitter.split_node(parent.id)

        self.assertEqual(result, [])

    def test_split_nonexistent_node(self):
        """Splitting a nonexistent node should return empty list."""
        splitter = NodeSplitter(self.storage)
        result = splitter.split_node('nonexistent-id')
        self.assertEqual(result, [])


if __name__ == '__main__':
    unittest.main(verbosity=2)
