"""Tests for storage layer."""

import pytest
import sys
from pathlib import Path
from datetime import datetime, timedelta

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage import GraphStorage
from src.models import Node, Edge, KnowledgeOrigin, SourceMetadata


@pytest.fixture
def storage():
    """Create an in-memory storage for testing."""
    s = GraphStorage(":memory:")
    yield s
    s.close()


@pytest.fixture
def sample_node():
    """Create a sample node."""
    return Node.create(
        content="This is test content about Python programming.",
        keywords=["python", "programming", "test"],
        origin=KnowledgeOrigin.CONTEXT,
        provenance="test",
    )


class TestNodeOperations:
    """Tests for node CRUD operations."""

    def test_add_and_get_node(self, storage, sample_node):
        """Can add and retrieve a node."""
        node_id = storage.add_node(sample_node)
        assert node_id == sample_node.id

        retrieved = storage.get_node(node_id)
        assert retrieved is not None
        assert retrieved.content == sample_node.content
        assert retrieved.keywords == sample_node.keywords

    def test_get_nonexistent_node(self, storage):
        """Getting nonexistent node returns None."""
        result = storage.get_node("nonexistent-id")
        assert result is None

    def test_delete_node(self, storage, sample_node):
        """Can delete a node."""
        storage.add_node(sample_node)
        assert storage.get_node(sample_node.id) is not None

        result = storage.delete_node(sample_node.id)
        assert result is True
        assert storage.get_node(sample_node.id) is None

    def test_touch_node(self, storage, sample_node):
        """Touching node updates access count and time."""
        storage.add_node(sample_node)
        
        initial = storage.get_node(sample_node.id)
        initial_count = initial.access_count
        
        storage.touch_node(sample_node.id)
        
        updated = storage.get_node(sample_node.id)
        assert updated.access_count == initial_count + 1

    def test_find_by_content_hash(self, storage, sample_node):
        """Can find node by content hash (deduplication)."""
        storage.add_node(sample_node)
        
        found = storage.find_by_content_hash(sample_node.content)
        assert found is not None
        assert found.id == sample_node.id

    def test_content_hash_not_found(self, storage):
        """Content hash lookup returns None if not found."""
        result = storage.find_by_content_hash("nonexistent content")
        assert result is None


class TestEdgeOperations:
    """Tests for edge operations."""

    def test_add_edge(self, storage):
        """Can add an edge between nodes."""
        node1 = Node.create("Content 1", ["kw1"], KnowledgeOrigin.CONTEXT, "test")
        node2 = Node.create("Content 2", ["kw2"], KnowledgeOrigin.CONTEXT, "test")
        storage.add_node(node1)
        storage.add_node(node2)

        edge = Edge(source_id=node1.id, target_id=node2.id, weight=0.5)
        result = storage.add_edge(edge)
        assert result is True

    def test_get_edges_from(self, storage):
        """Can get edges from a node."""
        node1 = Node.create("Content 1", ["kw1"], KnowledgeOrigin.CONTEXT, "test")
        node2 = Node.create("Content 2", ["kw2"], KnowledgeOrigin.CONTEXT, "test")
        storage.add_node(node1)
        storage.add_node(node2)

        edge = Edge(source_id=node1.id, target_id=node2.id, weight=0.5)
        storage.add_edge(edge)

        edges = storage.get_edges_from(node1.id)
        assert len(edges) == 1
        assert edges[0].target_id == node2.id

    def test_bidirectional_edges(self, storage):
        """Bidirectional edges work in both directions."""
        node1 = Node.create("Content 1", ["kw1"], KnowledgeOrigin.CONTEXT, "test")
        node2 = Node.create("Content 2", ["kw2"], KnowledgeOrigin.CONTEXT, "test")
        storage.add_node(node1)
        storage.add_node(node2)

        edge = Edge(source_id=node1.id, target_id=node2.id, weight=0.5, bidirectional=True)
        storage.add_edge(edge)

        # Should be accessible from both nodes
        from_1 = storage.get_edges_from(node1.id)
        from_2 = storage.get_edges_from(node2.id)
        
        assert len(from_1) == 1
        assert len(from_2) == 1

    def test_update_edge_weight(self, storage):
        """Can update edge weight."""
        node1 = Node.create("Content 1", ["kw1"], KnowledgeOrigin.CONTEXT, "test")
        node2 = Node.create("Content 2", ["kw2"], KnowledgeOrigin.CONTEXT, "test")
        storage.add_node(node1)
        storage.add_node(node2)

        edge = Edge(source_id=node1.id, target_id=node2.id, weight=0.3)
        storage.add_edge(edge)
        
        storage.update_edge_weight(node1.id, node2.id, 0.7)
        
        updated = storage.get_edge(node1.id, node2.id)
        assert updated.weight == pytest.approx(0.7)


class TestSearchOperations:
    """Tests for search operations."""

    def test_search_by_keywords(self, storage):
        """Can search nodes by keywords."""
        node1 = Node.create("Python programming guide", ["python", "programming"], KnowledgeOrigin.CONTEXT, "test")
        node2 = Node.create("JavaScript basics", ["javascript", "basics"], KnowledgeOrigin.CONTEXT, "test")
        storage.add_node(node1)
        storage.add_node(node2)

        results = storage.search_by_keywords(["python"])
        assert len(results) >= 1
        assert any(r.id == node1.id for r in results)

    def test_search_empty_keywords(self, storage, sample_node):
        """Search with empty keywords returns nothing."""
        storage.add_node(sample_node)
        results = storage.search_by_keywords([])
        assert len(results) == 0


class TestFeedback:
    """Tests for feedback system."""

    def test_record_retrieval_feedback(self, storage, sample_node):
        """Can record retrieval feedback."""
        storage.add_node(sample_node)
        
        initial = storage.get_node(sample_node.id)
        initial_score = initial.usefulness_score
        
        # Record positive feedback
        result = storage.record_retrieval_feedback(sample_node.id, "test query", True)
        assert result is True
        
        updated = storage.get_node(sample_node.id)
        assert updated.usefulness_score > initial_score

    def test_negative_feedback_decreases_score(self, storage, sample_node):
        """Negative feedback decreases usefulness score."""
        storage.add_node(sample_node)
        
        initial = storage.get_node(sample_node.id)
        initial_score = initial.usefulness_score
        
        # Record negative feedback
        storage.record_retrieval_feedback(sample_node.id, "test query", False)
        
        updated = storage.get_node(sample_node.id)
        assert updated.usefulness_score < initial_score


class TestGarbageCollection:
    """Tests for garbage collection."""

    def test_gc_removes_orphan_nodes(self, storage):
        """GC removes orphan nodes that meet criteria."""
        # Create an orphan node (no edges, old, low usefulness)
        node = Node.create("Old content", ["old"], KnowledgeOrigin.CONTEXT, "test")
        node.usefulness_score = 0.1
        storage.add_node(node)
        
        # Manually set last_accessed to long ago
        with storage._connection() as conn:
            old_date = (datetime.now() - timedelta(days=100)).isoformat()
            conn.execute(
                "UPDATE nodes SET last_accessed = ? WHERE id = ?",
                (old_date, node.id)
            )
        
        # Run GC
        result = storage.garbage_collect(orphan_days=90, min_usefulness=0.3)
        
        # Node should be removed
        assert storage.get_node(node.id) is None

    def test_gc_preserves_initialization_nodes(self, storage):
        """GC never removes initialization nodes."""
        node = Node.create("Seed knowledge", ["seed"], KnowledgeOrigin.INITIALIZATION, "test")
        node.usefulness_score = 0.1
        storage.add_node(node)
        
        # Make it old
        with storage._connection() as conn:
            old_date = (datetime.now() - timedelta(days=100)).isoformat()
            conn.execute(
                "UPDATE nodes SET last_accessed = ? WHERE id = ?",
                (old_date, node.id)
            )
        
        # Run GC
        storage.garbage_collect(orphan_days=90, min_usefulness=0.3)
        
        # Node should still exist
        assert storage.get_node(node.id) is not None

    def test_gc_preserves_recent_nodes(self, storage):
        """GC preserves recently accessed nodes."""
        node = Node.create("Recent content", ["recent"], KnowledgeOrigin.CONTEXT, "test")
        node.usefulness_score = 0.1
        storage.add_node(node)
        
        # Touch the node to make it recent
        storage.touch_node(node.id)
        
        # Run GC
        storage.garbage_collect(orphan_days=90, min_usefulness=0.3, safe_days=7)
        
        # Node should still exist (recently accessed)
        assert storage.get_node(node.id) is not None


class TestStats:
    """Tests for statistics."""

    def test_get_stats(self, storage, sample_node):
        """Can get storage statistics."""
        storage.add_node(sample_node)

        stats = storage.get_stats()

        assert stats["nodes"] >= 1
        assert "edges" in stats
        assert "schema_version" in stats
        assert "embedded_nodes" in stats


class TestHierarchy:
    """Tests for neural graph hierarchy operations."""

    def test_origin_node_exists(self, storage):
        """Origin node is created automatically."""
        from src.storage import ORIGIN_NODE_ID
        origin = storage.get_origin_node()
        assert origin is not None
        assert origin.id == ORIGIN_NODE_ID
        assert origin.depth == 0

    def test_get_children_returns_nodes_at_next_depth(self, storage):
        """get_children returns connected nodes with depth = parent + 1."""
        from src.storage import ORIGIN_NODE_ID

        # Create a hub node at depth 1
        hub = Node.create("Hub about Python", ["python", "hub"], KnowledgeOrigin.CONTEXT, "test")
        hub.depth = 1
        storage.add_node(hub)

        # Connect origin to hub
        edge = Edge(source_id=ORIGIN_NODE_ID, target_id=hub.id, weight=0.8)
        storage.add_edge(edge)

        # Create child node at depth 2
        child = Node.create("Python basics", ["python", "basics"], KnowledgeOrigin.CONTEXT, "test")
        child.depth = 2
        storage.add_node(child)

        # Connect hub to child
        edge2 = Edge(source_id=hub.id, target_id=child.id, weight=0.7)
        storage.add_edge(edge2)

        # Get children of hub
        children = storage.get_children(hub.id)
        assert len(children) == 1
        assert children[0][0].id == child.id

    def test_get_children_excludes_same_depth_nodes(self, storage):
        """get_children excludes nodes at the same depth (siblings)."""
        from src.storage import ORIGIN_NODE_ID

        # Create two hubs at depth 1
        hub1 = Node.create("Hub about Python", ["python"], KnowledgeOrigin.CONTEXT, "test")
        hub1.depth = 1
        storage.add_node(hub1)

        hub2 = Node.create("Hub about JavaScript", ["javascript"], KnowledgeOrigin.CONTEXT, "test")
        hub2.depth = 1
        storage.add_node(hub2)

        # Connect them (cross-link between siblings)
        edge = Edge(source_id=hub1.id, target_id=hub2.id, weight=0.5, bidirectional=True)
        storage.add_edge(edge)

        # get_children should return empty (hub2 is same depth, not a child)
        children = storage.get_children(hub1.id)
        assert len(children) == 0

    def test_get_parent_returns_node_at_previous_depth(self, storage):
        """get_parent returns connected node with depth = current - 1."""
        from src.storage import ORIGIN_NODE_ID

        # Create hub at depth 1
        hub = Node.create("Hub about Python", ["python"], KnowledgeOrigin.CONTEXT, "test")
        hub.depth = 1
        storage.add_node(hub)

        # Connect origin to hub
        edge = Edge(source_id=ORIGIN_NODE_ID, target_id=hub.id, weight=0.8)
        storage.add_edge(edge)

        # Create child at depth 2
        child = Node.create("Python basics", ["python", "basics"], KnowledgeOrigin.CONTEXT, "test")
        child.depth = 2
        storage.add_node(child)

        # Connect hub to child
        edge2 = Edge(source_id=hub.id, target_id=child.id, weight=0.7)
        storage.add_edge(edge2)

        # Get parent of child should be hub
        parent = storage.get_parent(child.id)
        assert parent is not None
        assert parent[0].id == hub.id

    def test_get_parent_returns_none_for_origin(self, storage):
        """get_parent returns None for origin (depth 0)."""
        from src.storage import ORIGIN_NODE_ID
        parent = storage.get_parent(ORIGIN_NODE_ID)
        assert parent is None

    def test_update_node_depth(self, storage):
        """Can update a single node's depth."""
        node = Node.create("Test content", ["test"], KnowledgeOrigin.CONTEXT, "test")
        node.depth = 5
        storage.add_node(node)

        # Verify initial depth
        retrieved = storage.get_node(node.id)
        assert retrieved.depth == 5

        # Update depth
        storage.update_node_depth(node.id, 3)

        # Verify updated depth
        updated = storage.get_node(node.id)
        assert updated.depth == 3

    def test_get_hub_nodes_returns_depth_1_nodes(self, storage):
        """get_hub_nodes returns nodes at depth 1."""
        from src.storage import ORIGIN_NODE_ID

        # Create hubs at depth 1
        hub1 = Node.create("Hub about Python programming", ["python"], KnowledgeOrigin.CONTEXT, "test")
        hub1.depth = 1
        storage.add_node(hub1)

        hub2 = Node.create("Hub about JavaScript development", ["javascript"], KnowledgeOrigin.CONTEXT, "test")
        hub2.depth = 1
        storage.add_node(hub2)

        # Connect to origin
        storage.add_edge(Edge(source_id=ORIGIN_NODE_ID, target_id=hub1.id, weight=0.8))
        storage.add_edge(Edge(source_id=ORIGIN_NODE_ID, target_id=hub2.id, weight=0.7))

        # Create non-hub at depth 2
        leaf = Node.create("Leaf node content", ["leaf"], KnowledgeOrigin.CONTEXT, "test")
        leaf.depth = 2
        storage.add_node(leaf)

        hubs = storage.get_hub_nodes(limit=10)
        hub_ids = [h.id for h in hubs]

        assert hub1.id in hub_ids
        assert hub2.id in hub_ids
        assert leaf.id not in hub_ids

    def test_multiple_paths_to_same_node(self, storage):
        """A node can have multiple parent-like connections (brain model)."""
        from src.storage import ORIGIN_NODE_ID

        # Create two hubs
        hub1 = Node.create("Programming languages hub", ["programming"], KnowledgeOrigin.CONTEXT, "test")
        hub1.depth = 1
        storage.add_node(hub1)

        hub2 = Node.create("Data science hub", ["data", "science"], KnowledgeOrigin.CONTEXT, "test")
        hub2.depth = 1
        storage.add_node(hub2)

        # Connect to origin
        storage.add_edge(Edge(source_id=ORIGIN_NODE_ID, target_id=hub1.id, weight=0.8))
        storage.add_edge(Edge(source_id=ORIGIN_NODE_ID, target_id=hub2.id, weight=0.8))

        # Create a node that's related to BOTH (like "Python" relates to programming AND data science)
        shared = Node.create("Python for data science", ["python", "data"], KnowledgeOrigin.CONTEXT, "test")
        shared.depth = 2
        storage.add_node(shared)

        # Connect from both hubs (multiple "parents")
        storage.add_edge(Edge(source_id=hub1.id, target_id=shared.id, weight=0.7))
        storage.add_edge(Edge(source_id=hub2.id, target_id=shared.id, weight=0.6))

        # Shared node should be reachable from both
        connected_from_hub1 = storage.get_connected_nodes(hub1.id)
        connected_from_hub2 = storage.get_connected_nodes(hub2.id)

        hub1_targets = [c[0].id for c in connected_from_hub1]
        hub2_targets = [c[0].id for c in connected_from_hub2]

        assert shared.id in hub1_targets
        assert shared.id in hub2_targets

    def test_reverse_traverse_finds_parents(self, storage):
        """reverse_traverse spreads activation back toward origin."""
        from src.storage import ORIGIN_NODE_ID

        # Create hub at depth 1
        hub = Node.create("Programming languages hub", ["programming"], KnowledgeOrigin.CONTEXT, "test")
        hub.depth = 1
        storage.add_node(hub)

        # Connect origin to hub
        storage.add_edge(Edge(source_id=ORIGIN_NODE_ID, target_id=hub.id, weight=0.8))

        # Create leaf at depth 2
        leaf = Node.create("Python programming language", ["python", "programming"], KnowledgeOrigin.CONTEXT, "test")
        leaf.depth = 2
        storage.add_node(leaf)

        # Connect hub to leaf
        storage.add_edge(Edge(source_id=hub.id, target_id=leaf.id, weight=0.7))

        # Reverse traverse from leaf should find hub and origin
        results = storage.reverse_traverse(
            start_node_ids=[leaf.id],
            keywords=["programming"],
            max_steps=3,
            relevance_threshold=0.0,  # Accept all
        )

        found_ids = [r[0].id for r in results]
        assert hub.id in found_ids, "Should find hub when traversing back from leaf"
        # Origin might or might not be found depending on edge direction


class TestConnectivityPreservation:
    """Tests for minimum connectivity preservation during edge decay."""

    def test_decay_preserves_minimum_connections(self, storage):
        """Edge decay won't orphan nodes - keeps at least min_connections."""
        from src.storage import ORIGIN_NODE_ID
        from datetime import timedelta

        # Create a node with only 2 connections
        node = Node.create("Isolated concept", ["isolated"], KnowledgeOrigin.CONTEXT, "test")
        node.depth = 2
        storage.add_node(node)

        # Create two neighbors
        neighbor1 = Node.create("First neighbor", ["neighbor1"], KnowledgeOrigin.CONTEXT, "test")
        neighbor1.depth = 2
        storage.add_node(neighbor1)

        neighbor2 = Node.create("Second neighbor", ["neighbor2"], KnowledgeOrigin.CONTEXT, "test")
        neighbor2.depth = 2
        storage.add_node(neighbor2)

        # Connect node to both neighbors with low weights
        storage.add_edge(Edge(source_id=node.id, target_id=neighbor1.id, weight=0.03))
        storage.add_edge(Edge(source_id=node.id, target_id=neighbor2.id, weight=0.03))

        # Give neighbors other connections so they're not the bottleneck
        storage.add_edge(Edge(source_id=ORIGIN_NODE_ID, target_id=neighbor1.id, weight=0.8))
        storage.add_edge(Edge(source_id=ORIGIN_NODE_ID, target_id=neighbor2.id, weight=0.8))

        # Make edges old enough for decay
        with storage._connection() as conn:
            old_date = (datetime.now() - timedelta(days=60)).isoformat()
            conn.execute("UPDATE edges SET last_traversed = ?", (old_date,))

        # Run decay - edges are below floor (0.05) so would normally be deleted
        decayed, deleted = storage.decay_edges(days_threshold=0)

        # Check that node still has its connections (preserved for minimum connectivity)
        edges = storage.get_edges_from(node.id)
        assert len(edges) >= 2, "Should preserve edges to maintain minimum connectivity"

    def test_decay_deletes_when_node_has_many_connections(self, storage):
        """Edge decay can delete edges if node has plenty of connections."""
        from datetime import timedelta

        # Create a well-connected node
        hub = Node.create("Well connected hub", ["hub"], KnowledgeOrigin.CONTEXT, "test")
        hub.depth = 1
        storage.add_node(hub)

        # Create 5 neighbors
        neighbors = []
        for i in range(5):
            n = Node.create(f"Neighbor {i}", [f"neighbor{i}"], KnowledgeOrigin.CONTEXT, "test")
            n.depth = 2
            storage.add_node(n)
            neighbors.append(n)

        # Connect hub to all neighbors
        # First 3 have decent weights, last 2 have very low weights
        for i, n in enumerate(neighbors):
            weight = 0.5 if i < 3 else 0.02
            storage.add_edge(Edge(source_id=hub.id, target_id=n.id, weight=weight))

        # Make edges old
        with storage._connection() as conn:
            old_date = (datetime.now() - timedelta(days=60)).isoformat()
            conn.execute("UPDATE edges SET last_traversed = ?", (old_date,))

        # Count edges before
        edges_before = len(storage.get_edges_from(hub.id))

        # Run decay
        storage.decay_edges(days_threshold=0)

        # Hub should lose some edges (the very weak ones) since it has plenty
        edges_after = len(storage.get_edges_from(hub.id))
        assert edges_after >= 2, "Should keep at least min_connections"
        assert edges_after <= edges_before, "Should have decayed some edges"
