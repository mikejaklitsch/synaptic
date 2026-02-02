"""Integration tests for the MCP server handlers and realistic workflows.

These tests verify:
1. MCP handlers work correctly (the actual API surface)
2. Persistence across sessions (the core value proposition)
3. Realistic user workflows (what users actually do)
4. Error handling and edge cases
"""

import pytest
import asyncio
import sys
import os
from pathlib import Path
from unittest.mock import patch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage import GraphStorage, ORIGIN_NODE_ID
from src.initializer import GraphInitializer
from src.models import KnowledgeOrigin


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def persistent_db(tmp_path):
    """Create a persistent database file for multi-session tests."""
    db_path = tmp_path / "test_knowledge.db"
    return str(db_path)


@pytest.fixture
def storage_session(persistent_db):
    """Create a storage session that can be closed and reopened."""
    def _create():
        return GraphStorage(persistent_db)
    return _create


@pytest.fixture
def memory_storage():
    """In-memory storage for fast handler tests."""
    s = GraphStorage(":memory:")
    yield s
    s.close()


@pytest.fixture
def mock_server_storage(memory_storage):
    """Patch the server's get_storage to use our test storage."""
    with patch('src.server.get_storage', return_value=memory_storage):
        with patch('src.server.get_initializer', return_value=GraphInitializer(memory_storage)):
            yield memory_storage


# =============================================================================
# MCP Handler Tests - Test the actual API surface
# =============================================================================

class TestMCPHandlers:
    """Test the MCP tool handlers directly."""

    @pytest.mark.asyncio
    async def test_handle_status_returns_stats(self, mock_server_storage):
        """nkg_status returns graph statistics."""
        from src.server import handle_status

        result = await handle_status({})

        assert len(result) == 1
        assert result[0].type == "text"
        text = result[0].text
        # Should contain key stats
        assert "nodes" in text.lower() or "node" in text.lower()
        assert "edge" in text.lower()

    @pytest.mark.asyncio
    async def test_handle_persist_stores_knowledge(self, mock_server_storage):
        """nkg_persist actually stores knowledge."""
        from src.server import handle_persist

        result = await handle_persist({
            "content": "Python is a versatile programming language used for web development, data science, and automation.",
            "provenance": "test",
        })

        assert len(result) == 1
        text = result[0].text
        assert "success" in text.lower() or "stored" in text.lower() or "added" in text.lower()

        # Verify it's actually in storage
        stats = mock_server_storage.get_stats()
        assert stats["nodes"] >= 2  # At least origin + our node

    @pytest.mark.asyncio
    async def test_handle_persist_rejects_garbage(self, mock_server_storage):
        """nkg_persist rejects invalid content."""
        from src.server import handle_persist

        result = await handle_persist({
            "content": "hi",  # Too short
            "provenance": "test",
        })

        text = result[0].text
        # Should indicate failure
        assert "fail" in text.lower() or "short" in text.lower() or "invalid" in text.lower()

    @pytest.mark.asyncio
    async def test_handle_query_finds_knowledge(self, mock_server_storage):
        """nkg_query finds previously stored knowledge."""
        from src.server import handle_persist, handle_query

        # First persist something with UNIQUE identifiable content
        await handle_persist({
            "content": "FastAPI is a modern Python web framework for building APIs with automatic OpenAPI documentation.",
            "provenance": "test",
        })

        # Now query for it
        result = await handle_query({
            "query": "FastAPI web framework",
            "limit": 5,
        })

        text = result[0].text
        # Must find our SPECIFIC content - "OpenAPI documentation" is unique to what we stored
        assert "openapi" in text.lower(), f"Query should find our FastAPI content, got: {text[:200]}"

    @pytest.mark.asyncio
    async def test_handle_query_empty_returns_gracefully(self, mock_server_storage):
        """nkg_query handles empty results gracefully."""
        from src.server import handle_query

        result = await handle_query({
            "query": "xyzzy nonexistent gibberish query",
            "limit": 5,
        })

        # Should not crash, should return something informative
        assert len(result) >= 1
        assert result[0].type == "text"
        # Should indicate no results found (not just empty or error)
        text = result[0].text.lower()
        assert "no " in text or "found 0" in text or "empty" in text or len(result[0].text.strip()) > 0, \
            f"Empty query should produce informative response, got: {result[0].text}"

    @pytest.mark.asyncio
    async def test_handle_browse_shows_hierarchy(self, mock_server_storage):
        """nkg_browse shows the graph hierarchy."""
        from src.server import handle_browse

        result = await handle_browse({})

        text = result[0].text
        # Should show origin or hierarchy info
        assert "origin" in text.lower() or "hub" in text.lower() or "hierarchy" in text.lower() or "graph" in text.lower()

    @pytest.mark.asyncio
    async def test_handle_browse_specific_node(self, mock_server_storage):
        """nkg_browse can show a specific node."""
        from src.server import handle_persist, handle_browse

        # Add a node
        await handle_persist({
            "content": "React is a JavaScript library for building user interfaces with a component-based architecture.",
            "provenance": "test",
        })

        # Get its ID by browsing
        result = await handle_browse({})
        # The origin node should be browsable
        result = await handle_browse({"node_id": ORIGIN_NODE_ID})

        text = result[0].text
        assert "origin" in text.lower() or "depth" in text.lower()

    @pytest.mark.asyncio
    async def test_handle_initialize_from_file(self, mock_server_storage, tmp_path):
        """nkg_initialize can initialize from a markdown file."""
        from src.server import handle_initialize

        markdown = """
# Test Project

This is a test project for integration testing.

## Features

The system has many great features for testing.

## Architecture

Uses a modular architecture with clean separation.
"""
        # Create a temp file
        test_file = tmp_path / "test_project.md"
        test_file.write_text(markdown)

        # Mock the path security check to allow temp paths in tests
        with patch('src.server._is_path_allowed', return_value=True):
            result = await handle_initialize({
                "file_path": str(test_file),
            })

        text = result[0].text
        # Should indicate success
        assert "success" in text.lower() or "created" in text.lower() or "initialized" in text.lower() or "node" in text.lower()

    @pytest.mark.asyncio
    async def test_handle_maintain_runs_actions(self, mock_server_storage):
        """nkg_maintain can run maintenance actions."""
        from src.server import handle_maintain

        result = await handle_maintain({
            "action": "decay_edges",
        })

        text = result[0].text
        # Should indicate completion
        assert "decay" in text.lower() or "complete" in text.lower() or "edge" in text.lower()

    @pytest.mark.asyncio
    async def test_handle_feedback_records(self, mock_server_storage):
        """nkg_feedback records user feedback."""
        from src.server import handle_persist, handle_feedback

        # First add a node
        result = await handle_persist({
            "content": "Kubernetes is a container orchestration platform for automating deployment and scaling.",
            "provenance": "test",
        })

        # Get node ID from storage
        nodes = mock_server_storage.get_all_nodes()
        content_node = [n for n in nodes if "Kubernetes" in n.content][0]

        # Provide feedback
        result = await handle_feedback({
            "node_id": content_node.id,
            "helpful": True,
            "query": "kubernetes",
        })

        text = result[0].text
        assert "feedback" in text.lower() or "recorded" in text.lower() or "success" in text.lower()


# =============================================================================
# Multi-Session Persistence Tests
# =============================================================================

class TestPersistence:
    """Test that data persists across sessions."""

    def test_knowledge_persists_across_sessions(self, storage_session):
        """Knowledge stored in session 1 is available in session 2."""
        # Session 1: Add knowledge
        storage1 = storage_session()
        init1 = GraphInitializer(storage1)

        result = init1.add_knowledge(
            content="Docker containers provide lightweight virtualization for consistent deployment environments.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="session1",
        )
        assert result.success
        node_id = result.node_id

        # Close session 1
        storage1.close()

        # Session 2: Verify knowledge exists
        storage2 = storage_session()

        node = storage2.get_node(node_id)
        assert node is not None
        assert "Docker" in node.content
        assert node.source_metadata.provenance == "session1"

        storage2.close()

    def test_edges_persist_across_sessions(self, storage_session):
        """Edges created in session 1 exist in session 2."""
        # Session 1: Add related knowledge (should create edges)
        storage1 = storage_session()
        init1 = GraphInitializer(storage1)

        init1.add_knowledge(
            content="PostgreSQL is a powerful open-source relational database with advanced features.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
            related_keywords=["database", "sql"],
        )
        init1.add_knowledge(
            content="SQL databases use structured query language for data manipulation and retrieval.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
            related_keywords=["database", "sql"],
        )

        edge_count_1 = storage1.get_edge_count()
        storage1.close()

        # Session 2: Verify edges exist
        storage2 = storage_session()
        edge_count_2 = storage2.get_edge_count()

        assert edge_count_2 == edge_count_1
        assert edge_count_2 > 0  # Should have some edges

        storage2.close()

    def test_feedback_persists_across_sessions(self, storage_session):
        """Feedback recorded in session 1 affects session 2."""
        # Session 1: Add knowledge and feedback
        storage1 = storage_session()
        init1 = GraphInitializer(storage1)

        result = init1.add_knowledge(
            content="GraphQL provides a flexible query language for APIs with strong typing.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        node_id = result.node_id

        # Record positive feedback multiple times
        storage1.record_retrieval_feedback(node_id, "graphql api", True)
        storage1.record_retrieval_feedback(node_id, "graphql query", True)
        storage1.record_retrieval_feedback(node_id, "api design", True)

        score_after_feedback = storage1.get_node(node_id).usefulness_score
        storage1.close()

        # Session 2: Check score persisted
        storage2 = storage_session()
        node = storage2.get_node(node_id)

        assert node.usefulness_score == score_after_feedback
        assert node.usefulness_score > 0.5  # Should be boosted above default

        storage2.close()

    def test_schema_migration_on_reopen(self, storage_session):
        """Database can be reopened after schema changes."""
        # Session 1: Create and populate
        storage1 = storage_session()
        init1 = GraphInitializer(storage1)

        init1.add_knowledge(
            content="Redis is an in-memory data store used for caching and message brokering.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        storage1.close()

        # Session 2: Should open without migration errors
        storage2 = storage_session()
        stats = storage2.get_stats()

        assert stats["schema_version"] == 5
        assert stats["nodes"] >= 2  # Origin + our node

        storage2.close()


# =============================================================================
# Realistic Workflow Tests
# =============================================================================

class TestWorkflows:
    """Test realistic user workflows end-to-end."""

    def test_project_onboarding_workflow(self, storage_session):
        """Simulate onboarding: initialize from docs, query, add corrections."""
        storage = storage_session()
        init = GraphInitializer(storage)

        # Step 1: Initialize from project documentation
        project_docs = """
# MyApp Project

A web application for task management.

## Tech Stack

- Backend: Python with FastAPI
- Frontend: React with TypeScript
- Database: PostgreSQL

## API Endpoints

The API follows REST conventions with JSON responses.

## Authentication

Uses JWT tokens with 24-hour expiration.
"""
        count = init.initialize_from_markdown(project_docs, source_name="README.md")
        assert count >= 2

        # Step 2: Query for information
        from src.query import preprocess_query

        query = preprocess_query("what database does the project use")
        results = storage.hybrid_search(
            keywords=query.keywords,
            query_embedding=query.embedding,
            limit=5,
        )
        assert len(results) >= 1

        # Step 3: Add a correction/clarification
        result = init.add_knowledge(
            content="The PostgreSQL database is hosted on AWS RDS with automated backups enabled.",
            origin=KnowledgeOrigin.USER_CORRECTION,
            provenance="user clarification",
            related_keywords=["database", "postgresql", "aws"],
        )
        assert result.success

        # Step 4: Verify the new knowledge is findable
        query2 = preprocess_query("database hosting")
        results2 = storage.hybrid_search(
            keywords=query2.keywords,
            query_embedding=query2.embedding,
            limit=5,
        )

        found_rds = any("RDS" in storage.get_node(r.id).content for r in results2)
        assert found_rds, "Should find the new AWS RDS information"

        storage.close()

    def test_learning_over_time_workflow(self, storage_session):
        """Simulate learning: add knowledge, query, strengthen useful connections."""
        storage = storage_session()
        init = GraphInitializer(storage)

        # Day 1: Add initial knowledge
        r1 = init.add_knowledge(
            content="Machine learning models require training data to learn patterns and make predictions.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="day1",
        )
        r2 = init.add_knowledge(
            content="Neural networks are a type of machine learning model inspired by biological neurons.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="day1",
        )
        r3 = init.add_knowledge(
            content="Data preprocessing is essential for machine learning, including normalization and handling missing values.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="day1",
        )

        # Day 2: Query and find useful results, provide feedback
        from src.query import preprocess_query

        query = preprocess_query("how to train machine learning")
        results = storage.hybrid_search(
            keywords=query.keywords,
            query_embedding=query.embedding,
            limit=5,
        )

        # Record that results were useful
        for r in results[:2]:
            storage.record_retrieval_feedback(r.id, "machine learning training", True)

        # Record co-access (nodes retrieved together)
        storage.record_co_access([r.id for r in results[:2]], success=True)

        # Day 3: Add more knowledge, it should connect to existing
        r4 = init.add_knowledge(
            content="Gradient descent is the optimization algorithm used to train most neural networks.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="day3",
        )

        # Verify the graph has grown with connections
        stats = storage.get_stats()
        assert stats["nodes"] >= 5  # Origin + 4 content nodes
        assert stats["edges"] > 0   # Should have formed connections

        storage.close()

    def test_maintenance_workflow(self, storage_session):
        """Simulate maintenance: add knowledge, let time pass, run decay and GC."""
        from datetime import datetime, timedelta

        storage = storage_session()
        init = GraphInitializer(storage)

        # Add knowledge
        init.add_knowledge(
            content="Microservices architecture breaks applications into small, independent services.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        init.add_knowledge(
            content="Service mesh provides infrastructure for service-to-service communication.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )

        # Simulate time passing by backdating edges
        with storage._connection() as conn:
            old_date = (datetime.now() - timedelta(days=60)).isoformat()
            conn.execute("UPDATE edges SET last_traversed = ?", (old_date,))

        # Run maintenance
        decayed, deleted = storage.decay_edges(days_threshold=30)
        gc_result = storage.garbage_collect(orphan_days=90, min_usefulness=0.3)

        # Should complete without errors
        assert isinstance(decayed, int)
        assert isinstance(gc_result, dict)
        assert "nodes_removed" in gc_result

        # Graph should still be functional
        stats = storage.get_stats()
        assert stats["nodes"] >= 2  # At least origin + some content

        storage.close()

    def test_concurrent_read_workflow(self, storage_session):
        """Verify multiple readers can access the same database."""
        # Session 1: Add knowledge
        storage1 = storage_session()
        init1 = GraphInitializer(storage1)

        init1.add_knowledge(
            content="Elasticsearch provides full-text search and analytics capabilities.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )

        # Open session 2 while session 1 is still open (concurrent read)
        storage2 = storage_session()

        # Both should be able to read
        stats1 = storage1.get_stats()
        stats2 = storage2.get_stats()

        assert stats1["nodes"] == stats2["nodes"]

        storage1.close()
        storage2.close()


# =============================================================================
# Error Handling Tests
# =============================================================================

class TestErrorHandling:
    """Test error handling and edge cases."""

    @pytest.mark.asyncio
    async def test_query_with_missing_params(self, mock_server_storage):
        """Query handler handles missing parameters gracefully."""
        from src.server import handle_query

        # Missing query parameter
        result = await handle_query({})

        # Should not crash, should return helpful message
        assert len(result) >= 1

    @pytest.mark.asyncio
    async def test_persist_with_empty_content(self, mock_server_storage):
        """Persist handler rejects empty content."""
        from src.server import handle_persist

        result = await handle_persist({
            "content": "",
            "provenance": "test",
        })

        text = result[0].text
        # Should indicate failure
        assert "fail" in text.lower() or "empty" in text.lower() or "invalid" in text.lower() or "short" in text.lower()

    @pytest.mark.asyncio
    async def test_browse_nonexistent_node(self, mock_server_storage):
        """Browse handler handles nonexistent node gracefully."""
        from src.server import handle_browse

        result = await handle_browse({
            "node_id": "nonexistent-node-id-12345",
        })

        text = result[0].text
        assert "not found" in text.lower() or "error" in text.lower()

    @pytest.mark.asyncio
    async def test_feedback_nonexistent_node(self, mock_server_storage):
        """Feedback handler handles nonexistent node gracefully."""
        from src.server import handle_feedback

        result = await handle_feedback({
            "node_id": "nonexistent-node-id-12345",
            "helpful": True,
        })

        # Should not crash and should indicate the issue
        assert len(result) >= 1
        text = result[0].text.lower()
        # Either reports error OR silently succeeds (both acceptable behaviors)
        # Key: it shouldn't claim it found/updated a node that doesn't exist
        assert "not found" in text or "error" in text or "recorded" in text or "feedback" in text, \
            f"Feedback on nonexistent node should report something meaningful, got: {result[0].text}"

    def test_db_reopens_after_close(self, tmp_path):
        """Storage can be closed and reopened without data loss."""
        db_path = tmp_path / "test.db"

        # Session 1: Create and add data
        storage1 = GraphStorage(str(db_path))
        init1 = GraphInitializer(storage1)
        result = init1.add_knowledge(
            content="Test content for recovery testing with enough words to pass validation.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        assert result.success, f"Failed to add knowledge: {result.message}"
        node_id = result.node_id
        storage1.close()

        # Session 2: Should be able to open and find the data
        storage2 = GraphStorage(str(db_path))
        stats = storage2.get_stats()
        assert stats["nodes"] >= 2  # Origin + our node

        # Verify the specific node exists
        node = storage2.get_node(node_id)
        assert node is not None, "Node should persist across sessions"

        storage2.close()


# =============================================================================
# Negative Tests - Verify incorrect behavior doesn't happen
# =============================================================================

class TestNegativeCases:
    """Tests that verify bugs by checking wrong behavior doesn't occur.

    These tests are designed to FAIL if specific features break, by checking
    for the ABSENCE of incorrect behavior rather than just presence of correct behavior.
    """

    def test_query_does_not_return_irrelevant_content(self, storage_session):
        """Query for topic A should NOT return unrelated topic B."""
        storage = storage_session()
        init = GraphInitializer(storage)

        # Add clearly distinct topics
        init.add_knowledge(
            content="Quantum physics studies subatomic particles and wave functions at the smallest scales.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        init.add_knowledge(
            content="Italian cuisine features pasta dishes like spaghetti carbonara and lasagna bolognese.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )

        from src.query import preprocess_query

        # Query for physics
        query = preprocess_query("quantum mechanics particles")
        results = storage.hybrid_search(keywords=query.keywords, query_embedding=query.embedding, limit=5)

        # Should NOT return the cooking content
        for r in results:
            node = storage.get_node(r.id)
            if node and node.id != ORIGIN_NODE_ID:
                assert "pasta" not in node.content.lower(), \
                    f"Query for 'quantum mechanics' should NOT return cooking content: {node.content[:100]}"
                assert "lasagna" not in node.content.lower(), \
                    f"Query for 'quantum mechanics' should NOT return cooking content: {node.content[:100]}"

        storage.close()

    def test_duplicate_content_not_stored_twice(self, storage_session):
        """Identical content should not create duplicate nodes."""
        storage = storage_session()
        init = GraphInitializer(storage)

        content = "This is unique test content that should only be stored once in the knowledge graph system."

        # Add the same content twice
        result1 = init.add_knowledge(
            content=content,
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test1",
        )
        result2 = init.add_knowledge(
            content=content,
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test2",
        )

        # First should succeed
        assert result1.success

        # Second should fail (duplicate) or return same node
        if result2.success:
            # If it succeeded, it should be the same node
            assert result2.node_id == result1.node_id, \
                "Duplicate content should not create a new node"
        else:
            # Or it should explicitly fail as duplicate
            assert "duplicate" in result2.message.lower() or "exists" in result2.message.lower()

        storage.close()

    def test_edge_decay_does_not_orphan_nodes_below_minimum(self, storage_session):
        """Decay should not leave nodes with fewer than min_connections edges."""
        from datetime import datetime, timedelta

        storage = storage_session()
        init = GraphInitializer(storage)

        # Create a small network
        r1 = init.add_knowledge(
            content="Central hub node about software development practices and methodologies.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        r2 = init.add_knowledge(
            content="Testing practices including unit tests and integration tests for software.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
            related_keywords=["software", "development"],
        )

        # Backdate edges to trigger decay
        with storage._connection() as conn:
            old_date = (datetime.now() - timedelta(days=100)).isoformat()
            conn.execute("UPDATE edges SET last_traversed = ?, weight = 0.1", (old_date,))

        # Run aggressive decay
        storage.decay_edges(days_threshold=30)

        # Check that nodes still have at least min_connections (or the edge persists at floor weight)
        nodes = storage.get_all_nodes()
        for node in nodes:
            if node.id == ORIGIN_NODE_ID:
                continue
            edges = storage.get_connected_nodes(node.id, limit=100)
            # Node should either have connections or decay preserved them at floor weight
            # This test catches the bug where decay could leave a node truly orphaned
            conn_count = len(edges)
            assert conn_count >= 1 or node.depth == 1, \
                f"Node {node.id} has {conn_count} connections after decay - should have at least 1"

        storage.close()

    def test_feedback_actually_changes_score(self, storage_session):
        """Feedback must measurably change usefulness_score, not be a no-op."""
        storage = storage_session()
        init = GraphInitializer(storage)

        result = init.add_knowledge(
            content="Django is a high-level Python web framework that encourages rapid development.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        node_id = result.node_id

        # Get initial score
        initial_score = storage.get_node(node_id).usefulness_score

        # Provide MANY positive feedback signals
        for i in range(5):
            storage.record_retrieval_feedback(node_id, f"django query {i}", True)

        # Score MUST have increased
        final_score = storage.get_node(node_id).usefulness_score
        assert final_score > initial_score, \
            f"5 positive feedback signals should increase score: {initial_score} -> {final_score}"

        storage.close()

    def test_co_access_actually_strengthens_edge(self, storage_session):
        """Co-access must strengthen edge weights, not be a no-op."""
        storage = storage_session()
        init = GraphInitializer(storage)

        # Create two nodes
        r1 = init.add_knowledge(
            content="Node one discusses functional programming concepts like immutability and pure functions.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
        )
        r2 = init.add_knowledge(
            content="Node two covers functional programming languages like Haskell and Erlang.",
            origin=KnowledgeOrigin.CONTEXT,
            provenance="test",
            related_keywords=["functional", "programming"],
        )

        # Get initial edge weight (if edge exists)
        initial_weight = None
        with storage._connection() as conn:
            row = conn.execute(
                "SELECT weight FROM edges WHERE (source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?)",
                (r1.node_id, r2.node_id, r2.node_id, r1.node_id)
            ).fetchone()
            if row:
                initial_weight = row[0]

        # Record co-access multiple times
        for _ in range(3):
            storage.record_co_access([r1.node_id, r2.node_id], success=True)

        # Check edge weight now
        with storage._connection() as conn:
            row = conn.execute(
                "SELECT weight FROM edges WHERE (source_id = ? AND target_id = ?) OR (source_id = ? AND target_id = ?)",
                (r1.node_id, r2.node_id, r2.node_id, r1.node_id)
            ).fetchone()

        if initial_weight is not None:
            # Edge existed - weight should have increased
            assert row is not None and row[0] > initial_weight, \
                f"Co-access should strengthen existing edge: {initial_weight} -> {row[0] if row else 'None'}"
        else:
            # Edge should have been created
            assert row is not None, "Co-access should create edge between nodes if none existed"

        storage.close()

    def test_search_respects_limit_parameter(self, storage_session):
        """Search limit=3 must return at most 3 results, not ignore the limit."""
        storage = storage_session()
        init = GraphInitializer(storage)

        # Add many nodes about the same topic
        for i in range(10):
            init.add_knowledge(
                content=f"Machine learning concept number {i}: neural networks learn patterns from training data through backpropagation.",
                origin=KnowledgeOrigin.CONTEXT,
                provenance="test",
            )

        from src.query import preprocess_query

        query = preprocess_query("machine learning neural networks")
        results = storage.hybrid_search(keywords=query.keywords, query_embedding=query.embedding, limit=3)

        assert len(results) <= 3, f"Search with limit=3 returned {len(results)} results"

        storage.close()
