"""SQLite storage layer for the neural knowledge graph.

This module implements the "brain structure" - the persistent storage that
holds the neural network of knowledge. Think of it as the physical neurons
and synapses that make up the memory system.

Key concepts:
- **Nodes** are like neurons - they hold knowledge and have activation potential
- **Edges** are like synapses - weighted connections that strengthen with use
- **Origin** is like the thalamus - the entry point for all queries
- **Hubs** are like brain regions - highly connected topic organizers
- **Depth** is distance from origin, not tree level (multiple paths allowed)

Brain-like behaviors:
- **Hebbian learning**: Edges strengthen when nodes are accessed together
- **Synaptic decay**: Unused connections weaken over time
- **Priming**: Recently accessed nodes activate more easily
- **Spreading activation**: Queries ripple outward from origin
- **Multiple pathways**: Same concept reachable from different directions

The graph is NOT a tree - it's an associative network where concepts exist
at intersections of multiple domains (like "Python" relating to both
"programming" and "data science").
"""

import sqlite3
import json
import math
import difflib
import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional
from contextlib import contextmanager

from .models import (
    Node, Edge, NodeMetadata, NodeSummary, VersionedContent,
    SourceMetadata, KnowledgeOrigin
)
from . import embeddings
from .config import get_config

# Module logger
logger = logging.getLogger(__name__)

# Schema version - increment when making breaking changes
SCHEMA_VERSION = 5

# The origin node - the "thalamus" of the knowledge graph.
# All queries enter here and activation spreads outward.
# Think of it as sensory input entering the brain.
ORIGIN_NODE_ID = "00000000-0000-0000-0000-000000000000"


class GraphStorage:
    """SQLite-backed storage for the neural knowledge graph.

    This class manages the "physical structure" of the brain - storing nodes
    (neurons), edges (synapses), and implementing the learning mechanisms
    that allow the graph to evolve with use.

    Key operations:
    - **Node CRUD**: Create, read, update, delete knowledge units
    - **Edge management**: Create and strengthen synaptic connections
    - **Spreading activation**: Forward and reverse traversal from origin
    - **Hebbian learning**: Strengthen edges when nodes co-activate
    - **Synaptic pruning**: Decay unused edges over time
    - **Hub management**: Promote highly-connected nodes to hub status
    """

    def __init__(self, db_path: str | Path):
        self.db_path = str(db_path)  # Keep as string for :memory: support
        self._is_memory = self.db_path == ':memory:'

        # For file-based DBs, ensure parent directory exists
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        # For :memory: databases, keep a persistent connection
        # Use check_same_thread=False for async compatibility (server uses thread pool)
        self._persistent_conn: Optional[sqlite3.Connection] = None
        if self._is_memory:
            self._persistent_conn = sqlite3.connect(':memory:', check_same_thread=False)
            self._persistent_conn.row_factory = sqlite3.Row
            self._persistent_conn.execute("PRAGMA foreign_keys = ON")

        self._init_db()
        # Cache for effective_level to avoid redundant computation during traversal
        self._effective_level_cache: dict[str, float] = {}
        # Track if embeddings need reindexing (model changed)
        self._embeddings_stale = False
        self._check_embedding_model_version()

    def close(self):
        """Close persistent connection (for :memory: databases)."""
        if self._persistent_conn:
            self._persistent_conn.close()
            self._persistent_conn = None

    def _invalidate_level_cache(self, node_id: str | None = None):
        """Invalidate effective_level cache for a node or all nodes."""
        if node_id:
            self._effective_level_cache.pop(node_id, None)
        else:
            self._effective_level_cache.clear()

    @contextmanager
    def _connection(self):
        if self._persistent_conn:
            yield self._persistent_conn
            self._persistent_conn.commit()
        else:
            conn = sqlite3.connect(self.db_path)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            try:
                yield conn
                conn.commit()
            finally:
                conn.close()

    def _init_db(self):
        """Initialize database schema with versioning."""
        with self._connection() as conn:
            # Create meta table for schema version
            conn.execute("""
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT
                )
            """)

            # Check current schema version
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'schema_version'"
            ).fetchone()
            current_version = int(row[0]) if row else 0

            if current_version < SCHEMA_VERSION:
                self._migrate(conn, current_version, SCHEMA_VERSION)
                conn.execute(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES ('schema_version', ?)",
                    (str(SCHEMA_VERSION),)
                )
                logger.info(f"Migrated schema from v{current_version} to v{SCHEMA_VERSION}")

    def _migrate(self, conn: sqlite3.Connection, from_version: int, to_version: int):
        """Run schema migrations."""
        if from_version < 1:
            # Initial schema (v0 -> v1)
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS nodes (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    keywords TEXT NOT NULL,
                    source_origin TEXT NOT NULL,
                    source_provenance TEXT NOT NULL,
                    source_confidence REAL DEFAULT 1.0,
                    created_at TEXT NOT NULL,
                    last_accessed TEXT NOT NULL,
                    access_count INTEGER DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS node_history (
                    id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    content_or_delta TEXT NOT NULL,
                    is_base INTEGER DEFAULT 0,
                    timestamp TEXT NOT NULL,
                    superseded_by TEXT,
                    reason TEXT,
                    FOREIGN KEY (node_id) REFERENCES nodes(id)
                );

                CREATE TABLE IF NOT EXISTS edges (
                    source_id TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    weight REAL NOT NULL,
                    relationship_type TEXT DEFAULT 'related_to',
                    bidirectional INTEGER DEFAULT 1,
                    created_at TEXT NOT NULL,
                    last_traversed TEXT NOT NULL,
                    PRIMARY KEY (source_id, target_id),
                    FOREIGN KEY (source_id) REFERENCES nodes(id),
                    FOREIGN KEY (target_id) REFERENCES nodes(id)
                );

                CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
                CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
                CREATE INDEX IF NOT EXISTS idx_node_history_node ON node_history(node_id);
            """)

        if from_version < 2:
            # v1 -> v2: Add embeddings and validation
            # Check if columns already exist (for safety)
            cursor = conn.execute("PRAGMA table_info(nodes)")
            existing_cols = {row[1] for row in cursor.fetchall()}

            if 'embedding' not in existing_cols:
                conn.execute("ALTER TABLE nodes ADD COLUMN embedding BLOB")
            if 'validated' not in existing_cols:
                conn.execute("ALTER TABLE nodes ADD COLUMN validated INTEGER DEFAULT 0")
            if 'content_hash' not in existing_cols:
                conn.execute("ALTER TABLE nodes ADD COLUMN content_hash TEXT")

            # Create index for content_hash (deduplication)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nodes_content_hash ON nodes(content_hash)"
            )

        if from_version < 3:
            # v2 -> v3: Add feedback system
            cursor = conn.execute("PRAGMA table_info(nodes)")
            existing_cols = {row[1] for row in cursor.fetchall()}

            if 'retrieval_count' not in existing_cols:
                conn.execute("ALTER TABLE nodes ADD COLUMN retrieval_count INTEGER DEFAULT 0")
            if 'usefulness_score' not in existing_cols:
                conn.execute("ALTER TABLE nodes ADD COLUMN usefulness_score REAL DEFAULT 0.5")

            # Create feedback table
            conn.execute("""
                CREATE TABLE IF NOT EXISTS retrieval_feedback (
                    id TEXT PRIMARY KEY,
                    node_id TEXT NOT NULL,
                    query_hash TEXT NOT NULL,
                    helpful INTEGER NOT NULL,
                    timestamp TEXT NOT NULL,
                    FOREIGN KEY (node_id) REFERENCES nodes(id)
                )
            """)
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_node ON retrieval_feedback(node_id)"
            )

        if from_version < 4:
            # v3 -> v4: Add embedding model versioning
            # The model signature is stored in the meta table
            # (no schema changes needed, just record current model on first use)
            pass

        if from_version < 5:
            # v4 -> v5: Add hierarchical graph structure with origin node
            # Add depth column to track distance from origin
            cursor = conn.execute("PRAGMA table_info(nodes)")
            existing_cols = {row[1] for row in cursor.fetchall()}

            if 'depth' not in existing_cols:
                conn.execute("ALTER TABLE nodes ADD COLUMN depth INTEGER DEFAULT NULL")

            # Create the origin node if it doesn't exist
            origin_exists = conn.execute(
                "SELECT 1 FROM nodes WHERE id = ?", (ORIGIN_NODE_ID,)
            ).fetchone()

            if not origin_exists:
                now = datetime.now().isoformat()
                conn.execute("""
                    INSERT INTO nodes (
                        id, content, keywords, source_origin, source_provenance,
                        source_confidence, created_at, last_accessed, access_count,
                        validated, retrieval_count, usefulness_score, depth
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    ORIGIN_NODE_ID,
                    "This is the origin node - the center of the knowledge graph. "
                    "All knowledge connects through this point.",
                    json.dumps(["origin", "root", "center", "knowledge", "graph"]),
                    KnowledgeOrigin.INITIALIZATION.value,
                    "system:origin",
                    1.0,
                    now,
                    now,
                    0,
                    1,  # validated
                    0,  # retrieval_count
                    1.0,  # usefulness_score (max for origin)
                    0,  # depth = 0 for origin
                ))
                logger.info("Created origin node for hierarchical graph")

            # Index on depth for efficient hierarchy queries
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_nodes_depth ON nodes(depth)"
            )

    def _check_embedding_model_version(self):
        """Check if stored embeddings match current model version."""
        if not embeddings.is_available():
            return

        current_signature = embeddings.get_model_signature()

        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'embedding_model'"
            ).fetchone()

            if row is None:
                # No model recorded yet - check if there are any embeddings
                has_embeddings = conn.execute(
                    "SELECT 1 FROM nodes WHERE embedding IS NOT NULL LIMIT 1"
                ).fetchone()

                if has_embeddings:
                    # Existing embeddings but unknown model - mark as stale
                    logger.warning(
                        "Found embeddings but no model signature recorded. "
                        "Consider running reindex_embeddings."
                    )
                    self._embeddings_stale = True
                else:
                    # No embeddings yet, record current model
                    conn.execute(
                        "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_model', ?)",
                        (current_signature,)
                    )
            else:
                stored_signature = row[0]
                if stored_signature != current_signature:
                    logger.warning(
                        f"Embedding model changed from '{stored_signature}' to '{current_signature}'. "
                        f"Run reindex_embeddings to update stored embeddings."
                    )
                    self._embeddings_stale = True

    @property
    def embeddings_stale(self) -> bool:
        """Check if embeddings need reindexing due to model change."""
        return self._embeddings_stale

    def get_embedding_model_version(self) -> str | None:
        """Get the stored embedding model signature."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT value FROM meta WHERE key = 'embedding_model'"
            ).fetchone()
            return row[0] if row else None

    def update_embedding_model_version(self, signature: str):
        """Update the stored embedding model signature."""
        with self._connection() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES ('embedding_model', ?)",
                (signature,)
            )
        self._embeddings_stale = False

    def reindex_embeddings(self, batch_size: int = 50) -> dict:
        """
        Regenerate all embeddings with the current model.

        Call this after changing the embedding model to update stored embeddings.
        Returns dict with stats: updated, failed, skipped.
        """
        if not embeddings.is_available():
            logger.warning("Embeddings not available, cannot reindex")
            return {"updated": 0, "failed": 0, "skipped": 0}

        current_signature = embeddings.get_model_signature()
        updated = 0
        failed = 0
        skipped = 0

        with self._connection() as conn:
            rows = conn.execute("SELECT id, content FROM nodes").fetchall()

        for i in range(0, len(rows), batch_size):
            batch = rows[i:i + batch_size]
            texts = [row["content"] for row in batch]

            try:
                batch_embeddings = embeddings.encode_batch(texts)
                if batch_embeddings is None:
                    failed += len(batch)
                    continue

                for row, emb in zip(batch, batch_embeddings):
                    if self.update_node_embedding(row["id"], emb):
                        updated += 1
                    else:
                        failed += 1

            except Exception as e:
                logger.error(f"Failed to encode batch: {e}")
                failed += len(batch)

        # Update model version
        self.update_embedding_model_version(current_signature)

        logger.info(
            f"Reindexed embeddings: {updated} updated, {failed} failed, {skipped} skipped"
        )

        return {"updated": updated, "failed": failed, "skipped": skipped}

    # ==================== Node Operations ====================

    def add_node(self, node: Node) -> str:
        """Add a node to the graph. Returns node ID."""
        import hashlib

        # Compute content hash for deduplication
        content_hash = hashlib.sha256(node.content.encode()).hexdigest()[:32]

        # Serialize embedding if present
        embedding_bytes = None
        if node.embedding is not None:
            embedding_bytes = embeddings.embedding_to_bytes(node.embedding)

        with self._connection() as conn:
            conn.execute("""
                INSERT INTO nodes (
                    id, content, keywords, source_origin, source_provenance,
                    source_confidence, created_at, last_accessed, access_count,
                    embedding, validated, content_hash, retrieval_count, usefulness_score, depth
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                node.id,
                node.content,
                json.dumps(node.keywords),
                node.source_metadata.origin.value,
                node.source_metadata.provenance,
                node.source_metadata.confidence,
                node.created_at.isoformat(),
                node.last_accessed.isoformat(),
                node.access_count,
                embedding_bytes,
                1 if node.validated else 0,
                content_hash,
                node.retrieval_count,
                node.usefulness_score,
                node.depth,
            ))
        logger.debug(f"Added node {node.id[:8]}... with {len(node.keywords)} keywords")
        return node.id

    def get_node(self, node_id: str) -> Optional[Node]:
        """Retrieve a node by ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not row:
                return None

            return self._row_to_node(row)

    def find_by_content_hash(self, content: str) -> Optional[Node]:
        """Find a node by content hash (for deduplication)."""
        import hashlib
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:32]

        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM nodes WHERE content_hash = ?", (content_hash,)
            ).fetchone()

            if not row:
                return None

            return self._row_to_node(row)

    def find_similar_by_embedding(
        self,
        query_embedding,
        threshold: float = 0.5,
        limit: int = 10,
        exclude_ids: set[str] = None,
    ) -> list[tuple[Node, float]]:
        """
        Find nodes similar to a query embedding.

        Returns list of (node, similarity_score) tuples.
        Uses NumPy batch operations for efficient similarity computation.
        """
        if query_embedding is None:
            return []

        exclude_ids = exclude_ids or set()

        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM nodes WHERE embedding IS NOT NULL"
            ).fetchall()

        # Filter excluded IDs and collect valid rows
        valid_rows = [row for row in rows if row["id"] not in exclude_ids]

        if not valid_rows:
            return []

        # Batch extract embeddings and compute similarities using NumPy
        node_embeddings = [
            embeddings.bytes_to_embedding(row["embedding"])
            for row in valid_rows
        ]

        # Use optimized batch similarity
        similarities = embeddings.cosine_similarity_batch(query_embedding, node_embeddings)

        # Filter by threshold and pair with rows
        candidates = []
        for row, similarity in zip(valid_rows, similarities):
            if similarity >= threshold:
                candidates.append((row, similarity))

        # Sort by similarity descending
        candidates.sort(key=lambda x: x[1], reverse=True)

        # Convert top results to nodes (lazy conversion)
        results = []
        for row, similarity in candidates[:limit]:
            results.append((self._row_to_node(row), similarity))

        return results

    def update_node_embedding(self, node_id: str, embedding) -> bool:
        """Update a node's embedding."""
        if embedding is None:
            return False

        embedding_bytes = embeddings.embedding_to_bytes(embedding)

        with self._connection() as conn:
            result = conn.execute(
                "UPDATE nodes SET embedding = ? WHERE id = ?",
                (embedding_bytes, node_id)
            )
            return result.rowcount > 0

    def update_node_content(self, node_id: str, new_content: str, reason: str = "") -> bool:
        """Update node content, preserving history using delta storage."""
        import hashlib

        with self._connection() as conn:
            row = conn.execute(
                "SELECT id, content FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not row:
                return False

            old_content = row["content"]

            # Check if this node has any history yet
            history_exists = conn.execute(
                "SELECT 1 FROM node_history WHERE node_id = ? LIMIT 1", (node_id,)
            ).fetchone()

            import uuid
            history_id = str(uuid.uuid4())
            now = datetime.now().isoformat()

            if not history_exists:
                conn.execute("""
                    INSERT INTO node_history (id, node_id, content_or_delta, is_base, timestamp, reason)
                    VALUES (?, ?, ?, 1, ?, ?)
                """, (history_id, node_id, old_content, now, reason))
            else:
                delta = self._compute_delta(new_content, old_content)
                conn.execute("""
                    INSERT INTO node_history (id, node_id, content_or_delta, is_base, timestamp, reason)
                    VALUES (?, ?, ?, 0, ?, ?)
                """, (history_id, node_id, delta, now, reason))

            # Update content and hash
            content_hash = hashlib.sha256(new_content.encode()).hexdigest()[:32]
            conn.execute("""
                UPDATE nodes SET content = ?, content_hash = ?, last_accessed = ? WHERE id = ?
            """, (new_content, content_hash, now, node_id))

            return True

    def _compute_delta(self, from_content: str, to_content: str) -> str:
        """Compute a delta using SequenceMatcher opcodes."""
        from_lines = from_content.splitlines(keepends=True)
        to_lines = to_content.splitlines(keepends=True)

        matcher = difflib.SequenceMatcher(None, from_lines, to_lines)
        ops = []

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == 'equal':
                ops.append(['=', i1, i2])
            elif tag == 'replace':
                ops.append(['r', i1, i2, to_lines[j1:j2]])
            elif tag == 'delete':
                ops.append(['d', i1, i2])
            elif tag == 'insert':
                ops.append(['i', i1, to_lines[j1:j2]])

        return json.dumps(ops)

    def _apply_delta(self, content: str, delta: str) -> str:
        """Apply a delta to reconstruct the target content."""
        if not delta or not delta.strip():
            return content

        try:
            ops = json.loads(delta)
        except json.JSONDecodeError:
            logger.warning("Delta JSON decode failed, returning original content")
            return content

        if not isinstance(ops, list):
            logger.warning("Delta is not a list, returning original content")
            return content

        from_lines = content.splitlines(keepends=True)
        result_lines = []

        try:
            for op in ops:
                if not isinstance(op, list) or len(op) < 1:
                    continue

                tag = op[0]
                if tag == '=':
                    if len(op) >= 3:
                        _, i1, i2 = op[:3]
                        i1 = max(0, min(i1, len(from_lines)))
                        i2 = max(i1, min(i2, len(from_lines)))
                        result_lines.extend(from_lines[i1:i2])
                elif tag == 'r':
                    if len(op) >= 4:
                        _, i1, i2, new_lines = op[:4]
                        if isinstance(new_lines, list):
                            result_lines.extend(new_lines)
                elif tag == 'd':
                    pass
                elif tag == 'i':
                    if len(op) >= 3:
                        _, i1, new_lines = op[:3]
                        if isinstance(new_lines, list):
                            result_lines.extend(new_lines)

            return ''.join(result_lines)

        except (TypeError, ValueError, IndexError) as e:
            logger.warning(f"Delta application failed: {e}, returning original content")
            return content

    def delete_node(self, node_id: str) -> bool:
        """Delete a node and its edges."""
        with self._connection() as conn:
            connected = conn.execute(
                "SELECT DISTINCT source_id, target_id FROM edges WHERE source_id = ? OR target_id = ?",
                (node_id, node_id)
            ).fetchall()
            connected_ids = set()
            for row in connected:
                connected_ids.add(row["source_id"])
                connected_ids.add(row["target_id"])
            connected_ids.discard(node_id)

            conn.execute("DELETE FROM edges WHERE source_id = ? OR target_id = ?",
                        (node_id, node_id))
            conn.execute("DELETE FROM node_history WHERE node_id = ?", (node_id,))
            result = conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))

            self._invalidate_level_cache(node_id)
            for cid in connected_ids:
                self._invalidate_level_cache(cid)

            return result.rowcount > 0

    def touch_node(self, node_id: str):
        """Update last_accessed and increment access_count."""
        with self._connection() as conn:
            conn.execute("""
                UPDATE nodes
                SET last_accessed = ?, access_count = access_count + 1
                WHERE id = ?
            """, (datetime.now().isoformat(), node_id))
        self._invalidate_level_cache(node_id)

    def record_retrieval(self, node_id: str):
        """Record that a node was retrieved in a query."""
        with self._connection() as conn:
            conn.execute("""
                UPDATE nodes
                SET retrieval_count = retrieval_count + 1
                WHERE id = ?
            """, (node_id,))

    def record_retrieval_feedback(
        self,
        node_id: str,
        query: str,
        helpful: bool,
    ) -> bool:
        """
        Record feedback about whether a retrieved node was helpful.

        Updates the node's usefulness_score based on the feedback pattern.
        Positive feedback increases score, negative decreases it.

        The score uses exponential moving average to weight recent feedback more.
        """
        import hashlib
        import uuid

        query_hash = hashlib.sha256(query.encode()).hexdigest()[:16]
        feedback_id = str(uuid.uuid4())
        now = datetime.now().isoformat()

        with self._connection() as conn:
            # Record the feedback
            conn.execute("""
                INSERT INTO retrieval_feedback (id, node_id, query_hash, helpful, timestamp)
                VALUES (?, ?, ?, ?, ?)
            """, (feedback_id, node_id, query_hash, 1 if helpful else 0, now))

            # Get current usefulness score
            row = conn.execute(
                "SELECT usefulness_score FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not row:
                return False

            current_score = row[0] or 0.5

            # Update score using exponential moving average
            # Alpha determines how much weight recent feedback gets
            alpha = 0.2
            new_value = 1.0 if helpful else 0.0
            new_score = alpha * new_value + (1 - alpha) * current_score

            # Clamp to [0.1, 0.9] to prevent extreme values
            new_score = max(0.1, min(0.9, new_score))

            conn.execute("""
                UPDATE nodes SET usefulness_score = ? WHERE id = ?
            """, (new_score, node_id))

            logger.debug(
                f"Feedback for {node_id[:8]}: {'helpful' if helpful else 'not helpful'}, "
                f"score {current_score:.2f} -> {new_score:.2f}"
            )

        return True

    def get_node_history(self, node_id: str) -> list[VersionedContent]:
        """Get version history for a node."""
        with self._connection() as conn:
            node_row = conn.execute(
                "SELECT content FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not node_row:
                return []

            current_content = node_row["content"]

            rows = conn.execute("""
                SELECT * FROM node_history
                WHERE node_id = ?
                ORDER BY timestamp DESC
            """, (node_id,)).fetchall()

            if not rows:
                return []

            results = []
            reconstructed_content = current_content
            last_good_content = current_content

            for row in rows:
                try:
                    is_base = bool(row["is_base"]) if "is_base" in row.keys() else False

                    if is_base:
                        reconstructed_content = row["content_or_delta"]
                        last_good_content = reconstructed_content
                    else:
                        delta = row["content_or_delta"]
                        new_content = self._apply_delta(reconstructed_content, delta)
                        reconstructed_content = new_content
                        last_good_content = reconstructed_content

                    results.append(VersionedContent(
                        id=row["id"],
                        content=reconstructed_content,
                        timestamp=datetime.fromisoformat(row["timestamp"]),
                        superseded_by=row["superseded_by"],
                        reason=row["reason"] or "",
                    ))

                except Exception as e:
                    logger.warning(f"History reconstruction failed for entry {row['id']}: {e}")
                    results.append(VersionedContent(
                        id=row["id"],
                        content=f"[Reconstruction failed: {e}]",
                        timestamp=datetime.fromisoformat(row["timestamp"]),
                        superseded_by=row["superseded_by"],
                        reason=row["reason"] or "",
                    ))
                    reconstructed_content = last_good_content

            return results

    # ==================== Edge Operations ====================

    def _canonical_edge_ids(self, id1: str, id2: str) -> tuple[str, str]:
        """Return IDs in canonical order for consistent storage."""
        return (id1, id2) if id1 <= id2 else (id2, id1)

    def add_edge(self, edge: Edge) -> bool:
        """Add an edge between nodes."""
        with self._connection() as conn:
            try:
                if edge.bidirectional:
                    source, target = self._canonical_edge_ids(edge.source_id, edge.target_id)
                else:
                    source, target = edge.source_id, edge.target_id

                weight = max(0.0, min(1.0, edge.weight))
                if weight != edge.weight:
                    logger.warning(f"Edge weight {edge.weight} clamped to {weight}")

                conn.execute("""
                    INSERT OR REPLACE INTO edges (
                        source_id, target_id, weight, relationship_type,
                        bidirectional, created_at, last_traversed
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """, (
                    source,
                    target,
                    weight,
                    edge.relationship_type,
                    1 if edge.bidirectional else 0,
                    edge.created_at.isoformat(),
                    edge.last_traversed.isoformat(),
                ))

                self._invalidate_level_cache(edge.source_id)
                self._invalidate_level_cache(edge.target_id)

                logger.debug(f"Added edge {source[:8]}...→{target[:8]}... weight={weight:.2f}")
                return True
            except sqlite3.IntegrityError:
                logger.debug(f"Edge already exists: {edge.source_id[:8]}...→{edge.target_id[:8]}...")
                return False

    def get_edges_from(self, node_id: str) -> list[Edge]:
        """Get all edges connected to a node."""
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT *,
                    CASE WHEN source_id = ? THEN target_id ELSE source_id END as other_node
                FROM edges
                WHERE source_id = ? OR (target_id = ? AND bidirectional = 1)
            """, (node_id, node_id, node_id)).fetchall()

            edges = []
            for row in rows:
                edge = self._row_to_edge(row)
                if edge.source_id != node_id and edge.bidirectional:
                    edge = Edge(
                        source_id=edge.target_id,
                        target_id=edge.source_id,
                        weight=edge.weight,
                        relationship_type=edge.relationship_type,
                        bidirectional=edge.bidirectional,
                        created_at=edge.created_at,
                        last_traversed=edge.last_traversed,
                    )
                edges.append(edge)

            return edges

    def get_edge(self, source_id: str, target_id: str) -> Optional[Edge]:
        """Get a specific edge."""
        with self._connection() as conn:
            canonical_src, canonical_tgt = self._canonical_edge_ids(source_id, target_id)
            row = conn.execute("""
                SELECT * FROM edges WHERE source_id = ? AND target_id = ?
            """, (canonical_src, canonical_tgt)).fetchone()

            if not row:
                row = conn.execute("""
                    SELECT * FROM edges WHERE source_id = ? AND target_id = ?
                """, (source_id, target_id)).fetchone()

            return self._row_to_edge(row) if row else None

    def update_edge_weight(self, source_id: str, target_id: str, new_weight: float):
        """Update an edge's weight."""
        new_weight = max(0.0, min(1.0, new_weight))

        with self._connection() as conn:
            canonical_src, canonical_tgt = self._canonical_edge_ids(source_id, target_id)
            result = conn.execute("""
                UPDATE edges SET weight = ?, last_traversed = ?
                WHERE source_id = ? AND target_id = ?
            """, (new_weight, datetime.now().isoformat(), canonical_src, canonical_tgt))

            if result.rowcount == 0:
                conn.execute("""
                    UPDATE edges SET weight = ?, last_traversed = ?
                    WHERE source_id = ? AND target_id = ?
                """, (new_weight, datetime.now().isoformat(), source_id, target_id))

            self._invalidate_level_cache(source_id)
            self._invalidate_level_cache(target_id)

    def touch_edge(self, source_id: str, target_id: str):
        """Update edge's last_traversed timestamp."""
        with self._connection() as conn:
            canonical_src, canonical_tgt = self._canonical_edge_ids(source_id, target_id)
            result = conn.execute("""
                UPDATE edges SET last_traversed = ?
                WHERE source_id = ? AND target_id = ?
            """, (datetime.now().isoformat(), canonical_src, canonical_tgt))

            if result.rowcount == 0:
                conn.execute("""
                    UPDATE edges SET last_traversed = ?
                    WHERE source_id = ? AND target_id = ?
                """, (datetime.now().isoformat(), source_id, target_id))

    def delete_edge(self, source_id: str, target_id: str):
        """Delete an edge between two nodes."""
        with self._connection() as conn:
            canonical_src, canonical_tgt = self._canonical_edge_ids(source_id, target_id)
            conn.execute(
                "DELETE FROM edges WHERE source_id = ? AND target_id = ?",
                (canonical_src, canonical_tgt)
            )
            conn.execute(
                "DELETE FROM edges WHERE source_id = ? AND target_id = ?",
                (source_id, target_id)
            )

            self._invalidate_level_cache(source_id)
            self._invalidate_level_cache(target_id)

    def record_co_access(
        self,
        node_ids: list[str],
        success: bool = True,
        boost: float = None,
    ):
        """
        Hebbian learning: "Neurons that fire together wire together."

        When nodes are retrieved together in a query, strengthen the connections
        between them. This is the core learning mechanism - the graph evolves
        based on actual usage patterns, not just initial content similarity.

        If the query was unsuccessful (negative feedback), weaken the connections
        instead - the association wasn't useful.

        Args:
            node_ids: List of node IDs that activated together
            success: True = strengthen synapses, False = weaken them
            boost: Override default synaptic potentiation value
        """
        config = get_config().edges

        if boost is None:
            boost = config.co_access_boost if success else -config.co_access_decay_on_failure

        unique_ids = list(dict.fromkeys(node_ids))
        if len(unique_ids) < 2:
            return

        with self._connection() as conn:
            now = datetime.now().isoformat()

            for i, id1 in enumerate(unique_ids):
                for id2 in unique_ids[i + 1:]:
                    source, target = self._canonical_edge_ids(id1, id2)

                    if success:
                        # Strengthen or create edge
                        conn.execute("""
                            INSERT INTO edges (
                                source_id, target_id, weight, relationship_type,
                                bidirectional, created_at, last_traversed
                            ) VALUES (?, ?, ?, 'co_access', 1, ?, ?)
                            ON CONFLICT(source_id, target_id) DO UPDATE SET
                                weight = MIN(edges.weight + ? * (1.0 - edges.weight), 0.95),
                                last_traversed = ?
                        """, (source, target, abs(boost), now, now, abs(boost), now))
                    else:
                        # Weaken existing edge (don't create new ones on failure)
                        conn.execute("""
                            UPDATE edges
                            SET weight = MAX(weight - ?, 0.0),
                                last_traversed = ?
                            WHERE source_id = ? AND target_id = ?
                        """, (abs(boost), now, source, target))

        for node_id in unique_ids:
            self._invalidate_level_cache(node_id)

    def decay_edges(self, days_threshold: int = None, decay_factor: float = None):
        """
        Synaptic pruning: unused connections weaken and eventually die.

        Like the brain's natural pruning process, connections that aren't
        reinforced through use gradually weaken. This prevents the graph
        from becoming cluttered with stale associations.

        Smart features:
        - Only prunes synapses that haven't fired recently
        - Preserves connections between semantically similar nodes
        - Strong synapses (high weight) decay at half rate
        - Maintains minimum connectivity (won't orphan nodes)
        - Very weak synapses kept at floor weight if needed for connectivity

        Connectivity preservation: Each node keeps at least `min_connections`
        edges. If deletion would leave a node with fewer connections, the edge
        is kept at the minimum weight instead of being deleted. This ensures
        nodes stay reachable from origin.
        """
        config = get_config().edges
        days_threshold = days_threshold or config.decay_after_days
        decay_factor = decay_factor or config.decay_factor
        decay_floor = config.decay_floor

        threshold_date = (datetime.now() - timedelta(days=days_threshold)).isoformat()

        decayed_count = 0
        preserved_count = 0
        deleted_count = 0

        with self._connection() as conn:
            # Get all edges that are candidates for decay
            rows = conn.execute("""
                SELECT source_id, target_id, weight
                FROM edges
                WHERE last_traversed < ?
                AND weight > ?
            """, (threshold_date, decay_floor)).fetchall()

            edges_to_decay = []
            edges_to_preserve = []

            for row in rows:
                source_id = row["source_id"]
                target_id = row["target_id"]
                weight = row["weight"]

                # Check if we should preserve this edge based on semantic similarity
                should_preserve = False

                if config.semantic_preservation:
                    # Get embeddings for both nodes
                    source_emb = conn.execute(
                        "SELECT embedding FROM nodes WHERE id = ?", (source_id,)
                    ).fetchone()
                    target_emb = conn.execute(
                        "SELECT embedding FROM nodes WHERE id = ?", (target_id,)
                    ).fetchone()

                    if (source_emb and source_emb["embedding"] and
                        target_emb and target_emb["embedding"]):
                        # Check semantic similarity
                        emb1 = embeddings.bytes_to_embedding(source_emb["embedding"])
                        emb2 = embeddings.bytes_to_embedding(target_emb["embedding"])
                        similarity = embeddings.cosine_similarity(emb1, emb2)

                        if similarity >= config.semantic_preserve_threshold:
                            should_preserve = True
                            edges_to_preserve.append((source_id, target_id))

                if not should_preserve:
                    # Determine decay rate based on weight
                    if weight >= config.preserve_threshold:
                        # High-weight edges decay at half rate
                        effective_decay = 1.0 - (1.0 - decay_factor) * 0.5
                    else:
                        effective_decay = decay_factor

                    edges_to_decay.append((source_id, target_id, effective_decay))

            # Apply decay to edges
            for source_id, target_id, effective_decay in edges_to_decay:
                conn.execute("""
                    UPDATE edges
                    SET weight = weight * ?
                    WHERE source_id = ? AND target_id = ?
                """, (effective_decay, source_id, target_id))
                decayed_count += 1

            preserved_count = len(edges_to_preserve)

            # Find edges below floor - candidates for deletion
            weak_edges = conn.execute("""
                SELECT source_id, target_id, weight FROM edges WHERE weight < ?
            """, (decay_floor,)).fetchall()

            # Check each weak edge - only delete if both nodes keep min_connections
            min_conn = config.min_connections
            connectivity_preserved = 0

            for row in weak_edges:
                source_id = row["source_id"]
                target_id = row["target_id"]

                # Count connections for each endpoint (excluding this edge)
                source_conn = conn.execute("""
                    SELECT COUNT(*) FROM edges
                    WHERE (source_id = ? OR (target_id = ? AND bidirectional = 1))
                    AND NOT (source_id = ? AND target_id = ?)
                """, (source_id, source_id, source_id, target_id)).fetchone()[0]

                target_conn = conn.execute("""
                    SELECT COUNT(*) FROM edges
                    WHERE (target_id = ? OR (source_id = ? AND bidirectional = 1))
                    AND NOT (source_id = ? AND target_id = ?)
                """, (target_id, target_id, source_id, target_id)).fetchone()[0]

                # Would deletion leave either node with too few connections?
                if source_conn < min_conn or target_conn < min_conn:
                    # Keep edge at floor weight instead of deleting
                    conn.execute("""
                        UPDATE edges SET weight = ? WHERE source_id = ? AND target_id = ?
                    """, (decay_floor, source_id, target_id))
                    connectivity_preserved += 1
                else:
                    # Safe to delete
                    conn.execute("""
                        DELETE FROM edges WHERE source_id = ? AND target_id = ?
                    """, (source_id, target_id))
                    deleted_count += 1

        self._invalidate_level_cache()
        logger.info(
            f"Edge decay: {decayed_count} decayed, {preserved_count} preserved (semantic), "
            f"{connectivity_preserved} preserved (min connections), {deleted_count} deleted"
        )
        return decayed_count, deleted_count

    def garbage_collect(
        self,
        orphan_days: int = 90,
        min_usefulness: float = 0.3,
        safe_days: int = 7,
    ) -> dict:
        """
        Remove orphan nodes and weak edges.

        Orphan nodes are removed if ALL conditions are met:
        - No edges connected
        - Not accessed in `orphan_days`
        - usefulness_score < min_usefulness
        - NOT from initialization (seed knowledge is preserved)
        - NOT accessed within `safe_days` (recent access protects)

        Returns dict with stats: nodes_removed, edges_removed, bytes_freed.
        """
        config = get_config().edges

        orphan_threshold = (datetime.now() - timedelta(days=orphan_days)).isoformat()
        safe_threshold = (datetime.now() - timedelta(days=safe_days)).isoformat()

        nodes_removed = 0
        edges_removed = 0
        bytes_freed = 0

        with self._connection() as conn:
            # First, remove weak edges (below decay floor)
            # Get size before deletion
            edge_bytes = conn.execute("""
                SELECT COALESCE(SUM(LENGTH(source_id) + LENGTH(target_id) + 50), 0)
                FROM edges WHERE weight < ?
            """, (config.decay_floor,)).fetchone()[0]

            result = conn.execute("""
                DELETE FROM edges WHERE weight < ?
            """, (config.decay_floor,))
            edges_removed = result.rowcount
            bytes_freed += edge_bytes

            # Find orphan node candidates (no edges)
            orphan_candidates = conn.execute("""
                SELECT n.id, n.content, n.source_origin, n.last_accessed, n.usefulness_score
                FROM nodes n
                LEFT JOIN (
                    SELECT source_id as node_id FROM edges
                    UNION
                    SELECT target_id as node_id FROM edges WHERE bidirectional = 1
                ) e ON n.id = e.node_id
                WHERE e.node_id IS NULL
            """).fetchall()

            nodes_to_delete = []

            for row in orphan_candidates:
                node_id = row["id"]
                origin = row["source_origin"]
                last_accessed = row["last_accessed"]
                usefulness = row["usefulness_score"] or 0.5

                # Never delete initialization nodes (seed knowledge)
                if origin == KnowledgeOrigin.INITIALIZATION.value:
                    continue

                # Never delete recently accessed nodes
                if last_accessed > safe_threshold:
                    continue

                # Only delete if old AND low usefulness
                if last_accessed < orphan_threshold and usefulness < min_usefulness:
                    content_len = len(row["content"]) if row["content"] else 0
                    nodes_to_delete.append((node_id, content_len))

            # Delete orphan nodes
            for node_id, content_len in nodes_to_delete:
                # Delete history first
                conn.execute(
                    "DELETE FROM node_history WHERE node_id = ?", (node_id,)
                )
                # Delete feedback
                conn.execute(
                    "DELETE FROM retrieval_feedback WHERE node_id = ?", (node_id,)
                )
                # Delete node
                conn.execute("DELETE FROM nodes WHERE id = ?", (node_id,))

                nodes_removed += 1
                bytes_freed += content_len + 200  # Estimate for metadata

                logger.debug(f"GC removed orphan node: {node_id[:8]}...")

        self._invalidate_level_cache()
        logger.info(
            f"Garbage collection: {nodes_removed} nodes, {edges_removed} edges, "
            f"{bytes_freed / 1024:.1f}KB freed"
        )

        return {
            "nodes_removed": nodes_removed,
            "edges_removed": edges_removed,
            "bytes_freed": bytes_freed,
        }

    # ==================== Query Operations ====================

    def compute_effective_level(self, node_id: str) -> float:
        """Compute a node's effective level based on connectivity."""
        if node_id in self._effective_level_cache:
            return self._effective_level_cache[node_id]

        with self._connection() as conn:
            result = conn.execute("""
                SELECT COALESCE(SUM(weight), 0) as weight_sum
                FROM edges WHERE source_id = ? OR target_id = ?
            """, (node_id, node_id)).fetchone()
            weight_sum = result["weight_sum"]

            node = conn.execute(
                "SELECT access_count FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not node:
                return 0.0

            access_count = node["access_count"]
            level = weight_sum + math.log(access_count + 1)

            self._effective_level_cache[node_id] = level
            return level

    def get_top_nodes(self, limit: int = 10) -> list[NodeMetadata]:
        """Get top nodes by effective level."""
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT
                    n.id,
                    n.content,
                    n.keywords,
                    n.access_count,
                    COALESCE(e.weight_sum, 0) as weight_sum
                FROM nodes n
                LEFT JOIN (
                    SELECT node_id, SUM(weight) as weight_sum
                    FROM (
                        SELECT source_id as node_id, weight FROM edges
                        UNION ALL
                        SELECT target_id as node_id, weight FROM edges WHERE bidirectional = 1
                    )
                    GROUP BY node_id
                ) e ON n.id = e.node_id
                ORDER BY (COALESCE(e.weight_sum, 0) + ln(n.access_count + 1)) DESC
                LIMIT ?
            """, (limit,)).fetchall()

            results = []
            for row in rows:
                effective_level = row["weight_sum"] + math.log(row["access_count"] + 1)
                content = row["content"]
                results.append(NodeMetadata(
                    id=row["id"],
                    keywords=json.loads(row["keywords"]),
                    effective_level=effective_level,
                    preview=content[:100] + "..." if len(content) > 100 else content,
                ))

            return results

    def search_by_keywords(self, keywords: list[str], limit: int = 10) -> list[NodeMetadata]:
        """Search nodes by keyword overlap."""
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM nodes").fetchall()

            scored = []
            keywords_lower = [k.lower() for k in keywords]

            for row in rows:
                node_keywords = [k.lower() for k in json.loads(row["keywords"])]

                overlap = len(set(keywords_lower) & set(node_keywords))
                if overlap == 0:
                    continue

                score = overlap / len(set(keywords_lower) | set(node_keywords))

                effective_level = self.compute_effective_level(row["id"])
                combined_score = score * (1 + effective_level * 0.1)

                content = row["content"]
                scored.append((combined_score, NodeMetadata(
                    id=row["id"],
                    keywords=json.loads(row["keywords"]),
                    effective_level=effective_level,
                    preview=content[:100] + "..." if len(content) > 100 else content,
                )))

            scored.sort(key=lambda x: x[0], reverse=True)
            return [item[1] for item in scored[:limit]]

    def hybrid_search(
        self,
        keywords: list[str],
        query_embedding=None,
        limit: int = 10,
    ) -> list[NodeMetadata]:
        """
        Search using both keywords and embeddings.

        Combines keyword matching with semantic similarity for better results.
        Usefulness score from feedback is used as a ranking boost.
        """
        config = get_config().search

        # Get keyword candidates
        keyword_results = self.search_by_keywords(keywords, limit=config.rerank_top_k)

        # If no embeddings available, fall back to keyword only
        if query_embedding is None or not embeddings.is_available():
            return keyword_results[:limit]

        # Score candidates with embeddings
        scored = []
        for meta in keyword_results:
            node = self.get_node(meta.id)
            if node is None:
                continue

            # Keyword score (normalize to 0-1)
            kw_score = len(set(k.lower() for k in keywords) & set(k.lower() for k in node.keywords))
            kw_score = kw_score / max(len(keywords), 1)

            # Embedding score
            emb_score = 0.0
            if node.embedding is not None:
                emb_score = embeddings.cosine_similarity(query_embedding, node.embedding)

            # Combined base score
            base_score = (
                config.keyword_weight * kw_score +
                config.embedding_weight * emb_score
            )

            # Apply usefulness boost from feedback
            # usefulness_score ranges 0.1-0.9, with 0.5 being neutral
            # This creates a boost range of 0.88 to 1.16
            usefulness_boost = 0.8 + 0.4 * node.usefulness_score
            combined = base_score * usefulness_boost

            # Record that this node was retrieved
            self.record_retrieval(node.id)

            scored.append((combined, meta))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item[1] for item in scored[:limit]]

    def get_node_summary(self, node_id: str) -> Optional[NodeSummary]:
        """Get a summary view of a node."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not row:
                return None

            edge_count = conn.execute("""
                SELECT COUNT(*) as cnt FROM edges
                WHERE source_id = ? OR (target_id = ? AND bidirectional = 1)
            """, (node_id, node_id)).fetchone()["cnt"]

            effective_level = self.compute_effective_level(node_id)
            content = row["content"]

            return NodeSummary(
                id=row["id"],
                keywords=json.loads(row["keywords"]),
                effective_level=effective_level,
                content_preview=content[:500] + "..." if len(content) > 500 else content,
                edge_count=edge_count,
                access_count=row["access_count"],
            )

    def get_connected_nodes(self, node_id: str, limit: int = 10) -> list[tuple[NodeMetadata, float]]:
        """Get nodes connected to the given node, with edge weights."""
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT n.*, e.weight, e.source_id, e.target_id
                FROM edges e
                JOIN nodes n ON (
                    (e.source_id = ? AND n.id = e.target_id) OR
                    (e.target_id = ? AND e.bidirectional = 1 AND n.id = e.source_id)
                )
                WHERE e.source_id = ? OR (e.target_id = ? AND e.bidirectional = 1)
                ORDER BY e.weight DESC
                LIMIT ?
            """, (node_id, node_id, node_id, node_id, limit)).fetchall()

            results = []
            for row in rows:
                effective_level = self.compute_effective_level(row["id"])
                content = row["content"]
                metadata = NodeMetadata(
                    id=row["id"],
                    keywords=json.loads(row["keywords"]),
                    effective_level=effective_level,
                    preview=content[:100] + "..." if len(content) > 100 else content,
                )
                results.append((metadata, row["weight"]))

            return results

    def get_children(self, node_id: str, limit: int = 20) -> list[tuple[NodeMetadata, float]]:
        """Get child nodes (connected nodes with depth = parent_depth + 1)."""
        with self._connection() as conn:
            # Get the parent node's depth
            parent_row = conn.execute(
                "SELECT depth FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not parent_row or parent_row["depth"] is None:
                return []

            parent_depth = parent_row["depth"]
            child_depth = parent_depth + 1

            # Get connected nodes that are one level deeper
            rows = conn.execute("""
                SELECT n.*, e.weight
                FROM edges e
                JOIN nodes n ON (
                    (e.source_id = ? AND n.id = e.target_id) OR
                    (e.target_id = ? AND e.bidirectional = 1 AND n.id = e.source_id)
                )
                WHERE n.depth = ?
                ORDER BY e.weight DESC
                LIMIT ?
            """, (node_id, node_id, child_depth, limit)).fetchall()

            results = []
            for row in rows:
                content = row["content"]
                metadata = NodeMetadata(
                    id=row["id"],
                    keywords=json.loads(row["keywords"]),
                    effective_level=row["weight"],
                    preview=content[:100] + "..." if len(content) > 100 else content,
                )
                results.append((metadata, row["weight"]))

            return results

    def get_parent(self, node_id: str) -> tuple[Node, float] | None:
        """Get parent node (connected node with depth = current_depth - 1)."""
        with self._connection() as conn:
            # Get the current node's depth
            current_row = conn.execute(
                "SELECT depth FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if not current_row or current_row["depth"] is None or current_row["depth"] == 0:
                return None

            current_depth = current_row["depth"]
            parent_depth = current_depth - 1

            # Find connected node with parent depth
            row = conn.execute("""
                SELECT n.*, e.weight
                FROM edges e
                JOIN nodes n ON (
                    (e.source_id = ? AND n.id = e.target_id) OR
                    (e.target_id = ? AND e.bidirectional = 1 AND n.id = e.source_id)
                )
                WHERE n.depth = ?
                LIMIT 1
            """, (node_id, node_id, parent_depth)).fetchone()

            if not row:
                return None

            return (self._row_to_node(row), row["weight"])

    def get_all_nodes(self) -> list[Node]:
        """Get all nodes in the graph."""
        with self._connection() as conn:
            rows = conn.execute("SELECT * FROM nodes").fetchall()
            return [self._row_to_node(row) for row in rows]

    def get_node_count(self) -> int:
        """Get total number of nodes."""
        with self._connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]

    def get_edge_count(self) -> int:
        """Get total number of edges."""
        with self._connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]

    def get_history_count(self) -> int:
        """Get total number of history entries."""
        with self._connection() as conn:
            return conn.execute("SELECT COUNT(*) FROM node_history").fetchone()[0]

    def get_history_stats(self) -> dict:
        """Get statistics about history storage."""
        with self._connection() as conn:
            total = conn.execute("SELECT COUNT(*) FROM node_history").fetchone()[0]
            bases = conn.execute(
                "SELECT COUNT(*) FROM node_history WHERE is_base = 1"
            ).fetchone()[0]
            total_bytes = conn.execute(
                "SELECT COALESCE(SUM(LENGTH(content_or_delta)), 0) FROM node_history"
            ).fetchone()[0]

            return {
                "total_entries": total,
                "base_entries": bases,
                "delta_entries": total - bases,
                "total_bytes": total_bytes,
            }

    def get_stats(self) -> dict:
        """Get comprehensive storage statistics."""
        with self._connection() as conn:
            node_count = conn.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
            edge_count = conn.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
            validated_count = conn.execute(
                "SELECT COUNT(*) FROM nodes WHERE validated = 1"
            ).fetchone()[0]
            embedded_count = conn.execute(
                "SELECT COUNT(*) FROM nodes WHERE embedding IS NOT NULL"
            ).fetchone()[0]

            return {
                "nodes": node_count,
                "edges": edge_count,
                "validated_nodes": validated_count,
                "embedded_nodes": embedded_count,
                "embedding_coverage": embedded_count / max(node_count, 1),
                "schema_version": SCHEMA_VERSION,
            }

    def rebase_history(self, node_id: str) -> bool:
        """Compact history by creating a new base from oldest reconstructed version."""
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT id, content_or_delta, is_base FROM node_history
                WHERE node_id = ?
                ORDER BY timestamp ASC
            """, (node_id,)).fetchall()

            if not rows:
                return False

            oldest_non_base = None
            for row in rows:
                if not row["is_base"]:
                    oldest_non_base = row
                    break

            if oldest_non_base:
                history = self.get_node_history(node_id)
                for entry in history:
                    if entry.id == oldest_non_base["id"]:
                        conn.execute("""
                            UPDATE node_history
                            SET content_or_delta = ?, is_base = 1
                            WHERE id = ?
                        """, (entry.content, entry.id))
                        return True

            return False

    # ==================== Hierarchical Graph Operations ====================

    def get_origin_node(self) -> Optional[Node]:
        """Get the origin node (center of the graph)."""
        return self.get_node(ORIGIN_NODE_ID)

    def get_graph_distance(self, node_id1: str, node_id2: str) -> Optional[int]:
        """
        Calculate the shortest path distance between two nodes using BFS.

        Returns the number of hops, or None if nodes are not connected.
        Uses bidirectional BFS for efficiency.
        """
        if node_id1 == node_id2:
            return 0

        # Bidirectional BFS
        forward_visited = {node_id1: 0}
        backward_visited = {node_id2: 0}
        forward_queue = [node_id1]
        backward_queue = [node_id2]

        max_depth = 20  # Prevent infinite loops in case of issues

        while forward_queue or backward_queue:
            # Expand forward
            if forward_queue:
                current = forward_queue.pop(0)
                current_dist = forward_visited[current]

                if current_dist >= max_depth:
                    continue

                for edge in self.get_edges_from(current):
                    neighbor = edge.target_id
                    if neighbor in backward_visited:
                        # Found connection!
                        return current_dist + 1 + backward_visited[neighbor]
                    if neighbor not in forward_visited:
                        forward_visited[neighbor] = current_dist + 1
                        forward_queue.append(neighbor)

            # Expand backward
            if backward_queue:
                current = backward_queue.pop(0)
                current_dist = backward_visited[current]

                if current_dist >= max_depth:
                    continue

                for edge in self.get_edges_from(current):
                    neighbor = edge.target_id
                    if neighbor in forward_visited:
                        # Found connection!
                        return current_dist + 1 + forward_visited[neighbor]
                    if neighbor not in backward_visited:
                        backward_visited[neighbor] = current_dist + 1
                        backward_queue.append(neighbor)

        return None  # No path found

    def get_depth_from_origin(self, node_id: str) -> Optional[int]:
        """
        Get the depth (distance from origin) for a node.

        Uses cached depth if available, otherwise computes via BFS.
        """
        if node_id == ORIGIN_NODE_ID:
            return 0

        # Check if depth is cached in database
        with self._connection() as conn:
            row = conn.execute(
                "SELECT depth FROM nodes WHERE id = ?", (node_id,)
            ).fetchone()

            if row and row["depth"] is not None:
                return row["depth"]

        # Compute depth from origin
        depth = self.get_graph_distance(ORIGIN_NODE_ID, node_id)

        # Cache the result
        if depth is not None:
            with self._connection() as conn:
                conn.execute(
                    "UPDATE nodes SET depth = ? WHERE id = ?",
                    (depth, node_id)
                )

        return depth

    def update_node_depth(self, node_id: str, depth: int | None) -> None:
        """Update a single node's depth in the hierarchy."""
        with self._connection() as conn:
            conn.execute(
                "UPDATE nodes SET depth = ? WHERE id = ?",
                (depth, node_id)
            )

    def update_node_depths(self) -> int:
        """
        Recompute and cache depths for all nodes.

        Uses BFS from origin for efficiency. Returns number of nodes updated.
        """
        updated = 0
        visited = {ORIGIN_NODE_ID: 0}
        queue = [ORIGIN_NODE_ID]

        while queue:
            current = queue.pop(0)
            current_depth = visited[current]

            for edge in self.get_edges_from(current):
                neighbor = edge.target_id
                if neighbor not in visited:
                    visited[neighbor] = current_depth + 1
                    queue.append(neighbor)

        # Update database
        with self._connection() as conn:
            for node_id, depth in visited.items():
                conn.execute(
                    "UPDATE nodes SET depth = ? WHERE id = ?",
                    (depth, node_id)
                )
                updated += 1

            # Mark disconnected nodes with NULL depth
            conn.execute(
                "UPDATE nodes SET depth = NULL WHERE id NOT IN ({})".format(
                    ",".join("?" * len(visited))
                ),
                list(visited.keys())
            )

        logger.info(f"Updated depths for {updated} nodes")
        return updated

    def get_hub_nodes(self, limit: int = 10) -> list[Node]:
        """
        Get hub nodes - nodes directly connected to origin.

        These are the primary topic categories.
        """
        edges = self.get_edges_from(ORIGIN_NODE_ID)
        hub_ids = [e.target_id for e in edges]

        hubs = []
        for hub_id in hub_ids[:limit]:
            node = self.get_node(hub_id)
            if node:
                hubs.append(node)

        return hubs

    def hierarchical_traverse(
        self,
        query_embedding,
        keywords: list[str],
        max_depth: int = 10,
        beam_width: int = 3,
        relevance_threshold: float = 0.3,
    ) -> list[tuple[Node, float, int]]:
        """
        Traverse the graph from origin, guided by query similarity.

        At each level, expands the most promising nodes (beam search).
        Returns ALL relevant nodes along the traversal path, not just leaves.

        Args:
            query_embedding: Query vector for semantic similarity
            keywords: Query keywords for keyword matching
            max_depth: Maximum traversal depth
            beam_width: Number of best candidates to expand at each level
            relevance_threshold: Minimum similarity to include a node in results

        Returns:
            List of (node, relevance_score, depth) tuples, sorted by relevance
        """
        if query_embedding is None and not keywords:
            return []

        relevant_nodes: list[tuple[Node, float, int]] = []
        visited = set()
        keywords_lower = [k.lower() for k in keywords]

        # Start from origin's children (hubs)
        current_candidates = []
        for edge in self.get_edges_from(ORIGIN_NODE_ID):
            node = self.get_node(edge.target_id)
            if node and node.id not in visited:
                score = self._compute_relevance(node, query_embedding, keywords_lower)
                current_candidates.append((node, score, 1, edge.weight))
                visited.add(node.id)

        # Beam search through the graph
        for depth in range(1, max_depth + 1):
            if not current_candidates:
                break

            # Sort by combined score (relevance + edge weight)
            current_candidates.sort(
                key=lambda x: x[1] * 0.7 + x[3] * 0.3,
                reverse=True
            )

            # Keep top beam_width candidates for expansion
            beam = current_candidates[:beam_width]
            current_candidates = []

            for node, score, node_depth, _ in beam:
                # Add to results if relevant enough
                if score >= relevance_threshold:
                    relevant_nodes.append((node, score, node_depth))

                # Expand this node's children
                for edge in self.get_edges_from(node.id):
                    child_id = edge.target_id
                    if child_id in visited or child_id == ORIGIN_NODE_ID:
                        continue

                    child_node = self.get_node(child_id)
                    if child_node:
                        child_score = self._compute_relevance(
                            child_node, query_embedding, keywords_lower
                        )
                        current_candidates.append(
                            (child_node, child_score, node_depth + 1, edge.weight)
                        )
                        visited.add(child_id)

        # Add any remaining high-scoring candidates from the last level
        for node, score, node_depth, _ in current_candidates:
            if score >= relevance_threshold:
                relevant_nodes.append((node, score, node_depth))

        # Sort by relevance score
        relevant_nodes.sort(key=lambda x: x[1], reverse=True)
        return relevant_nodes

    def reverse_traverse(
        self,
        start_node_ids: list[str],
        query_embedding=None,
        keywords: list[str] = None,
        max_steps: int = 5,
        relevance_threshold: float = 0.2,
    ) -> list[tuple[Node, float, int]]:
        """
        Spread activation back toward origin from given nodes.

        This is the reverse of hierarchical_traverse - starts from specific
        nodes and follows edges back toward the origin, collecting relevant
        nodes along the way.

        Useful for: "Given this concept, what broader topics is it related to?"

        Args:
            start_node_ids: Node IDs to start spreading from
            query_embedding: Optional query vector for relevance scoring
            keywords: Optional keywords for relevance scoring
            max_steps: Maximum steps back toward origin
            relevance_threshold: Minimum relevance to include in results

        Returns:
            List of (node, relevance_score, steps_from_start) tuples
        """
        if not start_node_ids:
            return []

        keywords = keywords or []
        keywords_lower = [k.lower() for k in keywords]

        relevant_nodes: list[tuple[Node, float, int]] = []
        visited = set(start_node_ids)
        current_level = set(start_node_ids)

        # Traverse back toward origin
        for step in range(max_steps):
            if not current_level:
                break

            next_level = set()

            for node_id in current_level:
                # Find all nodes that point TO this node (reverse edges)
                # This requires checking edges where this node is the target
                with self._connection() as conn:
                    rows = conn.execute("""
                        SELECT source_id, weight FROM edges
                        WHERE target_id = ?
                        UNION
                        SELECT target_id, weight FROM edges
                        WHERE source_id = ? AND bidirectional = 1
                    """, (node_id, node_id)).fetchall()

                for row in rows:
                    parent_id = row["source_id"] if "source_id" in row.keys() else row[0]
                    edge_weight = row["weight"] if "weight" in row.keys() else row[1]

                    if parent_id in visited:
                        continue

                    parent_node = self.get_node(parent_id)
                    if not parent_node:
                        continue

                    # Compute relevance
                    if query_embedding is not None or keywords_lower:
                        score = self._compute_relevance(
                            parent_node, query_embedding, keywords_lower
                        )
                    else:
                        # No query context - use edge weight as base
                        score = edge_weight

                    # Apply distance decay (closer to start = higher score)
                    distance_factor = 1.0 / (1.0 + step * 0.2)
                    score *= distance_factor

                    if score >= relevance_threshold:
                        relevant_nodes.append((parent_node, score, step + 1))

                    visited.add(parent_id)
                    next_level.add(parent_id)

            current_level = next_level

        # Sort by relevance
        relevant_nodes.sort(key=lambda x: x[1], reverse=True)
        return relevant_nodes

    def _compute_relevance(
        self,
        node: Node,
        query_embedding,
        keywords_lower: list[str],
    ) -> float:
        """
        Compute relevance score combining keyword and embedding similarity.

        Includes:
        - Keyword matching score
        - Embedding similarity score
        - Usefulness boost (from feedback)
        - Recency boost (priming effect - recently accessed nodes activate more easily)
        """
        import math

        config = get_config().search

        # Keyword score
        node_keywords = [k.lower() for k in node.keywords]
        keyword_matches = len(set(keywords_lower) & set(node_keywords))
        kw_score = keyword_matches / max(len(keywords_lower), 1) if keywords_lower else 0

        # Embedding score
        emb_score = 0.0
        if query_embedding is not None and node.embedding is not None:
            emb_score = embeddings.cosine_similarity(query_embedding, node.embedding)

        # Combined score
        if query_embedding is not None and node.embedding is not None:
            score = config.keyword_weight * kw_score + config.embedding_weight * emb_score
        else:
            score = kw_score

        # Apply usefulness boost (learned from feedback)
        usefulness_boost = 0.8 + 0.4 * node.usefulness_score

        # Apply recency boost (priming effect)
        # Recently accessed nodes activate more easily
        # Boost decays exponentially: boost = 1 + max_boost * exp(-hours / half_life)
        recency_boost = 1.0
        if node.last_accessed:
            hours_since_access = (datetime.now() - node.last_accessed).total_seconds() / 3600
            max_recency_boost = 0.15  # Up to 15% boost for just-accessed nodes
            half_life_hours = 24.0    # Boost halves every 24 hours
            recency_boost = 1.0 + max_recency_boost * math.exp(-hours_since_access / half_life_hours)

        return score * usefulness_boost * recency_boost

    def connect_to_origin(self, node_id: str, weight: float = 0.5) -> bool:
        """
        Connect a node directly to origin (making it a hub).

        Only for top-level topic nodes.
        """
        if node_id == ORIGIN_NODE_ID:
            return False

        # Check if already connected to origin
        existing = self.get_edge(ORIGIN_NODE_ID, node_id)
        if existing:
            return False  # Already a hub

        edge = Edge(
            source_id=ORIGIN_NODE_ID,
            target_id=node_id,
            weight=max(0.1, min(0.9, weight)),
            relationship_type="hub_connection",
        )
        result = self.add_edge(edge)

        if result:
            # Update depth to 1
            with self._connection() as conn:
                conn.execute(
                    "UPDATE nodes SET depth = 1 WHERE id = ?",
                    (node_id,)
                )

        return result

    def find_hub_candidates(
        self,
        min_connections: int = 5,
        min_children: int = 3,
        limit: int = 10,
    ) -> list[tuple[Node, dict]]:
        """
        Find nodes that should be promoted to hubs.

        Candidates are nodes that:
        - Are not already hubs (depth > 1 or disconnected)
        - Have high connectivity (many edges)
        - Have children (other nodes connected to them)
        - Have high usefulness scores

        Returns list of (node, stats) tuples with promotion reasoning.
        """
        candidates = []

        # Get all non-hub nodes
        with self._connection() as conn:
            rows = conn.execute("""
                SELECT id FROM nodes
                WHERE id != ?
                AND (depth IS NULL OR depth > 1)
            """, (ORIGIN_NODE_ID,)).fetchall()

        for row in rows:
            node_id = row["id"]
            edges = self.get_edges_from(node_id)

            if len(edges) < min_connections:
                continue

            # Count children (nodes this node points to as parent)
            children = [e for e in edges if e.relationship_type == "parent_child"]

            # Also count high weight connections
            high_weight_connections = [e for e in edges if e.weight >= 0.5]

            node = self.get_node(node_id)
            if not node:
                continue

            # Calculate hub score
            hub_score = (
                len(edges) * 0.3 +
                len(children) * 0.4 +
                len(high_weight_connections) * 0.2 +
                node.usefulness_score * 0.1
            )

            stats = {
                "total_edges": len(edges),
                "children": len(children),
                "high_weight": len(high_weight_connections),
                "usefulness": node.usefulness_score,
                "hub_score": hub_score,
                "current_depth": node.depth,
            }

            # Must have minimum children or be highly connected
            if len(children) >= min_children or len(edges) >= min_connections * 2:
                candidates.append((node, stats))

        # Sort by hub score
        candidates.sort(key=lambda x: x[1]["hub_score"], reverse=True)
        return candidates[:limit]

    def auto_promote_hubs(
        self,
        min_connections: int = 5,
        min_children: int = 3,
        max_promotions: int = 5,
    ) -> list[str]:
        """
        Automatically promote qualifying nodes to hubs.

        Returns list of promoted node IDs.
        """
        candidates = self.find_hub_candidates(
            min_connections=min_connections,
            min_children=min_children,
            limit=max_promotions,
        )

        promoted = []
        for node, stats in candidates:
            # Calculate weight based on hub score
            weight = min(0.7, 0.4 + stats["hub_score"] * 0.05)

            if self.connect_to_origin(node.id, weight=weight):
                promoted.append(node.id)
                logger.info(
                    f"Auto-promoted node {node.id[:8]} to hub "
                    f"(score={stats['hub_score']:.2f}, edges={stats['total_edges']})"
                )

        return promoted

    def find_disconnected_nodes(self) -> list[Node]:
        """
        Find nodes that have no path to origin.

        These nodes are effectively orphaned from traversal.
        """
        disconnected = []

        with self._connection() as conn:
            # Nodes with NULL depth are not connected to origin
            rows = conn.execute("""
                SELECT * FROM nodes
                WHERE id != ?
                AND depth IS NULL
            """, (ORIGIN_NODE_ID,)).fetchall()

            for row in rows:
                disconnected.append(self._row_to_node(row))

        return disconnected

    def reconnect_orphans(self) -> dict:
        """
        Find and reconnect orphaned nodes to the graph.

        For each orphan:
        1. Try to find a similar hub to attach to
        2. If no good match, create as new hub

        Returns stats about reconnection.
        """
        orphans = self.find_disconnected_nodes()
        stats = {
            "found": len(orphans),
            "attached_to_hub": 0,
            "made_hub": 0,
            "failed": 0,
        }

        for orphan in orphans:
            # Try to find best hub match
            best_hub = None
            best_sim = 0.0

            if orphan.embedding is not None:
                hubs = self.get_hub_nodes(limit=20)
                for hub in hubs:
                    if hub.embedding is not None:
                        sim = embeddings.cosine_similarity(orphan.embedding, hub.embedding)
                        if sim > best_sim:
                            best_sim = sim
                            best_hub = hub

            if best_hub and best_sim >= 0.3:
                # Attach to hub
                edge = Edge(
                    source_id=best_hub.id,
                    target_id=orphan.id,
                    weight=0.3 + best_sim * 0.2,
                    relationship_type="parent_child",
                )
                self.add_edge(edge)

                # Update depth
                with self._connection() as conn:
                    conn.execute(
                        "UPDATE nodes SET depth = ? WHERE id = ?",
                        ((best_hub.depth or 0) + 1, orphan.id)
                    )
                stats["attached_to_hub"] += 1
            else:
                # Make it a hub
                if self.connect_to_origin(orphan.id, weight=0.3):
                    stats["made_hub"] += 1
                else:
                    stats["failed"] += 1

        return stats

    # ==================== Helper Methods ====================

    def _row_to_node(self, row: sqlite3.Row) -> Node:
        """Convert a database row to a Node object."""
        # Handle embedding
        embedding = None
        if "embedding" in row.keys() and row["embedding"] is not None:
            embedding = embeddings.bytes_to_embedding(row["embedding"])

        # Handle validated flag (might not exist in old schemas)
        validated = False
        if "validated" in row.keys():
            validated = bool(row["validated"])

        # Handle feedback fields (might not exist in old schemas)
        retrieval_count = 0
        usefulness_score = 0.5
        if "retrieval_count" in row.keys():
            retrieval_count = row["retrieval_count"] or 0
        if "usefulness_score" in row.keys():
            usefulness_score = row["usefulness_score"] or 0.5

        # Handle depth field (might not exist in old schemas)
        depth = None
        if "depth" in row.keys():
            depth = row["depth"]

        node = Node(
            id=row["id"],
            content=row["content"],
            keywords=json.loads(row["keywords"]),
            source_metadata=SourceMetadata(
                origin=KnowledgeOrigin(row["source_origin"]),
                provenance=row["source_provenance"],
                confidence=row["source_confidence"],
            ),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_accessed=datetime.fromisoformat(row["last_accessed"]),
            access_count=row["access_count"],
            validated=validated,
            embedding=embedding,
            retrieval_count=retrieval_count,
            usefulness_score=usefulness_score,
            depth=depth,
        )
        node.effective_level = self.compute_effective_level(node.id)
        return node

    def _row_to_edge(self, row: sqlite3.Row) -> Edge:
        """Convert a database row to an Edge object."""
        return Edge(
            source_id=row["source_id"],
            target_id=row["target_id"],
            weight=row["weight"],
            relationship_type=row["relationship_type"],
            bidirectional=bool(row["bidirectional"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            last_traversed=datetime.fromisoformat(row["last_traversed"]),
        )
