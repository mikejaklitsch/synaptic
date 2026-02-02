"""MCP server for the neural knowledge graph."""

import asyncio
import logging
import os
import threading
from pathlib import Path
from typing import Any

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    Tool,
    TextContent,
)

from .storage import GraphStorage
from .traversal import TraversalEngine, TraversalConfig
from .initializer import GraphInitializer
from .splitting import NodeSplitter, SplitConfig
from .models import KnowledgeOrigin
from .query import preprocess_query
from . import embeddings as emb_module

logger = logging.getLogger(__name__)

# Global state with thread-safe initialization
_storage: GraphStorage | None = None
_engine: TraversalEngine | None = None
_initializer: GraphInitializer | None = None
_splitter: NodeSplitter | None = None
_init_lock = threading.RLock()  # RLock allows same thread to acquire multiple times

# Default database path
DEFAULT_DB_PATH = Path.home() / ".nkg" / "knowledge.db"

# Allowed directories for file initialization (security: prevent path traversal)
# Users can extend this via NKG_ALLOWED_DIRS environment variable
_ALLOWED_DIRS: list[Path] | None = None


def _get_allowed_dirs() -> list[Path]:
    """Get list of allowed directories for file access."""
    global _ALLOWED_DIRS
    if _ALLOWED_DIRS is None:
        # Default: home directory and current working directory
        _ALLOWED_DIRS = [
            Path.home(),
            Path.cwd(),
        ]
        # Allow extending via environment variable (colon-separated paths)
        extra_dirs = os.environ.get("NKG_ALLOWED_DIRS", "")
        if extra_dirs:
            for d in extra_dirs.split(":"):
                if d.strip():
                    _ALLOWED_DIRS.append(Path(d.strip()).resolve())
    return _ALLOWED_DIRS


def _is_path_allowed(path: Path) -> bool:
    """Check if a path is within allowed directories (prevents path traversal)."""
    try:
        resolved = path.resolve()
        for allowed_dir in _get_allowed_dirs():
            try:
                resolved.relative_to(allowed_dir.resolve())
                return True
            except ValueError:
                continue
        return False
    except (OSError, RuntimeError):
        return False


def get_storage() -> GraphStorage:
    """Get or create the storage instance (thread-safe)."""
    global _storage
    if _storage is None:
        with _init_lock:
            # Double-check after acquiring lock
            if _storage is None:
                db_path = os.environ.get("NKG_DB_PATH", str(DEFAULT_DB_PATH))
                _storage = GraphStorage(db_path)
                logger.debug(f"Initialized storage at {db_path}")
    return _storage


def get_engine() -> TraversalEngine:
    """Get or create the traversal engine (thread-safe)."""
    global _engine
    if _engine is None:
        with _init_lock:
            if _engine is None:
                _engine = TraversalEngine(get_storage())
    return _engine


def get_initializer() -> GraphInitializer:
    """Get or create the initializer (thread-safe)."""
    global _initializer
    if _initializer is None:
        with _init_lock:
            if _initializer is None:
                _initializer = GraphInitializer(get_storage())
    return _initializer


def get_splitter() -> NodeSplitter:
    """Get or create the node splitter (thread-safe)."""
    global _splitter
    if _splitter is None:
        with _init_lock:
            if _splitter is None:
                _splitter = NodeSplitter(get_storage())
    return _splitter


# Create the MCP server
server = Server("neural-knowledge-graph")


@server.list_tools()
async def list_tools() -> list[Tool]:
    """List available tools."""
    return [
        Tool(
            name="nkg_query",
            description=(
                "Check prior knowledge from previous sessions. Use this: "
                "1) At the START of any new task or topic, "
                "2) When the user references something that might have been discussed before, "
                "3) When you're unsure about project-specific details. "
                "Don't run in parallel with other tools - wait for results first."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Natural language query or keywords to search for",
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 5)",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        ),
        Tool(
            name="nkg_persist",
            description=(
                "Store knowledge for future sessions. Call BEFORE responding when: "
                "1) You just researched/looked something up - persist findings immediately, "
                "2) User corrects or clarifies something, "
                "3) A decision is made, "
                "4) You synthesized useful information. "
                "Don't wait for user approval - if it answered their question, persist it."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "The knowledge to store",
                    },
                    "significance": {
                        "type": "string",
                        "enum": ["correction", "discovery", "decision", "context"],
                        "description": "Why this knowledge is being stored",
                    },
                    "keywords": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional keywords to help with retrieval",
                    },
                    "source": {
                        "type": "string",
                        "description": "Where this knowledge came from (e.g., 'user', 'codebase exploration')",
                    },
                },
                "required": ["content", "significance"],
            },
        ),
        Tool(
            name="nkg_initialize",
            description=(
                "Initialize or add to the knowledge graph from a file. "
                "Typically used with claude.md or other documentation files."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {
                        "type": "string",
                        "description": "Path to the file to import (markdown or text)",
                    },
                },
                "required": ["file_path"],
            },
        ),
        Tool(
            name="nkg_status",
            description="Get status information about the knowledge graph.",
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="nkg_browse",
            description=(
                "Browse the knowledge graph structure. "
                "Shows top-level nodes and their connections."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "Optional: ID of a specific node to explore",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Number of nodes to show (default: 10)",
                        "default": 10,
                    },
                },
            },
        ),
        Tool(
            name="nkg_maintain",
            description=(
                "Perform maintenance on the knowledge graph. "
                "Actions: 'check' finds overweight nodes, 'split_overweight' splits them, "
                "'decay_edges' weakens old unused connections, 'backfill_embeddings' adds "
                "embeddings to nodes that don't have them, 'garbage_collect' removes orphan "
                "nodes and weak edges, 'reindex_embeddings' regenerates all embeddings with "
                "the current model, 'update_depths' recalculates node depths from origin, "
                "'promote_to_hub' makes a node a hub, 'auto_promote_hubs' auto-promotes "
                "qualifying nodes, 'reconnect_orphans' finds and reconnects orphaned nodes."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["check", "split_overweight", "decay_edges", "backfill_embeddings", "garbage_collect", "reindex_embeddings", "update_depths", "promote_to_hub", "auto_promote_hubs", "reconnect_orphans"],
                        "description": (
                            "Action: 'check' = find overweight nodes, "
                            "'split_overweight' = split them, "
                            "'decay_edges' = weaken stale connections, "
                            "'backfill_embeddings' = generate embeddings for nodes without them, "
                            "'garbage_collect' = remove orphan nodes and weak edges, "
                            "'reindex_embeddings' = regenerate all embeddings (after model change), "
                            "'update_depths' = recalculate node depths from origin, "
                            "'promote_to_hub' = make a node a hub (requires node_id), "
                            "'auto_promote_hubs' = auto-promote qualifying nodes to hubs, "
                            "'reconnect_orphans' = find and reconnect orphaned nodes"
                        ),
                    },
                    "edge_threshold": {
                        "type": "integer",
                        "description": "Edge count threshold for splitting (default: 15)",
                        "default": 15,
                    },
                    "node_id": {
                        "type": "string",
                        "description": "Node ID for promote_to_hub action",
                    },
                },
                "required": ["action"],
            },
        ),
        Tool(
            name="nkg_visualize",
            description=(
                "Generate an interactive HTML visualization of the knowledge graph. "
                "Returns the file path - user can open it in a browser."
            ),
            inputSchema={
                "type": "object",
                "properties": {},
            },
        ),
        Tool(
            name="nkg_feedback",
            description=(
                "Provide feedback on whether retrieved knowledge was helpful. "
                "This helps the system learn which knowledge is useful."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "node_id": {
                        "type": "string",
                        "description": "ID of the node to provide feedback for",
                    },
                    "query": {
                        "type": "string",
                        "description": "The query that retrieved this node",
                    },
                    "helpful": {
                        "type": "boolean",
                        "description": "Whether the knowledge was helpful (true) or not (false)",
                    },
                },
                "required": ["node_id", "helpful"],
            },
        ),
    ]


@server.call_tool()
async def call_tool(name: str, arguments: dict[str, Any]) -> list[TextContent]:
    """Handle tool calls."""

    if name == "nkg_query":
        return await handle_query(arguments)
    elif name == "nkg_persist":
        return await handle_persist(arguments)
    elif name == "nkg_initialize":
        return await handle_initialize(arguments)
    elif name == "nkg_status":
        return await handle_status(arguments)
    elif name == "nkg_browse":
        return await handle_browse(arguments)
    elif name == "nkg_maintain":
        return await handle_maintain(arguments)
    elif name == "nkg_visualize":
        return await handle_visualize(arguments)
    elif name == "nkg_feedback":
        return await handle_feedback(arguments)
    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


def _sync_query(query: str, max_results: int) -> list[TextContent]:
    """Synchronous query implementation (runs in thread pool)."""
    storage = get_storage()

    # Preprocess query using the same keyword extraction as content indexing
    processed = preprocess_query(query)

    if not processed.keywords:
        return [TextContent(
            type="text",
            text="No relevant knowledge found in the graph."
        )]

    # Check if graph has hierarchical structure (hub nodes connected to origin)
    hub_nodes = storage.get_hub_nodes(limit=5)
    use_hierarchical = len(hub_nodes) >= 1

    nodes = []

    if use_hierarchical:
        # Use hierarchical traversal from origin
        # This finds relevant nodes along the path, not just exact matches
        traversal_results = storage.hierarchical_traverse(
            query_embedding=processed.embedding,
            keywords=processed.keywords,
            max_depth=10,
            beam_width=3,
            relevance_threshold=0.2,  # Lower threshold to find more context
        )

        # Collect unique nodes (traversal returns (node, score, depth))
        seen_ids = set()
        for node, score, depth in traversal_results:
            if node.id not in seen_ids and len(nodes) < max_results:
                storage.touch_node(node.id)
                nodes.append(node)
                seen_ids.add(node.id)

        # If hierarchical traversal didn't find enough, supplement with hybrid search
        if len(nodes) < max_results:
            hybrid_results = storage.hybrid_search(
                keywords=processed.keywords,
                query_embedding=processed.embedding,
                limit=max_results - len(nodes),
            )
            for meta in hybrid_results:
                if meta.id not in seen_ids and len(nodes) < max_results:
                    node = storage.get_node(meta.id)
                    if node:
                        storage.touch_node(meta.id)
                        nodes.append(node)
                        seen_ids.add(meta.id)

    else:
        # Fall back to hybrid search (no hierarchical structure yet)
        results = storage.hybrid_search(
            keywords=processed.keywords,
            query_embedding=processed.embedding,
            limit=max_results * 2,
        )

        for meta in results[:max_results]:
            node = storage.get_node(meta.id)
            if node:
                storage.touch_node(meta.id)
                nodes.append(node)

    if not nodes:
        return [TextContent(
            type="text",
            text="No relevant knowledge found in the graph."
        )]

    # Record co-access for retrieved nodes
    if len(nodes) >= 2:
        storage.record_co_access([n.id for n in nodes])

    # Build output
    search_method = "hierarchical traversal" if use_hierarchical else "hybrid search"
    output_parts = [f"Found {len(nodes)} relevant knowledge items (via {search_method}):"]

    # Add embedding status info
    if processed.embedding_status == "loading":
        output_parts.append("(Semantic search loading, using keyword-only search)")
    elif processed.embedding_status == "unavailable":
        output_parts.append("(Using keyword-only search)")

    for i, node in enumerate(nodes, 1):
        output_parts.append(f"\n--- Result {i} ---")
        output_parts.append(f"Keywords: {', '.join(node.keywords[:5])}")
        output_parts.append(f"Source: {node.source_metadata.provenance}")
        if node.depth is not None:
            output_parts.append(f"Depth: {node.depth}")
        output_parts.append(f"Content:\n{node.content}")

    return [TextContent(type="text", text="\n".join(output_parts))]


async def handle_query(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_query tool."""
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return [TextContent(type="text", text="Error: query must be a non-empty string")]

    max_results = args.get("max_results", 5)
    if not isinstance(max_results, int) or max_results < 1:
        max_results = 5
    max_results = min(max_results, 100)

    return await asyncio.to_thread(_sync_query, query, max_results)


def _sync_persist(content: str, significance: str, keywords: list, source: str) -> list[TextContent]:
    """Synchronous persist implementation (runs in thread pool)."""
    origin_map = {
        "correction": KnowledgeOrigin.USER_CORRECTION,
        "discovery": KnowledgeOrigin.DISCOVERY,
        "decision": KnowledgeOrigin.DECISION,
        "context": KnowledgeOrigin.CONTEXT,
    }
    origin = origin_map.get(significance, KnowledgeOrigin.CONTEXT)

    initializer = get_initializer()
    result = initializer.add_knowledge(
        content=content,
        origin=origin,
        provenance=source,
        related_keywords=keywords,
    )

    if not result.success:
        return [TextContent(type="text", text=f"Failed to store: {result.message}")]

    if result.is_duplicate:
        return [TextContent(
            type="text",
            text=f"Knowledge already exists (node: {result.node_id[:8]}...) - {result.message}"
        )]

    return [TextContent(
        type="text",
        text=f"Knowledge stored successfully (node: {result.node_id[:8]}...)"
    )]


async def handle_persist(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_persist tool."""
    # Input validation
    content = args.get("content")
    if not isinstance(content, str) or not content.strip():
        return [TextContent(type="text", text="Error: content must be a non-empty string")]

    significance = args.get("significance", "context")
    if not isinstance(significance, str):
        significance = "context"

    keywords = args.get("keywords", [])
    if not isinstance(keywords, list):
        keywords = []
    keywords = [str(k) for k in keywords if k]

    source = args.get("source", "unknown")
    if not isinstance(source, str):
        source = "unknown"

    # Run blocking DB operations in thread pool
    return await asyncio.to_thread(_sync_persist, content, significance, keywords, source)


def _sync_initialize(path: Path) -> list[TextContent]:
    """Synchronous initialize implementation (runs in thread pool)."""
    initializer = get_initializer()
    try:
        if path.suffix.lower() == '.md':
            count = initializer.initialize_from_claude_md(path)
        else:
            content = path.read_text(encoding='utf-8')
            count = initializer.initialize_from_text(content, source_name=str(path))
        return [TextContent(type="text", text=f"Initialized graph with {count} nodes from {path.name}")]
    except UnicodeDecodeError:
        return [TextContent(type="text", text=f"Error: File is not valid UTF-8 text: {path.name}")]
    except Exception as e:
        logger.exception(f"Error initializing from {path}")
        return [TextContent(type="text", text=f"Error initializing: {e}")]


async def handle_initialize(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_initialize tool."""
    file_path = args.get("file_path")

    if not isinstance(file_path, str) or not file_path.strip():
        return [TextContent(type="text", text="Error: file_path must be a non-empty string")]

    path = Path(file_path).expanduser()

    # Security: Check path is within allowed directories (prevents path traversal)
    if not _is_path_allowed(path):
        logger.warning(f"Blocked access to path outside allowed directories: {path}")
        return [TextContent(
            type="text",
            text=f"Error: Access denied. Path must be within home directory or current working directory."
        )]

    if not path.exists():
        return [TextContent(type="text", text=f"Error: File not found: {path}")]

    if not path.is_file():
        return [TextContent(type="text", text=f"Error: Path is not a file: {path}")]

    # Check file size (prevent DoS with huge files)
    max_size = 10 * 1024 * 1024  # 10MB limit
    try:
        file_size = path.stat().st_size
        if file_size > max_size:
            return [TextContent(
                type="text",
                text=f"Error: File too large ({file_size / 1024 / 1024:.1f}MB). Max: 10MB"
            )]
    except OSError as e:
        return [TextContent(type="text", text=f"Error: Cannot access file: {e}")]

    # Run blocking operations in thread pool
    return await asyncio.to_thread(_sync_initialize, path)


def _sync_status() -> list[TextContent]:
    """Synchronous status implementation (runs in thread pool)."""
    storage = get_storage()
    stats = storage.get_stats()

    # Determine embedding status
    if not emb_module.is_available():
        emb_status = "not installed"
    elif emb_module.is_loading():
        emb_status = "loading..."
    elif emb_module.is_ready():
        emb_status = f"ready ({emb_module.get_model_signature()})"
    else:
        emb_status = "available (not loaded)"

    # Check if embeddings need reindexing
    if storage.embeddings_stale:
        emb_status += " [STALE - run reindex_embeddings]"

    status = [
        "Knowledge Graph Status:",
        f"  Database: {storage.db_path}",
        f"  Schema version: {stats['schema_version']}",
        f"  Nodes: {stats['nodes']} ({stats['validated_nodes']} validated)",
        f"  Edges: {stats['edges']}",
        f"  Embeddings: {stats['embedded_nodes']} ({stats['embedding_coverage']*100:.0f}% coverage)",
        f"  Embedding model: {emb_status}",
    ]

    # Show hierarchical structure info
    hub_nodes = storage.get_hub_nodes(limit=20)
    origin = storage.get_origin_node()
    if origin:
        status.append(f"\nHierarchical Structure:")
        status.append(f"  Origin node: {origin.id[:8]}...")
        status.append(f"  Hub nodes (depth=1): {len(hub_nodes)}")
        if hub_nodes:
            status.append("  Hubs:")
            for hub in hub_nodes[:5]:
                kw = ', '.join(hub.keywords[:2]) if hub.keywords else "no keywords"
                status.append(f"    - [{hub.id[:8]}...] {kw}")
            if len(hub_nodes) > 5:
                status.append(f"    ... and {len(hub_nodes) - 5} more")

    if stats['nodes'] > 0:
        top_nodes = storage.get_top_nodes(limit=5)
        status.append("\nTop nodes by connectivity:")
        for node in top_nodes:
            status.append(f"  - {node.keywords[:3]}: {node.preview[:50]}...")

    return [TextContent(type="text", text="\n".join(status))]


async def handle_status(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_status tool."""
    return await asyncio.to_thread(_sync_status)


def _sync_browse(node_id: str | None, limit: int) -> list[TextContent]:
    """Synchronous browse implementation (runs in thread pool).

    Shows hierarchical navigation:
    - No node_id: shows origin and hub nodes (tree roots)
    - With node_id: shows node, its parent, and children
    """
    storage = get_storage()

    if node_id:
        node = storage.get_node(node_id)
        if not node:
            return [TextContent(type="text", text=f"Node not found: {node_id}")]

        # Build hierarchical view
        output = [
            f"=== Node: {node_id[:8]}... ===",
            f"Depth: {node.depth if node.depth is not None else 'unknown'}",
            f"Keywords: {', '.join(node.keywords)}",
            f"Content:\n{node.content}\n",
        ]

        # Show parent (path upward)
        parent_info = storage.get_parent(node_id)
        if parent_info:
            parent_node, weight = parent_info
            output.append(f"--- Parent (depth {parent_node.depth}) ---")
            parent_preview = parent_node.content[:80] + "..." if len(parent_node.content) > 80 else parent_node.content
            output.append(f"  [{weight:.2f}] {parent_node.id[:8]}... | {', '.join(parent_node.keywords[:3])}")
            output.append(f"         {parent_preview}")
        else:
            if node.depth == 0:
                output.append("--- Parent: None (this is the origin) ---")
            else:
                output.append("--- Parent: Not connected ---")

        # Show children (path downward)
        children = storage.get_children(node_id, limit=limit)
        if children:
            output.append(f"\n--- Children ({len(children)}) ---")
            for meta, weight in children:
                output.append(f"  [{weight:.2f}] {meta.id[:8]}... | {', '.join(meta.keywords[:3])}")
                output.append(f"         {meta.preview[:60]}...")
        else:
            output.append("\n--- Children: None (leaf node) ---")

        # Also show cross-links (siblings/cousins with similar content)
        connected = storage.get_connected_nodes(node_id, limit=limit)
        # Filter out parent and children to show only cross-links
        parent_id = parent_info[0].id if parent_info else None
        child_ids = {meta.id for meta, _ in children}
        cross_links = [(m, w) for m, w in connected if m.id != parent_id and m.id not in child_ids]

        if cross_links:
            output.append(f"\n--- Cross-links ({len(cross_links)}) ---")
            for meta, weight in cross_links[:5]:  # Limit cross-links shown
                output.append(f"  [{weight:.2f}] {meta.id[:8]}... | {', '.join(meta.keywords[:3])}")

        return [TextContent(type="text", text="\n".join(output))]
    else:
        # Show hierarchical overview: origin -> hubs
        origin = storage.get_origin_node()

        if not origin:
            return [TextContent(type="text", text="Knowledge graph not initialized (no origin node).")]

        output = [
            "=== Knowledge Graph Hierarchy ===\n",
            f"Origin: {origin.id[:8]}...",
            f"Keywords: {', '.join(origin.keywords)}",
            f"Content: {origin.content[:100]}...\n" if len(origin.content) > 100 else f"Content: {origin.content}\n",
        ]

        # Get hub nodes (direct children of origin)
        hubs = storage.get_hub_nodes(limit=limit)

        if hubs:
            output.append(f"--- Hub Nodes ({len(hubs)}) ---")
            output.append("(Primary branches of knowledge - browse with node_id for details)\n")

            for hub in hubs:
                # Get children count for each hub
                hub_children = storage.get_children(hub.id, limit=100)
                child_count = len(hub_children)

                hub_preview = hub.content[:60] + "..." if len(hub.content) > 60 else hub.content
                output.append(f"  {hub.id[:8]}... | {', '.join(hub.keywords[:4])}")
                output.append(f"    Children: {child_count} | {hub_preview}")
                output.append("")
        else:
            # Fallback to top nodes if no hierarchy exists
            top_nodes = storage.get_top_nodes(limit=limit)
            if top_nodes:
                output.append("--- Top Nodes (no hub structure yet) ---\n")
                for node in top_nodes:
                    output.append(
                        f"  [{node.effective_level:.2f}] {node.id[:8]}... "
                        f"| {', '.join(node.keywords[:3])} | {node.preview[:40]}..."
                    )
            else:
                output.append("No knowledge nodes found (graph is empty except for origin).")

        return [TextContent(type="text", text="\n".join(output))]


async def handle_browse(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_browse tool."""
    node_id = args.get("node_id")
    if node_id is not None and not isinstance(node_id, str):
        node_id = None

    limit = args.get("limit", 10)
    if not isinstance(limit, int) or limit < 1:
        limit = 10
    limit = min(limit, 100)

    return await asyncio.to_thread(_sync_browse, node_id, limit)


def _sync_maintain(action: str, edge_threshold: int, node_id: str | None = None) -> list[TextContent]:
    """Synchronous maintain implementation (runs in thread pool)."""
    storage = get_storage()
    initializer = get_initializer()

    if action == "check":
        config = SplitConfig(edge_threshold=edge_threshold)
        splitter = NodeSplitter(storage, config)
        overweight = splitter.find_overweight_nodes()

        if not overweight:
            return [TextContent(
                type="text",
                text=f"No overweight nodes found (threshold: {edge_threshold} edges)"
            )]

        output = [f"Found {len(overweight)} overweight nodes:\n"]
        for node_id in overweight:
            node = storage.get_node(node_id)
            edges = storage.get_edges_from(node_id)
            if node:
                output.append(
                    f"  {node_id[:8]}... | {len(edges)} edges | {node.keywords[:3]}"
                )

        return [TextContent(type="text", text="\n".join(output))]

    elif action == "split_overweight":
        config = SplitConfig(edge_threshold=edge_threshold)
        splitter = NodeSplitter(storage, config)
        results = splitter.auto_split_all()

        if not results:
            return [TextContent(type="text", text="No nodes needed splitting.")]

        output = [f"Split {len(results)} nodes:\n"]
        for original_id, subtopic_ids in results.items():
            original = storage.get_node(original_id)
            name = original.keywords[0] if original and original.keywords else original_id[:8]
            output.append(f"  {name} -> {len(subtopic_ids)} subtopics")

            for sub_id in subtopic_ids:
                sub = storage.get_node(sub_id)
                if sub:
                    output.append(f"    - {sub.keywords[:3]}")

        return [TextContent(type="text", text="\n".join(output))]

    elif action == "decay_edges":
        decayed, deleted = storage.decay_edges()
        return [TextContent(
            type="text",
            text=f"Edge decay complete: {decayed} edges decayed, {deleted} edges removed"
        )]

    elif action == "backfill_embeddings":
        count = initializer.backfill_embeddings()
        if count == 0:
            return [TextContent(
                type="text",
                text="No nodes needed embedding backfill (all have embeddings or model unavailable)"
            )]
        return [TextContent(
            type="text",
            text=f"Backfilled embeddings for {count} nodes"
        )]

    elif action == "garbage_collect":
        result = storage.garbage_collect()
        if result["nodes_removed"] == 0 and result["edges_removed"] == 0:
            return [TextContent(
                type="text",
                text="No garbage to collect (graph is clean)"
            )]
        return [TextContent(
            type="text",
            text=(
                f"Garbage collection complete: "
                f"{result['nodes_removed']} orphan nodes, "
                f"{result['edges_removed']} weak edges removed, "
                f"{result['bytes_freed'] / 1024:.1f}KB freed"
            )
        )]

    elif action == "reindex_embeddings":
        result = storage.reindex_embeddings()
        if result["updated"] == 0 and result["failed"] == 0:
            return [TextContent(
                type="text",
                text="No nodes to reindex (or embeddings not available)"
            )]
        return [TextContent(
            type="text",
            text=(
                f"Reindexed embeddings: "
                f"{result['updated']} updated, {result['failed']} failed"
            )
        )]

    elif action == "update_depths":
        count = storage.update_node_depths()
        hub_count = len(storage.get_hub_nodes(limit=100))
        return [TextContent(
            type="text",
            text=(
                f"Updated depths for {count} nodes. "
                f"Graph has {hub_count} hub nodes connected to origin."
            )
        )]

    elif action == "promote_to_hub":
        if not node_id:
            return [TextContent(
                type="text",
                text="Error: node_id is required for promote_to_hub action"
            )]

        # Check node exists
        node = storage.get_node(node_id)
        if not node:
            return [TextContent(type="text", text=f"Node not found: {node_id}")]

        # Connect to origin
        success = storage.connect_to_origin(node_id, weight=0.7)
        if success:
            return [TextContent(
                type="text",
                text=(
                    f"Promoted node {node_id[:8]}... to hub. "
                    f"Keywords: {', '.join(node.keywords[:3])}"
                )
            )]
        else:
            return [TextContent(
                type="text",
                text=f"Node {node_id[:8]}... is already a hub (connected to origin)"
            )]

    elif action == "auto_promote_hubs":
        promoted = storage.auto_promote_hubs()
        if not promoted:
            # Check for candidates that didn't qualify
            candidates = storage.find_hub_candidates(limit=5)
            if candidates:
                output = ["No nodes met promotion criteria. Top candidates:"]
                for node, stats in candidates:
                    kw = ', '.join(node.keywords[:2]) if node.keywords else "no keywords"
                    output.append(
                        f"  {node.id[:8]}... ({kw}) - "
                        f"edges={stats['total_edges']}, children={stats['children']}, "
                        f"score={stats['hub_score']:.2f}"
                    )
                return [TextContent(type="text", text="\n".join(output))]
            return [TextContent(type="text", text="No hub candidates found.")]

        output = [f"Auto-promoted {len(promoted)} nodes to hubs:"]
        for node_id in promoted:
            node = storage.get_node(node_id)
            if node:
                kw = ', '.join(node.keywords[:3]) if node.keywords else "no keywords"
                output.append(f"  - {node_id[:8]}... ({kw})")
        return [TextContent(type="text", text="\n".join(output))]

    elif action == "reconnect_orphans":
        result = storage.reconnect_orphans()
        if result["found"] == 0:
            return [TextContent(type="text", text="No orphaned nodes found - graph is fully connected.")]
        return [TextContent(
            type="text",
            text=(
                f"Reconnected orphaned nodes:\n"
                f"  Found: {result['found']}\n"
                f"  Attached to existing hubs: {result['attached_to_hub']}\n"
                f"  Made into new hubs: {result['made_hub']}\n"
                f"  Failed: {result['failed']}"
            )
        )]

    else:
        return [TextContent(type="text", text=f"Unknown action: {action}")]


async def handle_maintain(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_maintain tool."""
    valid_actions = ("check", "split_overweight", "decay_edges", "backfill_embeddings", "garbage_collect", "reindex_embeddings", "update_depths", "promote_to_hub", "auto_promote_hubs", "reconnect_orphans")
    action = args.get("action", "check")
    if not isinstance(action, str) or action not in valid_actions:
        return [TextContent(
            type="text",
            text=f"Error: action must be one of: {', '.join(valid_actions)}"
        )]

    edge_threshold = args.get("edge_threshold", 15)
    if not isinstance(edge_threshold, int) or edge_threshold < 1:
        edge_threshold = 15
    edge_threshold = min(edge_threshold, 1000)

    node_id = args.get("node_id")
    if node_id is not None and not isinstance(node_id, str):
        node_id = None

    return await asyncio.to_thread(_sync_maintain, action, edge_threshold, node_id)


def _sync_visualize() -> list[TextContent]:
    """Generate HTML visualization of the knowledge graph with origin-centric layout."""
    import json
    from .storage import ORIGIN_NODE_ID
    storage = get_storage()

    nodes = []
    edges = []
    seen_edges = set()

    # Color scheme based on depth
    depth_colors = {
        0: {"background": "#e74c3c", "border": "#c0392b"},  # Origin - red
        1: {"background": "#f39c12", "border": "#d68910"},  # Hubs - orange
        2: {"background": "#3498db", "border": "#2980b9"},  # Level 2 - blue
        3: {"background": "#9b59b6", "border": "#8e44ad"},  # Level 3 - purple
        4: {"background": "#1abc9c", "border": "#16a085"},  # Level 4 - teal
    }
    default_color = {"background": "#4a69bd", "border": "#1e3799"}  # Deeper/unknown

    # Size based on depth (origin largest, gets smaller with depth)
    def get_size(depth):
        if depth is None:
            return 15
        if depth == 0:
            return 40  # Origin
        if depth == 1:
            return 30  # Hubs
        if depth == 2:
            return 22
        return max(12, 25 - depth * 3)

    hub_count = 0
    for node in storage.get_all_nodes():
        preview = node.content.replace('\n', ' ')[:100] + "..."
        depth = node.depth

        # Get color based on depth
        color = depth_colors.get(depth, default_color)

        # Special handling for origin
        is_origin = node.id == ORIGIN_NODE_ID
        label = "ORIGIN" if is_origin else (node.keywords[0] if node.keywords else node.id[:8])

        if depth == 1:
            hub_count += 1

        node_data = {
            "id": node.id,
            "label": label,
            "title": f"<b>{', '.join(node.keywords[:3])}</b><br>Depth: {depth}<br>{preview}<br><i>{node.source_metadata.provenance}</i>",
            "size": get_size(depth),
            "color": color,
        }

        # Fix origin at center
        if is_origin:
            node_data["fixed"] = True
            node_data["x"] = 0
            node_data["y"] = 0

        nodes.append(node_data)

        for edge in storage.get_edges_from(node.id):
            edge_key = tuple(sorted([edge.source_id, edge.target_id]))
            if edge_key not in seen_edges:
                seen_edges.add(edge_key)

                # Color edges based on type
                edge_color = "#555"
                if edge.relationship_type == "hub_connection":
                    edge_color = "#e74c3c"  # Red for origin connections
                elif edge.relationship_type == "parent_child":
                    edge_color = "#3498db"  # Blue for parent-child
                elif edge.relationship_type == "cross_link":
                    edge_color = "#2ecc71"  # Green for cross-links

                edges.append({
                    "from": edge.source_id,
                    "to": edge.target_id,
                    "value": edge.weight,
                    "color": edge_color,
                })

    html = f'''<!DOCTYPE html>
<html>
<head>
    <title>Neural Knowledge Graph</title>
    <script src="https://unpkg.com/vis-network/standalone/umd/vis-network.min.js"></script>
    <style>
        body {{ font-family: system-ui; margin: 0; padding: 20px; background: #1a1a2e; color: #eee; }}
        h1 {{ margin: 0 0 10px; font-size: 1.5em; }}
        .stats {{ color: #888; margin-bottom: 15px; }}
        .legend {{ display: flex; gap: 20px; margin-bottom: 15px; flex-wrap: wrap; }}
        .legend-item {{ display: flex; align-items: center; gap: 5px; font-size: 0.85em; }}
        .legend-dot {{ width: 12px; height: 12px; border-radius: 50%; }}
        #graph {{ width: 100%; height: calc(100vh - 140px); border: 1px solid #333; border-radius: 8px; background: #16213e; }}
    </style>
</head>
<body>
    <h1>Neural Knowledge Graph</h1>
    <div class="stats">{len(nodes)} nodes, {len(edges)} edges, {hub_count} hubs</div>
    <div class="legend">
        <div class="legend-item"><div class="legend-dot" style="background:#e74c3c"></div> Origin</div>
        <div class="legend-item"><div class="legend-dot" style="background:#f39c12"></div> Hubs (depth 1)</div>
        <div class="legend-item"><div class="legend-dot" style="background:#3498db"></div> Depth 2</div>
        <div class="legend-item"><div class="legend-dot" style="background:#9b59b6"></div> Depth 3</div>
        <div class="legend-item"><div class="legend-dot" style="background:#1abc9c"></div> Depth 4+</div>
    </div>
    <div id="graph"></div>
    <script>
        const nodes = new vis.DataSet({json.dumps(nodes)});
        const edges = new vis.DataSet({json.dumps(edges)});
        const container = document.getElementById("graph");
        const options = {{
            nodes: {{
                shape: "dot",
                font: {{ color: "#fff", size: 12 }},
            }},
            edges: {{
                smooth: {{ type: "continuous" }},
                width: 1.5,
            }},
            physics: {{
                stabilization: {{ iterations: 150 }},
                barnesHut: {{
                    gravitationalConstant: -4000,
                    springLength: 120,
                    springConstant: 0.04,
                    centralGravity: 0.3,
                }},
            }},
            interaction: {{ hover: true, tooltipDelay: 100 }},
            layout: {{
                improvedLayout: true,
            }},
        }};
        new vis.Network(container, {{ nodes, edges }}, options);
    </script>
</body>
</html>'''

    # Write to file in current working directory
    output_path = Path.cwd() / "knowledge-graph.html"
    output_path.write_text(html)

    return [TextContent(
        type="text",
        text=f"Generated visualization: {output_path}\nOpen in browser to view interactive graph."
    )]


async def handle_visualize(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_visualize tool."""
    return await asyncio.to_thread(_sync_visualize)


def _sync_feedback(node_id: str, query: str, helpful: bool) -> list[TextContent]:
    """Synchronous feedback implementation (runs in thread pool)."""
    storage = get_storage()

    # Check node exists
    node = storage.get_node(node_id)
    if not node:
        return [TextContent(type="text", text=f"Node not found: {node_id}")]

    # Record feedback
    success = storage.record_retrieval_feedback(node_id, query, helpful)

    if success:
        feedback_type = "positive" if helpful else "negative"
        return [TextContent(
            type="text",
            text=f"Recorded {feedback_type} feedback for node {node_id[:8]}..."
        )]
    else:
        return [TextContent(type="text", text="Failed to record feedback")]


async def handle_feedback(args: dict[str, Any]) -> list[TextContent]:
    """Handle nkg_feedback tool."""
    node_id = args.get("node_id")
    if not isinstance(node_id, str) or not node_id.strip():
        return [TextContent(type="text", text="Error: node_id must be a non-empty string")]

    helpful = args.get("helpful")
    if not isinstance(helpful, bool):
        return [TextContent(type="text", text="Error: helpful must be a boolean")]

    # Query is optional, default to empty string
    query = args.get("query", "")
    if not isinstance(query, str):
        query = ""

    return await asyncio.to_thread(_sync_feedback, node_id, query, helpful)


async def run_server():
    """Run the MCP server."""
    # Start loading embedding model in background (non-blocking)
    if emb_module.is_available():
        emb_module.load_model_async()
        logger.info("Started loading embedding model in background")

    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def main():
    """Entry point."""
    asyncio.run(run_server())


if __name__ == "__main__":
    main()
