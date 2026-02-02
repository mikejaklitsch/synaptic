"""Initialize knowledge graph from claude.md and other sources."""

import re
import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from .models import Node, Edge, KnowledgeOrigin
from .storage import GraphStorage, ORIGIN_NODE_ID
from .keywords import extract_keywords, keyword_overlap_score
from . import embeddings
from .config import get_config
from .validation import validate_content, sanitize_content, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class ParsedSection:
    """A section extracted from a markdown document."""
    heading: str
    level: int  # 1 for #, 2 for ##, etc.
    content: str
    parent_heading: str | None = None


@dataclass
class PersistResult:
    """Result of a persist operation."""
    success: bool
    node_id: Optional[str] = None
    message: str = ""
    is_duplicate: bool = False
    merged_with: Optional[str] = None


class GraphInitializer:
    """Initialize a knowledge graph from source documents."""

    def __init__(self, storage: GraphStorage):
        self.storage = storage
        self.config = get_config()

    def initialize_from_claude_md(self, claude_md_path: str | Path) -> int:
        """
        Initialize the graph from a claude.md file.

        Returns the number of nodes created.
        """
        path = Path(claude_md_path)
        if not path.exists():
            raise FileNotFoundError(f"claude.md not found at {path}")

        content = path.read_text(encoding='utf-8')
        return self.initialize_from_markdown(content, source_name=str(path))

    def initialize_from_markdown(self, content: str, source_name: str = "markdown") -> int:
        """
        Initialize the graph from markdown content.

        Creates a hierarchical structure based on heading levels:
        - H1 sections become hubs (connected to origin)
        - H2 sections connect to their parent H1
        - H3 sections connect to their parent H2, etc.

        Returns the number of nodes created.
        """
        sections = self._parse_markdown_sections(content)

        if not sections:
            return 0

        # Track nodes by heading for parent lookup
        # Maps (level, heading) -> node_id
        heading_to_node: dict[str, str] = {}
        # Track current parent at each level
        parent_stack: list[tuple[int, str]] = []  # [(level, node_id), ...]

        nodes: list[Node] = []
        for section in sections:
            if not section.content.strip():
                continue

            keywords = extract_keywords(section.content)

            # Add heading as a keyword
            heading_words = re.findall(r'\b[a-zA-Z]{3,}\b', section.heading.lower())
            keywords = list(set(keywords + heading_words))

            provenance = f"{source_name}:{section.heading}"

            # Generate embedding if available
            embedding = None
            if embeddings.is_available():
                embedding = embeddings.encode(section.content)

            node = Node.create(
                content=section.content,
                keywords=keywords,
                origin=KnowledgeOrigin.INITIALIZATION,
                provenance=provenance,
                embedding=embedding,
            )
            node.validated = True  # Initialization content is pre-validated
            self.storage.add_node(node)
            nodes.append(node)

            # Determine hierarchy based on heading level
            level = section.level

            # Pop parents that are at same level or deeper
            while parent_stack and parent_stack[-1][0] >= level:
                parent_stack.pop()

            if level == 0:
                # Preamble - connect to origin as a hub
                self.storage.connect_to_origin(node.id, weight=0.6)
                node.depth = 1
            elif level == 1:
                # H1 - connect to origin as a hub
                self.storage.connect_to_origin(node.id, weight=0.7)
                node.depth = 1
            elif parent_stack:
                # Connect to parent
                parent_level, parent_id = parent_stack[-1]
                edge = Edge(
                    source_id=parent_id,
                    target_id=node.id,
                    weight=0.6,
                    relationship_type="parent_child",
                )
                self.storage.add_edge(edge)

                # Set depth based on parent
                parent_node = self.storage.get_node(parent_id)
                if parent_node and parent_node.depth is not None:
                    node.depth = parent_node.depth + 1
            else:
                # No parent found, connect to origin
                self.storage.connect_to_origin(node.id, weight=0.5)
                node.depth = 1

            # Update depth in database
            if node.depth is not None:
                with self.storage._connection() as conn:
                    conn.execute(
                        "UPDATE nodes SET depth = ? WHERE id = ?",
                        (node.depth, node.id)
                    )

            # Add to parent stack
            parent_stack.append((level, node.id))
            heading_to_node[section.heading] = node.id

        # Also create similarity-based edges (cross-links between related topics)
        self._create_similarity_edges(nodes)

        return len(nodes)

    def initialize_from_text(
        self,
        text: str,
        source_name: str,
        chunk_size: int = 1000,
        chunk_overlap: int = 100,
    ) -> int:
        """
        Initialize from plain text by chunking.

        For non-markdown documents. First chunk becomes a hub,
        subsequent chunks connect to it as children.
        """
        chunks = self._chunk_text(text, chunk_size, chunk_overlap)
        nodes: list[Node] = []
        hub_node_id: str | None = None

        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue

            keywords = extract_keywords(chunk)
            provenance = f"{source_name}:chunk_{i}"

            # Generate embedding if available
            embedding = None
            if embeddings.is_available():
                embedding = embeddings.encode(chunk)

            node = Node.create(
                content=chunk,
                keywords=keywords,
                origin=KnowledgeOrigin.INITIALIZATION,
                provenance=provenance,
                embedding=embedding,
            )
            node.validated = True
            self.storage.add_node(node)
            nodes.append(node)

            if i == 0:
                # First chunk becomes a hub
                self.storage.connect_to_origin(node.id, weight=0.6)
                hub_node_id = node.id
                node.depth = 1
            elif hub_node_id:
                # Connect subsequent chunks to the hub
                edge = Edge(
                    source_id=hub_node_id,
                    target_id=node.id,
                    weight=0.5,
                    relationship_type="parent_child",
                )
                self.storage.add_edge(edge)
                node.depth = 2

            # Update depth in database
            if node.depth is not None:
                with self.storage._connection() as conn:
                    conn.execute(
                        "UPDATE nodes SET depth = ? WHERE id = ?",
                        (node.depth, node.id)
                    )

        # Create cross-links between similar chunks
        self._create_similarity_edges(nodes)
        return len(nodes)

    def add_knowledge(
        self,
        content: str,
        origin: KnowledgeOrigin,
        provenance: str,
        related_keywords: list[str] | None = None,
        skip_validation: bool = False,
        skip_dedup: bool = False,
        parent_node_id: str | None = None,
    ) -> PersistResult:
        """
        Add a single piece of knowledge to the graph.

        Features:
        - Content validation (rejects garbage)
        - Deduplication (merges with similar existing nodes)
        - Embedding generation for semantic search
        - Hierarchical placement (finds best parent or uses provided one)
        - Smart edge creation to similar nodes

        Args:
            parent_node_id: Optional explicit parent node. If not provided,
                           the system finds the best parent based on similarity.

        Returns PersistResult with success status and details.
        """
        # Sanitize content
        content = sanitize_content(content)

        # Validate content
        if not skip_validation:
            validation = validate_content(content, self.config.validation)
            if not validation.valid:
                return PersistResult(
                    success=False,
                    message=f"Validation failed: {validation.reason}"
                )

        # Check for exact duplicates by hash
        if not skip_dedup:
            existing = self.storage.find_by_content_hash(content)
            if existing:
                # Exact duplicate - just touch the existing node
                self.storage.touch_node(existing.id)
                return PersistResult(
                    success=True,
                    node_id=existing.id,
                    message="Exact duplicate found, updated access time",
                    is_duplicate=True,
                )

        # Generate embedding
        embedding = None
        if embeddings.is_available():
            embedding = embeddings.encode(content)

        # Check for semantic duplicates
        if not skip_dedup and embedding is not None:
            similar = self.storage.find_similar_by_embedding(
                embedding,
                threshold=self.config.validation.duplicate_threshold,
                limit=1,
            )
            if similar:
                existing_node, similarity = similar[0]
                # Very similar content - merge instead of creating new
                if similarity >= self.config.validation.duplicate_threshold:
                    # Update existing node if new content is longer/better
                    if len(content) > len(existing_node.content) * 1.2:
                        self.storage.update_node_content(
                            existing_node.id,
                            content,
                            reason=f"Merged with similar content from {provenance}"
                        )
                        # Update embedding
                        self.storage.update_node_embedding(existing_node.id, embedding)
                    else:
                        self.storage.touch_node(existing_node.id)

                    return PersistResult(
                        success=True,
                        node_id=existing_node.id,
                        message=f"Merged with similar existing node (similarity: {similarity:.2f})",
                        is_duplicate=True,
                        merged_with=existing_node.id,
                    )

        # Extract keywords
        keywords = extract_keywords(content)
        if related_keywords:
            keywords = list(set(keywords + related_keywords))

        # Create node
        node = Node.create(
            content=content,
            keywords=keywords,
            origin=origin,
            provenance=provenance,
            embedding=embedding,
        )
        node.validated = not skip_validation
        self.storage.add_node(node)

        # Find best parent and attach to hierarchy
        self._attach_to_hierarchy(node, parent_node_id)

        # Find similar existing nodes and create cross-link edges
        self._connect_to_similar_nodes(node)

        return PersistResult(
            success=True,
            node_id=node.id,
            message="Knowledge stored successfully",
        )

    def _attach_to_hierarchy(self, node: Node, explicit_parent_id: str | None = None):
        """
        Attach a new node to the graph hierarchy.

        If explicit_parent_id is provided, uses that.
        Otherwise, finds the best parent based on semantic similarity.
        If no good parent is found, connects to origin as a new hub.
        """
        config = self.config.edges

        # If explicit parent provided, use it
        if explicit_parent_id:
            parent = self.storage.get_node(explicit_parent_id)
            if parent:
                edge = Edge(
                    source_id=explicit_parent_id,
                    target_id=node.id,
                    weight=0.6,
                    relationship_type="parent_child",
                )
                self.storage.add_edge(edge)
                node.depth = (parent.depth or 0) + 1
                with self.storage._connection() as conn:
                    conn.execute(
                        "UPDATE nodes SET depth = ? WHERE id = ?",
                        (node.depth, node.id)
                    )
                return

        # Find best parent using embedding similarity
        if node.embedding is not None:
            # Get hub nodes first - prefer attaching to existing branches
            hubs = self.storage.get_hub_nodes(limit=20)

            best_parent: Node | None = None
            best_similarity = 0.0

            # Check hubs and their children for best match
            candidates = []
            for hub in hubs:
                if hub.embedding is not None:
                    sim = embeddings.cosine_similarity(node.embedding, hub.embedding)
                    candidates.append((hub, sim))

                # Also check hub's children
                for edge in self.storage.get_edges_from(hub.id):
                    if edge.relationship_type == "parent_child":
                        child = self.storage.get_node(edge.target_id)
                        if child and child.embedding is not None:
                            sim = embeddings.cosine_similarity(node.embedding, child.embedding)
                            candidates.append((child, sim))

            # Find best match above threshold
            parent_threshold = 0.5  # Need reasonable similarity to be a child
            for candidate, sim in candidates:
                if sim > best_similarity and sim >= parent_threshold:
                    best_similarity = sim
                    best_parent = candidate

            if best_parent:
                # Connect to best parent
                edge = Edge(
                    source_id=best_parent.id,
                    target_id=node.id,
                    weight=0.4 + best_similarity * 0.2,  # Weight based on similarity
                    relationship_type="parent_child",
                )
                self.storage.add_edge(edge)
                node.depth = (best_parent.depth or 0) + 1
                with self.storage._connection() as conn:
                    conn.execute(
                        "UPDATE nodes SET depth = ? WHERE id = ?",
                        (node.depth, node.id)
                    )
                return

        # No good parent found - check if we should create a new hub
        # or attach to a weakly-related hub
        hubs = self.storage.get_hub_nodes(limit=10)
        if hubs and node.embedding is not None:
            # Find most similar hub even if below threshold
            best_hub = None
            best_sim = 0.0
            for hub in hubs:
                if hub.embedding is not None:
                    sim = embeddings.cosine_similarity(node.embedding, hub.embedding)
                    if sim > best_sim:
                        best_sim = sim
                        best_hub = hub

            if best_hub and best_sim >= 0.3:
                # Attach to most related hub as child
                edge = Edge(
                    source_id=best_hub.id,
                    target_id=node.id,
                    weight=0.3 + best_sim * 0.2,
                    relationship_type="parent_child",
                )
                self.storage.add_edge(edge)
                node.depth = (best_hub.depth or 0) + 1
                with self.storage._connection() as conn:
                    conn.execute(
                        "UPDATE nodes SET depth = ? WHERE id = ?",
                        (node.depth, node.id)
                    )
                return

        # No hubs or very unrelated - create as new hub
        self.storage.connect_to_origin(node.id, weight=0.4)
        node.depth = 1
        with self.storage._connection() as conn:
            conn.execute(
                "UPDATE nodes SET depth = ? WHERE id = ?",
                (node.depth, node.id)
            )

    def _connect_to_similar_nodes(
        self,
        node: Node,
        max_connections: int = None,
    ):
        """
        Connect a new node to existing similar nodes.

        Uses both keyword overlap and embedding similarity when available.
        Applies distance-aware rules: closer nodes need higher similarity
        to justify a direct edge (since they're already connected via shared paths).
        """
        config = self.config.edges
        max_connections = max_connections or config.max_connections_on_create

        if not node.keywords:
            return

        # Find candidate nodes by keywords
        similar_nodes = self.storage.search_by_keywords(
            node.keywords,
            limit=max_connections * 3  # Get more candidates for filtering
        )

        connections_made = 0
        for similar in similar_nodes:
            if similar.id == node.id:
                continue
            if connections_made >= max_connections:
                break

            # Calculate keyword overlap
            kw_overlap = self._expanded_keyword_overlap(node.keywords, similar.keywords)

            # Calculate embedding similarity if available
            emb_similarity = 0.0
            similar_node = None
            if node.embedding is not None:
                similar_node = self.storage.get_node(similar.id)
                if similar_node and similar_node.embedding is not None:
                    emb_similarity = embeddings.cosine_similarity(
                        node.embedding,
                        similar_node.embedding
                    )

            # Calculate combined similarity score
            if node.embedding is not None and emb_similarity > 0:
                combined_similarity = 0.3 * kw_overlap + 0.7 * emb_similarity
            else:
                combined_similarity = kw_overlap

            # Apply distance-aware threshold
            if config.distance_aware_connections:
                # Check existing graph distance between nodes
                graph_distance = self.storage.get_graph_distance(node.id, similar.id)

                if graph_distance is not None and graph_distance > 0:
                    # Closer nodes need higher similarity to justify direct edge
                    # Formula: threshold = base + (penalty / distance)
                    required_similarity = (
                        config.base_similarity_threshold +
                        config.distance_penalty / graph_distance
                    )
                else:
                    # Unconnected nodes use base threshold
                    required_similarity = config.base_similarity_threshold

                should_connect = combined_similarity >= required_similarity
            else:
                # Original logic without distance awareness
                if config.require_both_signals:
                    should_connect = (
                        kw_overlap >= config.min_similarity_keywords and
                        (emb_similarity >= config.min_similarity_embedding or node.embedding is None)
                    )
                else:
                    should_connect = (
                        kw_overlap >= config.min_similarity_keywords or
                        emb_similarity >= config.min_similarity_embedding
                    )

            if should_connect:
                # Scale weight to appropriate range
                weight = 0.2 + combined_similarity * 0.4  # Range: 0.2 to 0.6

                edge = Edge(
                    source_id=node.id,
                    target_id=similar.id,
                    weight=min(weight, config.max_initial_weight),
                    relationship_type="similar_content",
                )
                self.storage.add_edge(edge)
                connections_made += 1

                # Invalidate depth cache since graph structure changed
                # New edges might create shorter paths to origin
                if similar_node:
                    self.storage._invalidate_level_cache(node.id)
                    self.storage._invalidate_level_cache(similar.id)

    def _expanded_keyword_overlap(self, kw1: list[str], kw2: list[str]) -> float:
        """
        Calculate keyword overlap with expanded matching.

        Splits phrases into words for better matching.
        """
        if not kw1 or not kw2:
            return 0.0

        # Expand keywords to individual words
        words1 = set()
        for kw in kw1:
            words1.update(kw.lower().split())

        words2 = set()
        for kw in kw2:
            words2.update(kw.lower().split())

        intersection = len(words1 & words2)
        union = len(words1 | words2)

        if union == 0:
            return 0.0

        return intersection / union

    def _parse_markdown_sections(self, content: str) -> list[ParsedSection]:
        """Parse markdown into sections based on headings."""
        sections: list[ParsedSection] = []
        lines = content.split('\n')

        current_section: ParsedSection | None = None
        current_content_lines: list[str] = []
        heading_stack: list[tuple[int, str]] = []

        for line in lines:
            heading_match = re.match(r'^(#{1,6})\s+(.+)$', line)

            if heading_match:
                if current_section:
                    current_section.content = '\n'.join(current_content_lines).strip()
                    if current_section.content:
                        sections.append(current_section)
                elif current_content_lines:
                    preamble_content = '\n'.join(current_content_lines).strip()
                    if preamble_content:
                        sections.append(ParsedSection(
                            heading="Preamble",
                            level=0,
                            content=preamble_content,
                        ))

                level = len(heading_match.group(1))
                heading = heading_match.group(2).strip()

                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()

                parent = heading_stack[-1][1] if heading_stack else None
                heading_stack.append((level, heading))

                current_section = ParsedSection(
                    heading=heading,
                    level=level,
                    content="",
                    parent_heading=parent,
                )
                current_content_lines = []
            else:
                current_content_lines.append(line)

        if current_section:
            current_section.content = '\n'.join(current_content_lines).strip()
            if current_section.content:
                sections.append(current_section)

        if not sections and content.strip():
            sections.append(ParsedSection(
                heading="Document",
                level=1,
                content=content.strip(),
            ))

        return sections

    def _chunk_text(
        self,
        text: str,
        chunk_size: int,
        overlap: int,
    ) -> list[str]:
        """Split text into overlapping chunks."""
        if chunk_size < 1:
            chunk_size = 1000
        if overlap < 0:
            overlap = 0
        if overlap >= chunk_size:
            overlap = chunk_size // 2

        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size

            if end < len(text):
                search_start = end - int(chunk_size * 0.2)
                sentence_end = -1

                for pattern in ['. ', '.\n', '! ', '!\n', '? ', '?\n']:
                    idx = text.rfind(pattern, search_start, end)
                    if idx > sentence_end:
                        sentence_end = idx + 1

                if sentence_end > search_start:
                    end = sentence_end

            chunks.append(text[start:end].strip())
            next_start = end - overlap
            if next_start <= start:
                next_start = start + 1
            start = next_start

        return chunks

    def _create_similarity_edges(self, nodes: list[Node]):
        """
        Create cross-link edges between semantically similar nodes.

        These are edges between nodes that aren't directly related in the
        document hierarchy but share semantic similarity. This allows
        "cousin" connections in the graph.
        """
        if len(nodes) < 2:
            return

        config = self.config.edges

        # Only create similarity-based cross-links (not sequential adjacency)
        # Parent-child relationships are handled in initialize_from_markdown
        for i, node1 in enumerate(nodes):
            for node2 in nodes[i + 1:]:
                # Check if nodes already have a direct edge
                existing = self.storage.get_edge(node1.id, node2.id)
                if existing:
                    continue

                # Check embedding similarity for cross-links
                if node1.embedding is not None and node2.embedding is not None:
                    emb_sim = embeddings.cosine_similarity(node1.embedding, node2.embedding)

                    # Apply distance-aware threshold for cross-links
                    if config.distance_aware_connections:
                        graph_distance = self.storage.get_graph_distance(node1.id, node2.id)
                        if graph_distance is not None and graph_distance > 0:
                            required_sim = (
                                config.base_similarity_threshold +
                                config.distance_penalty / graph_distance
                            )
                        else:
                            required_sim = config.base_similarity_threshold
                    else:
                        required_sim = config.min_similarity_embedding

                    if emb_sim >= required_sim:
                        weight = 0.2 + emb_sim * 0.3
                        edge = Edge(
                            source_id=node1.id,
                            target_id=node2.id,
                            weight=min(weight, config.max_initial_weight),
                            relationship_type="cross_link",
                        )
                        self.storage.add_edge(edge)

    def backfill_embeddings(self, batch_size: int = 50) -> int:
        """
        Generate embeddings for nodes that don't have them.

        Useful for upgrading existing graphs to use semantic search.
        Returns number of nodes updated.
        """
        if not embeddings.is_available():
            logger.warning("Embeddings not available, skipping backfill")
            return 0

        nodes = self.storage.get_all_nodes()
        nodes_without_embedding = [n for n in nodes if n.embedding is None]

        if not nodes_without_embedding:
            return 0

        updated = 0
        for i in range(0, len(nodes_without_embedding), batch_size):
            batch = nodes_without_embedding[i:i + batch_size]
            texts = [n.content for n in batch]

            batch_embeddings = embeddings.encode_batch(texts)
            if batch_embeddings is None:
                continue

            for node, emb in zip(batch, batch_embeddings):
                if self.storage.update_node_embedding(node.id, emb):
                    updated += 1

        logger.info(f"Backfilled embeddings for {updated} nodes")
        return updated
