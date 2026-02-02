"""Node splitting logic for the neural knowledge graph.

When a node becomes overweighted (too many connections), it should split
into subtopic nodes. This keeps the graph navigable and prevents any
single node from becoming a bottleneck.

Splitting strategy:
1. Detect overweight nodes (edge count > threshold)
2. Cluster connected nodes by keyword similarity
3. Create subtopic nodes for each cluster
4. Redistribute edges: parent -> subtopics -> original targets
5. Parent node keeps its content but becomes a hub to subtopics
"""

from dataclasses import dataclass
from collections import defaultdict

from .models import Node, Edge, KnowledgeOrigin
from .storage import GraphStorage
from .keywords import keyword_overlap_score, extract_keywords


@dataclass
class SplitConfig:
    """Configuration for node splitting."""
    edge_threshold: int = 15          # Split when edge count exceeds this
    min_cluster_size: int = 2         # Minimum edges per cluster
    max_clusters: int = 5             # Maximum subtopics to create
    similarity_threshold: float = 0.2 # Minimum keyword overlap to cluster together


@dataclass
class Cluster:
    """A cluster of related nodes."""
    keywords: set[str]
    node_ids: list[str]
    edge_weights: list[float]


class NodeSplitter:
    """Handles detection and execution of node splits."""

    def __init__(self, storage: GraphStorage, config: SplitConfig | None = None):
        self.storage = storage
        self.config = config or SplitConfig()

    def find_overweight_nodes(self) -> list[str]:
        """Find nodes that exceed the edge threshold."""
        overweight = []
        for node in self.storage.get_all_nodes():
            edges = self.storage.get_edges_from(node.id)
            if len(edges) > self.config.edge_threshold:
                overweight.append(node.id)
        return overweight

    def should_split(self, node_id: str) -> bool:
        """Check if a specific node should be split."""
        edges = self.storage.get_edges_from(node_id)
        return len(edges) > self.config.edge_threshold

    def split_node(self, node_id: str) -> list[str]:
        """
        Split an overweight node into subtopic nodes.

        Returns list of new subtopic node IDs.
        """
        node = self.storage.get_node(node_id)
        if not node:
            return []

        edges = self.storage.get_edges_from(node_id)
        if len(edges) <= self.config.edge_threshold:
            return []  # Not overweight

        # Get connected nodes with their info
        connected = []
        for edge in edges:
            target = self.storage.get_node(edge.target_id)
            if target:
                connected.append((target, edge.weight))

        if len(connected) < self.config.min_cluster_size * 2:
            return []  # Not enough to meaningfully split

        # Cluster connected nodes by keyword similarity
        clusters = self._cluster_by_keywords(connected)

        if len(clusters) < 2:
            return []  # Couldn't find distinct clusters

        # Create subtopic nodes for each cluster
        # Track both successful subtopic IDs and their corresponding clusters
        # to maintain alignment if any subtopic creation fails
        successful_subtopics: list[tuple[str, Cluster]] = []
        for cluster in clusters:
            subtopic_id = self._create_subtopic(node, cluster)
            if subtopic_id:
                successful_subtopics.append((subtopic_id, cluster))

        # Redistribute edges only for successfully created subtopics
        if successful_subtopics:
            subtopic_ids = [s[0] for s in successful_subtopics]
            successful_clusters = [s[1] for s in successful_subtopics]
            self._redistribute_edges(node_id, subtopic_ids, successful_clusters, edges)
            return subtopic_ids

        return []

    def _cluster_by_keywords(self, connected: list[tuple[Node, float]]) -> list[Cluster]:
        """
        Cluster connected nodes by keyword similarity.

        Uses a simple greedy clustering approach:
        1. Start with the highest-weight connection as first cluster seed
        2. Add nodes to existing clusters if they share keywords
        3. Create new cluster if no good match
        """
        if not connected:
            return []

        # Sort by edge weight descending
        connected = sorted(connected, key=lambda x: x[1], reverse=True)

        clusters: list[Cluster] = []

        for node, weight in connected:
            node_keywords = set(k.lower() for k in node.keywords)

            # Find best matching cluster
            best_cluster = None
            best_overlap = 0.0

            for cluster in clusters:
                overlap = len(node_keywords & cluster.keywords) / max(
                    len(node_keywords | cluster.keywords), 1
                )
                if overlap > best_overlap and overlap >= self.config.similarity_threshold:
                    best_overlap = overlap
                    best_cluster = cluster

            if best_cluster:
                # Add to existing cluster
                best_cluster.keywords.update(node_keywords)
                best_cluster.node_ids.append(node.id)
                best_cluster.edge_weights.append(weight)
            elif len(clusters) < self.config.max_clusters:
                # Create new cluster
                clusters.append(Cluster(
                    keywords=node_keywords,
                    node_ids=[node.id],
                    edge_weights=[weight],
                ))
            else:
                # Too many clusters, add to most similar even if below threshold
                best_cluster = None
                best_overlap = -1
                for cluster in clusters:
                    overlap = len(node_keywords & cluster.keywords)
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_cluster = cluster
                if best_cluster:
                    best_cluster.keywords.update(node_keywords)
                    best_cluster.node_ids.append(node.id)
                    best_cluster.edge_weights.append(weight)

        # Filter out tiny clusters
        clusters = [c for c in clusters if len(c.node_ids) >= self.config.min_cluster_size]

        return clusters

    def _create_subtopic(self, parent: Node, cluster: Cluster) -> str | None:
        """Create a subtopic node for a cluster.

        Places the subtopic in the hierarchy at parent.depth + 1.
        """
        if not cluster.node_ids:
            return None

        # Generate subtopic name from top keywords
        top_keywords = sorted(
            cluster.keywords,
            key=lambda k: sum(1 for nid in cluster.node_ids
                            if k in [kw.lower() for kw in
                                    (self.storage.get_node(nid) or Node.create("", [], KnowledgeOrigin.INITIALIZATION, "")).keywords]),
            reverse=True
        )[:5]

        # Build meaningful content by summarizing connected nodes
        # Get content previews from connected nodes
        content_parts = []
        for nid in cluster.node_ids[:5]:  # Limit to top 5 to keep reasonable size
            node = self.storage.get_node(nid)
            if node:
                # Extract first meaningful sentence/line (up to 150 chars)
                preview = node.content.strip().split('\n')[0][:150]
                if len(preview) > 10:  # Only include if meaningful
                    content_parts.append(f"- {preview}")

        # Create informative content that's actually useful when retrieved
        parent_name = parent.keywords[0] if parent.keywords else 'parent topic'
        topic_desc = ', '.join(top_keywords[:3])

        content = f"Collected knowledge about {topic_desc} (from {parent_name}):\n\n"
        if content_parts:
            content += "Key points:\n" + "\n".join(content_parts)
        else:
            content += f"Covers {len(cluster.node_ids)} related concepts."

        # Calculate depth: subtopic is one level below parent in hierarchy
        subtopic_depth = (parent.depth + 1) if parent.depth is not None else None

        # Create the subtopic node with proper depth
        subtopic = Node.create(
            content=content,
            keywords=list(top_keywords),
            origin=KnowledgeOrigin.INITIALIZATION,  # System-generated
            provenance=f"split from {parent.id[:8]}",
        )
        # Set depth before adding to storage
        subtopic.depth = subtopic_depth

        self.storage.add_node(subtopic)

        # Connect parent to subtopic with high weight
        avg_weight = sum(cluster.edge_weights) / len(cluster.edge_weights)
        parent_edge = Edge(
            source_id=parent.id,
            target_id=subtopic.id,
            weight=min(avg_weight + 0.2, 1.0),  # Boost parent->subtopic connection
            relationship_type="subtopic",
        )
        self.storage.add_edge(parent_edge)

        return subtopic.id

    def _redistribute_edges(
        self,
        parent_id: str,
        subtopic_ids: list[str],
        clusters: list[Cluster],
        original_edges: list[Edge],
    ):
        """
        Redistribute edges from parent through subtopics.

        - Remove direct parent -> target edges
        - Add subtopic -> target edges (inheriting weight)
        - Parent -> subtopic edges already created
        - Update depths of children to reflect new hierarchy position
        """
        # Build mapping: target_id -> subtopic_id
        target_to_subtopic: dict[str, str] = {}
        for subtopic_id, cluster in zip(subtopic_ids, clusters):
            for target_id in cluster.node_ids:
                target_to_subtopic[target_id] = subtopic_id

        # Cache subtopic depths for updating children
        subtopic_depths: dict[str, int | None] = {}
        for subtopic_id in subtopic_ids:
            subtopic = self.storage.get_node(subtopic_id)
            if subtopic:
                subtopic_depths[subtopic_id] = subtopic.depth

        # For each original edge, redirect through subtopic
        for edge in original_edges:
            subtopic_id = target_to_subtopic.get(edge.target_id)
            if subtopic_id:
                # Create subtopic -> target edge
                new_edge = Edge(
                    source_id=subtopic_id,
                    target_id=edge.target_id,
                    weight=edge.weight,
                    relationship_type=edge.relationship_type,
                )
                self.storage.add_edge(new_edge)

                # Remove old direct edge from parent to target
                self.storage.delete_edge(parent_id, edge.target_id)

                # Update child's depth to be under subtopic
                subtopic_depth = subtopic_depths.get(subtopic_id)
                if subtopic_depth is not None:
                    child_depth = subtopic_depth + 1
                    self.storage.update_node_depth(edge.target_id, child_depth)

    def auto_split_all(self) -> dict[str, list[str]]:
        """
        Find and split all overweight nodes.

        Returns dict mapping original node IDs to their new subtopic IDs.
        """
        results = {}
        overweight = self.find_overweight_nodes()

        for node_id in overweight:
            subtopics = self.split_node(node_id)
            if subtopics:
                results[node_id] = subtopics

        return results


def check_and_split(storage: GraphStorage, node_id: str, config: SplitConfig | None = None) -> list[str]:
    """
    Convenience function to check if a node should split and do it.

    Returns list of new subtopic IDs (empty if no split occurred).
    """
    splitter = NodeSplitter(storage, config)
    if splitter.should_split(node_id):
        return splitter.split_node(node_id)
    return []
