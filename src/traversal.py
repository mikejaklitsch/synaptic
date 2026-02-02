"""Spreading activation engine for the neural knowledge graph.

This module implements spreading activation - the brain-like process where
queries enter at the origin (like sensory input to the thalamus) and
activation ripples outward through connected nodes.

The main traversal uses beam search from the origin:
1. Query activates the origin node
2. Activation spreads to hubs (major topic areas)
3. Relevant hubs activate their connected nodes
4. Cross-links allow activation to jump between related concepts
5. Activation decays with distance from the query entry point

Key concepts:
- Origin node: The entry point for all queries (like the thalamus)
- Hubs: Highly connected topic organizers (like brain regions)
- Nodes: Individual knowledge units (like neurons)
- Edges: Weighted connections that strengthen with use (like synapses)
- Depth: Hops from origin, not tree level (concepts can have multiple paths)

The engine uses storage.hierarchical_traverse() for forward activation
and storage.reverse_traverse() for backward activation toward origin.
"""

import heapq
import random
from dataclasses import dataclass, field
from typing import Optional

from .models import (
    Node, NodeMetadata, NodeSummary, TraversalCandidate, TraversalResult
)
from .storage import GraphStorage, ORIGIN_NODE_ID
from .query import preprocess_query
from . import embeddings


@dataclass
class TraversalConfig:
    """Configuration for graph traversal."""
    epsilon: float = 0.1           # Exploration rate for epsilon-greedy
    decay_factor: float = 0.7      # Per-depth weight decay
    prune_threshold: float = 0.1   # Minimum score to continue
    full_read_threshold: float = 0.6
    summary_threshold: float = 0.3
    max_iterations: int = 10
    max_candidates_per_iteration: int = 10
    # New hierarchical settings
    use_hierarchical: bool = True  # Use new hierarchical traversal
    beam_width: int = 3            # Beam width for hierarchical search


@dataclass(order=True)
class PrioritizedCandidate:
    """Candidate in the priority queue (max-heap via negative score)."""
    priority: float  # Negative score for max-heap behavior
    candidate: TraversalCandidate = field(compare=False)


class TraversalEngine:
    """Handles graph traversal with weighted BFS and epsilon-greedy exploration.

    This engine now primarily uses hierarchical traversal from the origin node.
    The old BFS methods are kept for backward compatibility but the main
    query path (unified_query) uses the new approach.
    """

    def __init__(self, storage: GraphStorage, config: Optional[TraversalConfig] = None):
        self.storage = storage
        self.config = config or TraversalConfig()

    def start_traversal(
        self,
        query_keywords: list[str],
        initial_limit: int = 10,
    ) -> TraversalResult:
        """
        Begin a traversal, returning initial candidates.

        This is the entry point - returns top nodes for the client to evaluate.
        Requires keywords - empty queries should be handled by caller.
        """
        # Filter out empty keywords
        query_keywords = [k.strip() for k in query_keywords if k.strip()]

        # No keywords = no results (don't fallback to top nodes)
        if not query_keywords:
            return TraversalResult(
                candidates=[],
                summaries=[],
                full_content=[],
                traversal_complete=True,
                iteration=0,
            )

        # Use hierarchical traversal if enabled and hubs exist
        if self.config.use_hierarchical:
            hub_nodes = self.storage.get_hub_nodes(limit=5)
            if hub_nodes:
                # Generate embedding for query
                query_text = " ".join(query_keywords)
                query_embedding = None
                if embeddings.is_available():
                    query_embedding = embeddings.encode(query_text)

                # Use hierarchical traverse
                results = self.storage.hierarchical_traverse(
                    query_embedding=query_embedding,
                    keywords=query_keywords,
                    max_depth=self.config.max_iterations,
                    beam_width=self.config.beam_width,
                    relevance_threshold=self.config.prune_threshold,
                )

                # Convert to NodeMetadata
                candidates = []
                for node, score, depth in results[:initial_limit]:
                    candidates.append(NodeMetadata(
                        id=node.id,
                        keywords=node.keywords,
                        effective_level=score,
                        preview=node.content[:100] + "..." if len(node.content) > 100 else node.content,
                    ))

                return TraversalResult(
                    candidates=candidates,
                    summaries=[],
                    full_content=[],
                    traversal_complete=len(candidates) == 0,
                    iteration=0,
                )

        # Fallback: Search by keyword relevance
        candidates = self.storage.search_by_keywords(query_keywords, limit=initial_limit)

        if not candidates:
            return TraversalResult(
                candidates=[],
                summaries=[],
                full_content=[],
                traversal_complete=True,
                iteration=0,
            )

        return TraversalResult(
            candidates=candidates,
            summaries=[],
            full_content=[],
            traversal_complete=False,
            iteration=0,
        )

    def iterate_traversal(
        self,
        current_candidates: list[NodeMetadata],
        multipliers: dict[str, float],
        current_depth: int,
        visited: set[str],
        query_keywords: list[str],
    ) -> TraversalResult:
        """
        Perform one iteration of traversal given multipliers from the client.

        Args:
            current_candidates: Nodes from previous iteration
            multipliers: Map of node_id -> relevance multiplier (0.0 to 2.0)
            current_depth: Current traversal depth
            visited: Set of already-visited node IDs
            query_keywords: Original query keywords for context

        Returns:
            TraversalResult with next candidates, summaries, and full content
        """
        frontier: list[PrioritizedCandidate] = []
        summaries: list[NodeSummary] = []
        full_content: list[Node] = []
        new_visited = visited.copy()

        # Apply multipliers and depth decay to current candidates
        for candidate in current_candidates:
            if candidate.id in visited:
                continue

            multiplier = multipliers.get(candidate.id, 1.0)

            # Base score: effective_level provides a bonus, but new nodes
            # with good keyword matches (high multiplier) should still be considered.
            # Use max(1.0, effective_level) so isolated nodes aren't auto-pruned.
            base_score = max(1.0, candidate.effective_level)
            adjusted_score = base_score * multiplier

            # Apply depth decay
            depth_penalty = self.config.decay_factor ** current_depth
            final_score = adjusted_score * depth_penalty

            # Skip if below prune threshold
            if final_score < self.config.prune_threshold:
                continue

            # Determine read tier
            if final_score >= self.config.full_read_threshold:
                node = self.storage.get_node(candidate.id)
                if node:
                    self.storage.touch_node(candidate.id)
                    full_content.append(node)
            elif final_score >= self.config.summary_threshold:
                summary = self.storage.get_node_summary(candidate.id)
                if summary:
                    summaries.append(summary)

            # Mark as visited
            new_visited.add(candidate.id)

            # Expand: add connected nodes to frontier
            connected = self.storage.get_connected_nodes(
                candidate.id,
                limit=self.config.max_candidates_per_iteration
            )

            for connected_meta, edge_weight in connected:
                if connected_meta.id in new_visited:
                    continue

                child_score = final_score * edge_weight
                if child_score >= self.config.prune_threshold:
                    heapq.heappush(
                        frontier,
                        PrioritizedCandidate(
                            priority=-child_score,  # Negative for max-heap
                            candidate=TraversalCandidate(
                                node_id=connected_meta.id,
                                score=child_score,
                                depth=current_depth + 1,
                                path=[],  # Could track path if needed
                            )
                        )
                    )

        # Epsilon-greedy: occasionally add a random lower-scored node
        if frontier and random.random() < self.config.epsilon:
            # Pick a random node from the lower half of the frontier
            if len(frontier) > 2:
                random_idx = random.randint(len(frontier) // 2, len(frontier) - 1)
                wildcard = frontier[random_idx]
                # Move it to top priority
                frontier[random_idx] = PrioritizedCandidate(
                    priority=-999,  # Ensure it's selected
                    candidate=wildcard.candidate,
                )
                heapq.heapify(frontier)

        # Extract top candidates for next iteration
        next_candidates: list[NodeMetadata] = []
        seen_in_batch = set()

        while frontier and len(next_candidates) < self.config.max_candidates_per_iteration:
            item = heapq.heappop(frontier)
            if item.candidate.node_id in seen_in_batch:
                continue
            if item.candidate.node_id in new_visited:
                continue

            seen_in_batch.add(item.candidate.node_id)

            # Get metadata for this candidate
            summary = self.storage.get_node_summary(item.candidate.node_id)
            if summary:
                next_candidates.append(NodeMetadata(
                    id=summary.id,
                    keywords=summary.keywords,
                    effective_level=summary.effective_level,
                    preview=summary.content_preview[:100] + "..."
                        if len(summary.content_preview) > 100
                        else summary.content_preview,
                ))

        # Check if traversal is complete
        traversal_complete = (
            len(next_candidates) == 0 or
            current_depth >= self.config.max_iterations
        )

        return TraversalResult(
            candidates=next_candidates,
            summaries=summaries,
            full_content=full_content,
            traversal_complete=traversal_complete,
            iteration=current_depth + 1,
        )

    def quick_lookup(self, keywords: list[str], limit: int = 5) -> list[Node]:
        """
        Simple keyword-based lookup without full traversal.

        For straightforward queries where iterative traversal is overkill.
        """
        # Filter out empty keywords
        keywords = [k.strip() for k in keywords if k.strip()]

        if not keywords:
            return []

        matches = self.storage.search_by_keywords(keywords, limit=limit)
        results = []

        for meta in matches:
            node = self.storage.get_node(meta.id)
            if node:
                self.storage.touch_node(meta.id)
                results.append(node)

        # Record co-access
        if len(results) >= 2:
            self.storage.record_co_access([n.id for n in results])

        return results

    def unified_query(
        self,
        query_keywords: list[str],
        max_depth: int = 3,
        auto_multiplier_fn: Optional[callable] = None,
    ) -> list[Node]:
        """
        Unified query that handles the full traversal loop internally.

        Now uses hierarchical traversal when available, falling back to
        the old BFS approach for backward compatibility.

        Args:
            query_keywords: Keywords to search for
            max_depth: Maximum traversal depth
            auto_multiplier_fn: Optional function(NodeMetadata, keywords) -> float
                               If not provided, uses keyword overlap heuristic

        Returns:
            List of retrieved nodes
        """
        # Filter out empty/whitespace-only keywords
        query_keywords = [k.strip() for k in query_keywords if k.strip()]

        # Empty query should return nothing - we need something to search for
        if not query_keywords:
            return []

        # Try hierarchical traversal first
        if self.config.use_hierarchical:
            hub_nodes = self.storage.get_hub_nodes(limit=5)
            if hub_nodes:
                # Generate embedding for query
                query_text = " ".join(query_keywords)
                query_embedding = None
                if embeddings.is_available():
                    query_embedding = embeddings.encode(query_text)

                # Use hierarchical traverse
                results = self.storage.hierarchical_traverse(
                    query_embedding=query_embedding,
                    keywords=query_keywords,
                    max_depth=max(max_depth * 3, 10),  # Hierarchical can go deeper
                    beam_width=self.config.beam_width,
                    relevance_threshold=self.config.prune_threshold,
                )

                # Convert to nodes
                nodes = []
                seen_ids = set()
                for node, score, depth in results:
                    if node.id not in seen_ids:
                        self.storage.touch_node(node.id)
                        nodes.append(node)
                        seen_ids.add(node.id)

                # Record co-access
                if len(nodes) >= 2:
                    self.storage.record_co_access([n.id for n in nodes])

                return nodes

        # Fallback to old BFS approach
        if auto_multiplier_fn is None:
            auto_multiplier_fn = self._default_multiplier

        visited: set[str] = set()
        all_retrieved: list[Node] = []
        seen_ids: set[str] = set()

        # Start traversal
        result = self.start_traversal(query_keywords, initial_limit=10)

        if result.traversal_complete:
            return []

        current_candidates = result.candidates
        current_depth = 0

        while not result.traversal_complete and current_depth < max_depth:
            # Compute multipliers automatically
            multipliers = {
                c.id: auto_multiplier_fn(c, query_keywords)
                for c in current_candidates
            }

            # Iterate
            result = self.iterate_traversal(
                current_candidates=current_candidates,
                multipliers=multipliers,
                current_depth=current_depth,
                visited=visited,
                query_keywords=query_keywords,
            )

            # Collect results (deduplicated)
            for node in result.full_content:
                if node.id not in seen_ids:
                    all_retrieved.append(node)
                    seen_ids.add(node.id)

            # Update state
            visited.update(c.id for c in current_candidates)
            current_candidates = result.candidates
            current_depth = result.iteration

        # Record co-access: nodes retrieved together form/strengthen edges
        if len(all_retrieved) >= 2:
            retrieved_ids = [n.id for n in all_retrieved]
            self.storage.record_co_access(retrieved_ids)

        return all_retrieved

    def _default_multiplier(self, candidate: NodeMetadata, query_keywords: list[str]) -> float:
        """Default multiplier based on keyword overlap."""
        if not query_keywords:
            return 1.0

        query_lower = set(k.lower() for k in query_keywords)
        node_lower = set(k.lower() for k in candidate.keywords)

        overlap = len(query_lower & node_lower)
        union = len(query_lower | node_lower)

        if union == 0:
            return 1.0

        # Scale overlap to multiplier range [0.5, 1.5]
        overlap_ratio = overlap / union
        return 0.5 + overlap_ratio * 1.0
