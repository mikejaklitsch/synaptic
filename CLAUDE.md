# Neural Knowledge Graph - Development Guide

## Mental Model: It's a Brain, Not a Tree

When working on this codebase, think of the knowledge graph as a **simplified brain**, not a hierarchical tree or database.

### Key Concepts

| Term | Brain Analogy | Implementation |
|------|---------------|----------------|
| Origin node | Thalamus (sensory gateway) | Entry point for all queries |
| Hub nodes | Brain regions (visual cortex, etc.) | Highly connected topic organizers |
| Regular nodes | Individual neurons/memories | Pieces of knowledge |
| Edges | Synapses | Weighted connections that strengthen/weaken |
| Depth | Degrees of separation | Hops from origin (not tree level!) |
| Cross-links | Lateral connections | Edges between semantically related nodes |
| Traversal | Spreading activation | Queries ripple outward from origin |
| Co-access | Hebbian learning | "Neurons that fire together wire together" |
| Edge decay | Synaptic pruning | Unused connections weaken over time |

### Why This Matters for Development

**Don't enforce single parents.** A node like "Python" naturally connects to multiple hubs ("Programming Languages", "Data Science", "Automation"). This is correct - concepts exist at intersections.

**Depth ≠ tree level.** Depth is "how many hops from origin", not "position in hierarchy". A node at depth 3 might be reachable via multiple paths of different lengths.

**Cross-links are the feature, not a hack.** The lateral connections between semantically similar nodes (regardless of their depth) are what make this a brain instead of a tree. Don't try to eliminate them.

**Traversal is spreading activation.** When a query comes in, activation spreads outward from origin, decaying with distance. Highly relevant nodes "light up" along with their connected neighbors.

**Learning happens through use.** Edges strengthen when nodes are accessed together (co-access). Edges weaken when not used (decay). Nodes become hubs by being connected to and accessed, not by being labeled important.

## Architecture Overview

```
src/
├── models.py      # Node, Edge, and data structures
├── storage.py     # SQLite persistence + graph operations
├── traversal.py   # Spreading activation / beam search
├── keywords.py    # Keyword extraction for activation matching
├── embeddings.py  # Semantic vectors for similarity
├── initializer.py # Building the initial graph structure
├── splitting.py   # Node splitting when overloaded
├── query.py       # Query preprocessing
├── config.py      # Configuration management
└── server.py      # MCP server exposing tools
```

### Key Files

**storage.py** - The "brain structure". Handles:
- Node/edge CRUD operations
- Hierarchical traversal (`hierarchical_traverse`)
- Hub detection and promotion
- Orphan reconnection
- Co-access recording (Hebbian learning)
- Edge decay (synaptic pruning)
- Garbage collection

**traversal.py** - The "thought process". Handles:
- Spreading activation via beam search
- Relevance scoring
- Exploration vs exploitation (epsilon-greedy)

**initializer.py** - "Memory formation". Handles:
- Creating graph structure from markdown
- Finding best parent for new knowledge
- Creating semantic cross-links

## Common Operations

### Adding Knowledge

New knowledge finds its place by semantic similarity:

```python
# initializer._attach_to_hierarchy() finds the best parent
# based on embedding similarity, then creates cross-links
# to semantically related nodes
```

### Querying

Queries enter at origin and spread:

```python
# storage.hierarchical_traverse() does beam search from origin
# Relevance = keyword_match * embedding_similarity
# Activation decays with depth
```

### Learning

Edges strengthen through co-access:

```python
# When nodes A, B, C are retrieved together:
storage.record_co_access([a.id, b.id, c.id])
# This strengthens edges between them (Hebbian learning)
```

### Maintenance

The brain cleans itself:

```python
# Edge decay - unused connections weaken
storage.decay_edges(days_threshold=30, decay_factor=0.9)

# Garbage collection - removes orphaned/useless nodes
storage.garbage_collect(orphan_days=90, min_usefulness=0.3)

# Hub promotion - highly connected nodes become hubs
storage.auto_promote_hubs()
```

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_storage.py -v

# Run tests matching a pattern
pytest tests/ -k "hierarchy" -v
```

## Current State

- Schema version: 5 (with origin node and depth tracking)
- 89 tests passing
- Supports both keyword and embedding-based search
- MCP server exposes: query, persist, initialize, status, browse, visualize, maintain

## Future Considerations

Things that would make this more brain-like:

1. **Inhibition** - Negative edge weights to suppress competing concepts
2. **Recency priming** - Recently accessed nodes activate more easily
3. **Reverse activation** - Traversal back toward origin, not just outward
4. **Forgetting curves** - More sophisticated decay based on access patterns
