# Neural Knowledge Graph

A persistent knowledge graph for LLM memory, modeled after how biological neural networks store and retrieve information.

## Overview

This system provides Claude (or other LLMs) with persistent, accumulating memory through a structure inspired by the brain. Rather than a rigid database or tree hierarchy, knowledge is stored as an **associative network** where:

- **Nodes** are like neurons - they hold knowledge and activate when relevant
- **Edges** are like synapses - they connect related concepts with varying strengths
- **Traversal** is like spreading activation - queries ripple outward from an origin point
- **Learning** is Hebbian - connections strengthen when nodes are accessed together

Key features:
- **Associative memory**: Find knowledge by similarity, not exact lookup
- **Emergent structure**: Important concepts become hubs through usage, not labeling
- **Spreading activation**: Queries activate relevant nodes which activate their neighbors
- **Synaptic plasticity**: Edges strengthen with use, weaken with neglect
- **Multiple pathways**: Same concept reachable from many directions (like "Python" from both "programming" and "data science")
- **MCP integration**: Easy to add to Claude Code or other MCP-compatible tools

## Installation

```bash
cd neural-knowledge-graph

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or `venv\Scripts\activate` on Windows

# Install dependencies
pip install -e ".[dev]"
```

## Quick Start

### 1. Initialize with a claude.md

```python
from src.storage import GraphStorage
from src.initializer import GraphInitializer

storage = GraphStorage("~/.nkg/knowledge.db")
initializer = GraphInitializer(storage)

# Initialize from your project's claude.md
initializer.initialize_from_claude_md("path/to/claude.md")
```

### 2. Query the graph

```python
from src.traversal import TraversalEngine

engine = TraversalEngine(storage)

# Find relevant knowledge
results = engine.unified_query(["authentication", "jwt"])
for node in results:
    print(f"[{node.source_metadata.provenance}]")
    print(node.content)
    print()
```

### 3. Add new knowledge

```python
from src.models import KnowledgeOrigin

initializer.add_knowledge(
    content="The API rate limit is actually 200 req/min for authenticated users",
    origin=KnowledgeOrigin.USER_CORRECTION,
    provenance="user correction",
    related_keywords=["api", "rate", "limit"],
)
```

## MCP Server Setup

### For Claude Code

Add to your Claude Code MCP configuration (`~/.config/claude-code/config.json` or similar):

```json
{
  "mcpServers": {
    "neural-knowledge-graph": {
      "command": "python",
      "args": ["-m", "src.server"],
      "cwd": "/path/to/neural-knowledge-graph",
      "env": {
        "NKG_DB_PATH": "/path/to/your/knowledge.db"
      }
    }
  }
}
```

### Available MCP Tools

| Tool | Description |
|------|-------------|
| `nkg_query` | Query the knowledge graph for relevant information |
| `nkg_persist` | Store new knowledge for future recall |
| `nkg_initialize` | Initialize graph from a file (markdown/text) |
| `nkg_status` | Get graph statistics |
| `nkg_browse` | Browse graph structure |
| `nkg_feedback` | Record positive/negative feedback on retrievals |
| `nkg_maintain` | Run maintenance operations (decay, garbage collection) |
| `nkg_visualize` | Generate an HTML visualization of the graph |

## Configuration

Environment variables:
- `NKG_DB_PATH`: Path to SQLite database (default: `~/.nkg/knowledge.db`)

## Testing

```bash
pytest tests/ -v
```

## Architecture

```
src/
├── models.py      # Data models (Node, Edge, etc.)
├── storage.py     # SQLite storage layer + graph operations
├── traversal.py   # Spreading activation / beam search
├── keywords.py    # Lightweight keyword extraction
├── embeddings.py  # Semantic vectors for similarity matching
├── initializer.py # Graph initialization from files
├── splitting.py   # Node splitting when overloaded
├── query.py       # Query preprocessing
├── config.py      # Configuration management
├── validation.py  # Input validation and sanitization
└── server.py      # MCP server implementation
```

## How It Works

### The Brain Model

Think of this system as a simplified brain:

```
                    ┌─────────────────────────────────────┐
                    │           Origin Node               │
                    │    (entry point for all queries)    │
                    └──────────────┬──────────────────────┘
                                   │
            ┌──────────────────────┼──────────────────────┐
            │                      │                      │
            ▼                      ▼                      ▼
       ┌─────────┐           ┌─────────┐           ┌─────────┐
       │   Hub   │           │   Hub   │           │   Hub   │
       │(depth 1)│◄─────────►│(depth 1)│◄─────────►│(depth 1)│
       └────┬────┘           └────┬────┘           └────┬────┘
            │                     │                     │
       ┌────┴────┐           ┌────┴────┐           ┌────┴────┐
       ▼         ▼           ▼         ▼           ▼         ▼
    ┌─────┐  ┌─────┐     ┌─────┐  ┌─────┐     ┌─────┐  ┌─────┐
    │Node │◄►│Node │     │Node │◄─┼─────┼─────┼─►Node│  │Node │
    └─────┘  └─────┘     └─────┘  │     │     │  └─────┘  └─────┘
                                  │     │     │
                            Cross-links (semantic associations)
```

**Origin**: The thalamus - the entry point where all queries begin spreading activation.

**Hubs**: Major brain regions - highly connected concepts that organize related knowledge.

**Nodes**: Individual memories/facts that activate when relevant.

**Cross-links**: Lateral connections between related concepts, regardless of where they sit in the structure. These are what make it a brain, not a tree.

### Spreading Activation

When you query "Python data science":

1. **Activation enters at origin** - like sensory input hitting the thalamus
2. **Spreads to relevant hubs** - "Programming Languages", "Data Science" both activate
3. **Cascades to connected nodes** - nodes about pandas, numpy, matplotlib light up
4. **Cross-links fire** - "visualization" connects to "matplotlib" even though they're in different branches
5. **Relevance decays with distance** - nodes far from the query activate weakly

### Hebbian Learning

"Neurons that fire together wire together."

- **Co-access strengthens edges**: When nodes are retrieved together, their connection strengthens
- **Disuse weakens edges**: Connections that aren't traversed gradually decay
- **Feedback reinforces**: Positive feedback on a retrieval boosts that node's usefulness score

### Node Structure
Each node stores:
- Content (the actual knowledge)
- Keywords (for fast activation matching)
- Depth (distance from origin - how many hops away)
- Embedding (semantic vector for similarity matching)
- Source metadata (provenance)
- Usefulness score (learned from feedback)

### Multiple Pathways

Unlike a tree, the same node can be reached from multiple directions:

- "Python" is connected to both "Programming Languages" AND "Data Science"
- "Machine Learning" connects to "Statistics", "Computer Science", AND "AI"
- This mirrors how real concepts exist at intersections of multiple domains

### Emergent Hubs

Node importance emerges from connectivity, not labels:

```
importance = sum(edge_weights) + log(access_count + 1)
```

Frequently accessed, highly connected nodes naturally become hubs that organize surrounding knowledge.

## License

MIT
