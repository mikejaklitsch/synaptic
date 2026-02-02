"""Data models for the neural knowledge graph."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Any
from enum import Enum
import uuid
import numpy as np


class KnowledgeOrigin(Enum):
    INITIALIZATION = "initialization"
    USER_CORRECTION = "user_correction"
    DISCOVERY = "discovery"
    DECISION = "decision"
    CONTEXT = "context"


@dataclass
class SourceMetadata:
    origin: KnowledgeOrigin
    provenance: str
    confidence: float = 1.0


@dataclass
class VersionedContent:
    id: str
    content: str
    timestamp: datetime
    superseded_by: Optional[str] = None
    reason: str = ""


@dataclass
class Node:
    id: str
    content: str
    keywords: list[str]
    source_metadata: SourceMetadata
    created_at: datetime
    last_accessed: datetime
    access_count: int = 0
    validated: bool = False

    # Computed at query time, not stored
    effective_level: float = 0.0

    # Embedding vector (optional, computed lazily)
    embedding: Optional[np.ndarray] = field(default=None, repr=False)

    # Feedback-based scoring
    retrieval_count: int = 0  # How many times this node was returned in queries
    usefulness_score: float = 0.5  # Ranges 0-1, based on feedback (0.5 = neutral)

    # Hierarchical graph structure
    depth: Optional[int] = None  # Distance from origin node (None = not connected)

    @classmethod
    def create(
        cls,
        content: str,
        keywords: list[str],
        origin: KnowledgeOrigin,
        provenance: str,
        confidence: float = 1.0,
        embedding: Optional[np.ndarray] = None,
    ) -> "Node":
        now = datetime.now()
        return cls(
            id=str(uuid.uuid4()),
            content=content,
            keywords=keywords,
            source_metadata=SourceMetadata(origin, provenance, confidence),
            created_at=now,
            last_accessed=now,
            access_count=0,
            validated=False,
            embedding=embedding,
        )


@dataclass
class Edge:
    source_id: str
    target_id: str
    weight: float
    relationship_type: str = "related_to"
    bidirectional: bool = True
    created_at: datetime = field(default_factory=datetime.now)
    last_traversed: datetime = field(default_factory=datetime.now)


@dataclass
class NodeMetadata:
    """Lightweight node info for traversal without full content."""
    id: str
    keywords: list[str]
    effective_level: float
    preview: str  # First ~100 chars of content


@dataclass
class NodeSummary:
    """Medium-weight node info with more content."""
    id: str
    keywords: list[str]
    effective_level: float
    content_preview: str  # First ~500 chars
    edge_count: int
    access_count: int


@dataclass
class TraversalCandidate:
    """Node being considered during traversal."""
    node_id: str
    score: float
    depth: int
    path: list[str]  # IDs of nodes traversed to get here


@dataclass
class TraversalResult:
    """Result of a traversal iteration."""
    candidates: list[NodeMetadata]
    summaries: list[NodeSummary]
    full_content: list[Node]
    traversal_complete: bool
    iteration: int
