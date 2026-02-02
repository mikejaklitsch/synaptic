"""Query preprocessing for the neural knowledge graph.

Bridges the gap between user queries and the indexed content by:
1. Extracting keywords from queries the same way we extract from content
2. Generating query embeddings for semantic search
3. Expanding queries with related terms
"""

import logging
from dataclasses import dataclass
from typing import Optional
import numpy as np

from .keywords import extract_keywords
from . import embeddings

logger = logging.getLogger(__name__)


@dataclass
class ProcessedQuery:
    """Result of query preprocessing."""
    original: str
    keywords: list[str]
    embedding: Optional[np.ndarray]
    embedding_status: str  # "ready", "loading", "unavailable"


class QueryPreprocessor:
    """Preprocess queries for search."""

    def __init__(self):
        pass

    def process(self, query: str) -> ProcessedQuery:
        """
        Process a query string into keywords and embedding.

        This uses the same keyword extraction as content indexing,
        ensuring query terms match how content was indexed.
        """
        query = query.strip()

        if not query:
            return ProcessedQuery(
                original=query,
                keywords=[],
                embedding=None,
                embedding_status="unavailable",
            )

        # Extract keywords using the same method as content indexing
        # This ensures consistency between what we index and what we search
        keywords = extract_keywords(query)

        # Also include simple word splits for short queries
        # This helps when the query is too short for keyword extraction
        simple_words = [w.lower() for w in query.split() if len(w) >= 3]
        keywords = list(dict.fromkeys(keywords + simple_words))  # Dedupe, preserve order

        # Generate embedding for semantic search
        embedding = None
        embedding_status = "unavailable"

        if embeddings.is_available():
            if embeddings.is_loading():
                embedding_status = "loading"
            else:
                embedding = embeddings.encode(query)
                embedding_status = "ready" if embedding is not None else "unavailable"

        return ProcessedQuery(
            original=query,
            keywords=keywords,
            embedding=embedding,
            embedding_status=embedding_status,
        )


# Global preprocessor instance
_preprocessor: Optional[QueryPreprocessor] = None


def get_preprocessor() -> QueryPreprocessor:
    """Get or create the global query preprocessor."""
    global _preprocessor
    if _preprocessor is None:
        _preprocessor = QueryPreprocessor()
    return _preprocessor


def preprocess_query(query: str) -> ProcessedQuery:
    """Convenience function to preprocess a query."""
    return get_preprocessor().process(query)
