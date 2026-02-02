"""Tests for query preprocessing."""

import pytest
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.query import QueryPreprocessor, preprocess_query, ProcessedQuery
from src.keywords import extract_keywords


class TestQueryPreprocessor:
    """Tests for QueryPreprocessor class."""

    def test_empty_query(self):
        """Empty query returns empty keywords."""
        result = preprocess_query("")
        assert result.keywords == []
        assert result.original == ""

    def test_whitespace_query(self):
        """Whitespace-only query returns empty keywords."""
        result = preprocess_query("   ")
        assert result.keywords == []

    def test_simple_query(self):
        """Simple query extracts words."""
        result = preprocess_query("python programming")
        assert "python" in result.keywords
        assert "programming" in result.keywords

    def test_technical_query(self):
        """Technical terms are extracted properly."""
        result = preprocess_query("How does the GraphStorage class work?")
        # Should extract GraphStorage as a keyword (CamelCase)
        assert any("graphstorage" in kw.lower() for kw in result.keywords)

    def test_snake_case_extraction(self):
        """Snake_case identifiers are extracted."""
        result = preprocess_query("update the user_profile function")
        assert any("user_profile" in kw.lower() for kw in result.keywords)

    def test_keyword_consistency(self):
        """Query preprocessing is consistent with content indexing."""
        # The same text should produce similar keywords whether
        # it's used as a query or as content
        text = "The neural knowledge graph uses embeddings for semantic search"
        
        query_result = preprocess_query(text)
        content_keywords = extract_keywords(text)
        
        # There should be significant overlap
        query_set = set(k.lower() for k in query_result.keywords)
        content_set = set(k.lower() for k in content_keywords)
        
        overlap = query_set & content_set
        assert len(overlap) >= 2, f"Expected overlap, got query={query_set}, content={content_set}"

    def test_short_words_included(self):
        """Short words from split are included."""
        result = preprocess_query("use the API")
        # "API" should be included (extracted as acronym)
        assert any("api" in kw.lower() for kw in result.keywords)

    def test_embedding_status_without_model(self):
        """When model is not loaded, status reflects that."""
        result = preprocess_query("test query")
        # Status should be one of the valid values
        assert result.embedding_status in ["ready", "loading", "unavailable"]


class TestProcessedQuery:
    """Tests for ProcessedQuery dataclass."""

    def test_dataclass_fields(self):
        """ProcessedQuery has expected fields."""
        pq = ProcessedQuery(
            original="test",
            keywords=["test"],
            embedding=None,
            embedding_status="unavailable"
        )
        assert pq.original == "test"
        assert pq.keywords == ["test"]
        assert pq.embedding is None
        assert pq.embedding_status == "unavailable"
