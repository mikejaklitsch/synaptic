"""Tests for embedding support."""

import pytest
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import embeddings


class TestEmbeddingAvailability:
    """Tests for embedding availability checking."""

    def test_is_available_returns_bool(self):
        """is_available returns a boolean."""
        result = embeddings.is_available()
        assert isinstance(result, bool)

    def test_is_loading_returns_bool(self):
        """is_loading returns a boolean."""
        result = embeddings.is_loading()
        assert isinstance(result, bool)

    def test_is_ready_returns_bool(self):
        """is_ready returns a boolean."""
        result = embeddings.is_ready()
        assert isinstance(result, bool)


class TestModelSignature:
    """Tests for model signature."""

    def test_get_model_signature(self):
        """get_model_signature returns expected format."""
        signature = embeddings.get_model_signature()
        assert isinstance(signature, str)
        assert ":" in signature  # Format: "model_name:dimension"

    def test_get_embedding_dim(self):
        """get_embedding_dim returns expected dimension."""
        dim = embeddings.get_embedding_dim()
        assert isinstance(dim, int)
        assert dim > 0


class TestSerialization:
    """Tests for embedding serialization."""

    def test_embedding_roundtrip(self):
        """Embedding can be serialized and deserialized."""
        import numpy as np
        
        original = np.random.rand(384).astype(np.float32)
        
        serialized = embeddings.embedding_to_bytes(original)
        assert isinstance(serialized, bytes)
        
        deserialized = embeddings.bytes_to_embedding(serialized)
        assert isinstance(deserialized, type(original))
        assert deserialized.shape == original.shape
        assert deserialized.dtype == original.dtype
        
        # Values should match
        assert (deserialized == original).all()


class TestCosineSimilarity:
    """Tests for cosine similarity."""

    def test_cosine_similarity_identical(self):
        """Identical vectors have similarity 1.0."""
        import numpy as np
        
        vec = np.random.rand(384).astype(np.float32)
        vec = vec / np.linalg.norm(vec)  # Normalize
        
        similarity = embeddings.cosine_similarity(vec, vec)
        assert similarity == pytest.approx(1.0)

    def test_cosine_similarity_orthogonal(self):
        """Orthogonal vectors have similarity 0.0."""
        import numpy as np
        
        vec1 = np.zeros(384, dtype=np.float32)
        vec1[0] = 1.0
        
        vec2 = np.zeros(384, dtype=np.float32)
        vec2[1] = 1.0
        
        similarity = embeddings.cosine_similarity(vec1, vec2)
        assert similarity == pytest.approx(0.0)

    def test_cosine_similarity_batch(self):
        """Batch similarity computation works."""
        import numpy as np
        
        query = np.random.rand(384).astype(np.float32)
        query = query / np.linalg.norm(query)
        
        vectors = [np.random.rand(384).astype(np.float32) for _ in range(5)]
        vectors = [v / np.linalg.norm(v) for v in vectors]
        
        similarities = embeddings.cosine_similarity_batch(query, vectors)
        
        assert len(similarities) == 5
        assert all(isinstance(s, float) for s in similarities)
        assert all(-1 <= s <= 1 for s in similarities)


class TestAsyncLoading:
    """Tests for async model loading."""

    def test_load_model_async_callable(self):
        """load_model_async is callable."""
        # Just verify it doesn't crash - actual loading depends on environment
        # This test is about the interface, not the implementation
        assert callable(embeddings.load_model_async)

    def test_on_model_ready_callable(self):
        """on_model_ready is callable."""
        assert callable(embeddings.on_model_ready)
