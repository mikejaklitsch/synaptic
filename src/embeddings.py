"""Embedding support for semantic search.

Uses sentence-transformers for local embeddings. Falls back gracefully
if not installed.
"""

import logging
import threading
import numpy as np
from typing import Optional, Callable
from pathlib import Path

logger = logging.getLogger(__name__)

# Lazy-loaded model
_model = None
_model_name = "all-MiniLM-L6-v2"  # Good balance of speed/quality, ~80MB
_embedding_dim = 384  # Dimension for all-MiniLM-L6-v2

# Track if embeddings are available
_embeddings_available: Optional[bool] = None

# Async loading state
_model_loading = False
_model_load_lock = threading.Lock()
_model_ready_callbacks: list[Callable[[], None]] = []


def is_available() -> bool:
    """Check if embedding support is available."""
    global _embeddings_available

    if _embeddings_available is None:
        try:
            from sentence_transformers import SentenceTransformer
            _embeddings_available = True
        except ImportError:
            _embeddings_available = False
            logger.info(
                "sentence-transformers not installed. "
                "Install with: pip install sentence-transformers"
            )

    return _embeddings_available


def is_loading() -> bool:
    """Check if model is currently loading in background."""
    return _model_loading


def is_ready() -> bool:
    """Check if model is loaded and ready to use."""
    return _model is not None


def load_model_async(callback: Optional[Callable[[], None]] = None):
    """
    Start loading the model in a background thread.

    Args:
        callback: Optional function to call when model is ready
    """
    global _model_loading, _model

    if not is_available():
        if callback:
            callback()
        return

    if _model is not None:
        # Already loaded
        if callback:
            callback()
        return

    with _model_load_lock:
        if _model_loading:
            # Already loading, just register callback
            if callback:
                _model_ready_callbacks.append(callback)
            return

        _model_loading = True
        if callback:
            _model_ready_callbacks.append(callback)

    def load():
        global _model, _model_loading
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model in background: {_model_name}")
            model = SentenceTransformer(_model_name)

            with _model_load_lock:
                _model = model
                _model_loading = False
                callbacks = _model_ready_callbacks.copy()
                _model_ready_callbacks.clear()

            logger.info("Embedding model loaded successfully")

            # Call all registered callbacks
            for cb in callbacks:
                try:
                    cb()
                except Exception as e:
                    logger.warning(f"Model ready callback failed: {e}")

        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            with _model_load_lock:
                _model_loading = False
                _model_ready_callbacks.clear()

    thread = threading.Thread(target=load, daemon=True)
    thread.start()


def on_model_ready(callback: Callable[[], None]):
    """Register a callback to be called when the model is ready."""
    if _model is not None:
        callback()
    else:
        with _model_load_lock:
            _model_ready_callbacks.append(callback)


def get_model():
    """Get or load the embedding model (synchronous)."""
    global _model

    if not is_available():
        return None

    if _model is None:
        # If async loading is in progress, wait for it
        if _model_loading:
            # Give it a moment to finish
            import time
            for _ in range(100):  # Wait up to 10 seconds
                if _model is not None:
                    break
                time.sleep(0.1)

        # If still not loaded, load synchronously
        if _model is None:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Loading embedding model: {_model_name}")
            _model = SentenceTransformer(_model_name)
            logger.info("Embedding model loaded")

    return _model


def get_model_signature() -> str:
    """Get a unique signature for the current model configuration."""
    return f"{_model_name}:{_embedding_dim}"


def get_embedding_dim() -> int:
    """Get the embedding dimension."""
    return _embedding_dim


def encode(text: str) -> Optional[np.ndarray]:
    """
    Encode text to embedding vector.

    Returns None if embeddings not available.
    """
    model = get_model()
    if model is None:
        return None

    # Truncate very long text to avoid OOM
    max_chars = 8000
    if len(text) > max_chars:
        text = text[:max_chars]

    embedding = model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
    return embedding.astype(np.float32)


def encode_batch(texts: list[str]) -> Optional[list[np.ndarray]]:
    """
    Encode multiple texts efficiently.

    Returns None if embeddings not available.
    """
    model = get_model()
    if model is None:
        return None

    # Truncate long texts
    max_chars = 8000
    texts = [t[:max_chars] if len(t) > max_chars else t for t in texts]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 10
    )
    return [e.astype(np.float32) for e in embeddings]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Compute cosine similarity between two embeddings.

    Since embeddings are normalized, this is just dot product.
    """
    return float(np.dot(a, b))


def cosine_similarity_batch(query: np.ndarray, embeddings: list[np.ndarray]) -> list[float]:
    """
    Compute cosine similarity between query and multiple embeddings.
    """
    if not embeddings:
        return []

    # Stack into matrix for efficient computation
    matrix = np.vstack(embeddings)
    similarities = np.dot(matrix, query)
    return similarities.tolist()


def embedding_to_bytes(embedding: np.ndarray) -> bytes:
    """Serialize embedding for storage."""
    return embedding.tobytes()


def bytes_to_embedding(data: bytes) -> np.ndarray:
    """Deserialize embedding from storage."""
    return np.frombuffer(data, dtype=np.float32)
