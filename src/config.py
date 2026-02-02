"""Configuration management for the neural knowledge graph."""

import json
import logging
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class KeywordScoringConfig:
    """Weights for keyword extraction scoring."""
    backtick_weight: float = 3.0
    snake_case_weight: float = 2.5
    camel_case_weight: float = 2.5
    all_caps_weight: float = 2.0
    file_path_weight: float = 2.0
    hyphenated_weight: float = 2.0
    proper_noun_weight: float = 1.5
    alphanum_weight: float = 2.5
    frequency_multiplier: float = 1.5
    phrase_weight: float = 1.5


@dataclass
class EdgeConfig:
    """Configuration for edge creation and decay."""
    # Initial edge creation
    min_similarity_keywords: float = 0.15  # Minimum keyword overlap for edge
    min_similarity_embedding: float = 0.5  # Minimum embedding similarity for edge
    require_both_signals: bool = True  # Require both keyword AND embedding match
    max_initial_weight: float = 0.6  # Cap on initial edge weight
    max_connections_on_create: int = 5  # Max edges created when adding node

    # Co-access settings
    co_access_boost: float = 0.15  # Weight boost when nodes accessed together
    co_access_decay_on_failure: float = 0.05  # Weight reduction on negative signal

    # Edge decay
    decay_after_days: int = 30  # Start decaying edges after this many days
    decay_factor: float = 0.9  # Multiply weight by this on decay
    decay_floor: float = 0.05  # Minimum weight (don't decay below this)
    min_connections: int = 2   # Preserve at least this many connections per node

    # Smart decay settings
    preserve_threshold: float = 0.7  # High-weight edges decay at half rate
    semantic_preservation: bool = True  # Check embedding similarity before decay
    semantic_preserve_threshold: float = 0.6  # Skip decay if nodes are still semantically similar

    # Distance-aware connection rules
    # Closer nodes need higher similarity to justify a direct edge
    # Formula: required_similarity = base + (distance_penalty / graph_distance)
    distance_aware_connections: bool = True  # Enable distance-based edge filtering
    base_similarity_threshold: float = 0.4  # Base similarity needed for any edge
    distance_penalty: float = 0.3  # Added penalty for close nodes (divided by distance)
    # Example: distance=2 (siblings) needs 0.4 + 0.3/2 = 0.55 similarity
    # Example: distance=4 (cousins) needs 0.4 + 0.3/4 = 0.475 similarity
    # Example: distance=None (unconnected) needs just 0.4 similarity


@dataclass
class ValidationConfig:
    """Configuration for content validation."""
    min_content_length: int = 50  # Minimum characters
    min_keywords: int = 3  # Minimum extractable keywords
    max_avg_word_length: int = 15  # Reject if average word is longer (garbage detection)
    reject_duplicates: bool = True  # Reject near-duplicate content
    duplicate_threshold: float = 0.85  # Embedding similarity threshold for duplicates


@dataclass
class SearchConfig:
    """Configuration for search and retrieval."""
    use_hybrid_search: bool = True  # Combine keywords + embeddings
    keyword_weight: float = 0.3  # Weight for keyword score in hybrid
    embedding_weight: float = 0.7  # Weight for embedding score in hybrid
    rerank_top_k: int = 20  # Number of candidates to rerank with embeddings


@dataclass
class NKGConfig:
    """Main configuration for the neural knowledge graph."""
    keywords: KeywordScoringConfig = field(default_factory=KeywordScoringConfig)
    edges: EdgeConfig = field(default_factory=EdgeConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    search: SearchConfig = field(default_factory=SearchConfig)

    def save(self, path: Path):
        """Save configuration to JSON file."""
        with open(path, 'w') as f:
            json.dump(asdict(self), f, indent=2)
        logger.info(f"Saved config to {path}")

    @classmethod
    def load(cls, path: Path) -> "NKGConfig":
        """Load configuration from JSON file."""
        if not path.exists():
            logger.info(f"Config file {path} not found, using defaults")
            return cls()

        try:
            with open(path) as f:
                data = json.load(f)

            return cls(
                keywords=KeywordScoringConfig(**data.get('keywords', {})),
                edges=EdgeConfig(**data.get('edges', {})),
                validation=ValidationConfig(**data.get('validation', {})),
                search=SearchConfig(**data.get('search', {})),
            )
        except Exception as e:
            logger.warning(f"Failed to load config from {path}: {e}, using defaults")
            return cls()

    @classmethod
    def from_env(cls) -> "NKGConfig":
        """Load configuration, checking for config file in standard locations."""
        import os

        # Check environment variable first
        config_path = os.environ.get('NKG_CONFIG')
        if config_path:
            return cls.load(Path(config_path))

        # Check standard locations
        locations = [
            Path.cwd() / '.nkg' / 'config.json',
            Path.cwd() / 'nkg.config.json',
            Path.home() / '.nkg' / 'config.json',
        ]

        for loc in locations:
            if loc.exists():
                return cls.load(loc)

        return cls()


# Global config instance (lazy loaded)
_config: Optional[NKGConfig] = None


def get_config() -> NKGConfig:
    """Get the global configuration instance."""
    global _config
    if _config is None:
        _config = NKGConfig.from_env()
    return _config


def set_config(config: NKGConfig):
    """Set the global configuration instance."""
    global _config
    _config = config
