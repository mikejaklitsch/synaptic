"""Content validation for the neural knowledge graph."""

import re
import logging
from dataclasses import dataclass
from typing import Optional

from .config import get_config, ValidationConfig
from .keywords import extract_keywords

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Result of content validation."""
    valid: bool
    reason: str = ""
    warnings: list[str] = None

    def __post_init__(self):
        if self.warnings is None:
            self.warnings = []


def validate_content(
    content: str,
    config: Optional[ValidationConfig] = None,
) -> ValidationResult:
    """
    Validate content before persisting to the knowledge graph.

    Checks:
    - Minimum length
    - Extractable keywords
    - Not gibberish (average word length)
    - Basic structure

    Returns ValidationResult with valid=True/False and reason.
    """
    if config is None:
        config = get_config().validation

    warnings = []

    # Strip and check empty
    content = content.strip()
    if not content:
        return ValidationResult(False, "Content is empty")

    # Check minimum length
    if len(content) < config.min_content_length:
        return ValidationResult(
            False,
            f"Content too short ({len(content)} chars, minimum {config.min_content_length})"
        )

    # Extract keywords and check minimum
    keywords = extract_keywords(content)
    if len(keywords) < config.min_keywords:
        return ValidationResult(
            False,
            f"Content lacks identifiable concepts ({len(keywords)} keywords, minimum {config.min_keywords})"
        )

    # Check for gibberish (very long average word length)
    words = re.findall(r'\b[a-zA-Z]+\b', content)
    if words:
        avg_word_len = sum(len(w) for w in words) / len(words)
        if avg_word_len > config.max_avg_word_length:
            return ValidationResult(
                False,
                f"Content appears malformed (avg word length {avg_word_len:.1f})"
            )

    # Check for excessive repetition (same word >50% of content)
    if words:
        word_counts = {}
        for w in words:
            w_lower = w.lower()
            word_counts[w_lower] = word_counts.get(w_lower, 0) + 1

        max_freq = max(word_counts.values())
        if max_freq > len(words) * 0.5 and len(words) > 10:
            return ValidationResult(
                False,
                "Content has excessive repetition"
            )

    # Check for mostly non-alphabetic content
    alpha_chars = sum(1 for c in content if c.isalpha())
    if len(content) > 50 and alpha_chars / len(content) < 0.3:
        warnings.append("Content is mostly non-alphabetic")

    # Check for very short sentences (might be list of keywords, not knowledge)
    sentences = re.split(r'[.!?]+', content)
    real_sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
    if len(real_sentences) == 0 and len(content) > 100:
        warnings.append("Content lacks complete sentences")

    return ValidationResult(True, "", warnings)


def validate_keywords(keywords: list[str]) -> ValidationResult:
    """
    Validate a list of keywords.

    Checks:
    - Not empty
    - No excessively long keywords
    - No obvious garbage
    """
    if not keywords:
        return ValidationResult(False, "No keywords provided")

    valid_keywords = []
    for kw in keywords:
        kw = kw.strip()
        if not kw:
            continue
        if len(kw) > 100:
            continue  # Skip excessively long
        if re.match(r'^[^a-zA-Z0-9]+$', kw):
            continue  # Skip non-alphanumeric only
        valid_keywords.append(kw)

    if not valid_keywords:
        return ValidationResult(False, "No valid keywords after filtering")

    return ValidationResult(True)


def sanitize_content(content: str) -> str:
    """
    Sanitize content for storage.

    - Normalize whitespace
    - Remove null bytes
    - Limit length
    """
    # Remove null bytes
    content = content.replace('\x00', '')

    # Normalize whitespace (but preserve intentional newlines)
    lines = content.split('\n')
    lines = [' '.join(line.split()) for line in lines]
    content = '\n'.join(lines)

    # Remove excessive blank lines
    while '\n\n\n' in content:
        content = content.replace('\n\n\n', '\n\n')

    # Limit total length (100KB should be plenty for knowledge)
    max_length = 100 * 1024
    if len(content) > max_length:
        content = content[:max_length] + "\n[Truncated]"

    return content.strip()
