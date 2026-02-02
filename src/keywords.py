"""Lightweight keyword extraction and matching - no neural networks."""

import re


# Extended stopwords for better filtering
STOPWORDS = {
    # Common words
    'the', 'and', 'for', 'are', 'but', 'not', 'you', 'all', 'can',
    'had', 'her', 'was', 'one', 'our', 'out', 'has', 'have', 'been',
    'would', 'could', 'should', 'their', 'will', 'each', 'make',
    'like', 'into', 'them', 'then', 'than', 'this', 'that', 'with',
    'from', 'they', 'what', 'which', 'when', 'where', 'there', 'these',
    'those', 'about', 'also', 'some', 'such', 'more', 'other', 'only',
    'just', 'most', 'very', 'after', 'before', 'being', 'between',
    'both', 'same', 'through', 'during', 'under', 'above', 'below',
    'used', 'using', 'uses', 'use',
    # Additional common words
    'how', 'why', 'who', 'whom', 'whose', 'does', 'did', 'doing',
    'here', 'its', 'it', 'any', 'many', 'much', 'few', 'less',
    'own', 'over', 'new', 'now', 'old', 'see', 'way', 'may',
    'say', 'she', 'two', 'get', 'set', 'got', 'let', 'put',
    'too', 'even', 'well', 'back', 'still', 'since', 'while',
    'need', 'want', 'know', 'think', 'look', 'come', 'take',
    'good', 'first', 'last', 'long', 'great', 'little', 'right',
    'high', 'different', 'small', 'large', 'next', 'early', 'young',
    'important', 'public', 'bad', 'world', 'without', 'however',
    'information', 'another', 'found', 'something', 'nothing', 'everything',
}


def extract_keywords(text: str, max_keywords: int = 15) -> list[str]:
    """
    Extract keywords from text using multiple strategies.

    Combines:
    - Technical identifiers (snake_case, CamelCase, backticks)
    - Named entities and proper nouns
    - Significant noun phrases
    - Domain-specific terms
    - TF-like scoring for important words
    """
    keywords = set()
    scored_keywords: dict[str, float] = {}

    # === Strategy 1: Technical identifiers (high priority) ===

    # Words in backticks (code/technical terms)
    backtick_pattern = r'`([^`]+)`'
    for match in re.findall(backtick_pattern, text):
        for word in re.split(r'[^a-zA-Z0-9_]+', match):
            if len(word) > 2:
                scored_keywords[word.lower()] = scored_keywords.get(word.lower(), 0) + 3.0

    # snake_case identifiers
    snake_case_pattern = r'\b[a-zA-Z]+(?:_[a-zA-Z0-9]+)+\b'
    for match in re.findall(snake_case_pattern, text):
        if len(match) > 3:
            scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 2.5

    # CamelCase/PascalCase identifiers
    camel_pattern1 = r'\b[a-z]+[A-Z][a-zA-Z]*\b'
    for match in re.findall(camel_pattern1, text):
        if len(match) > 3:
            scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 2.5

    camel_pattern2 = r'\b[A-Z]+[a-z][a-zA-Z]*\b'
    for match in re.findall(camel_pattern2, text):
        if len(match) > 3:
            scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 2.5

    # ALL_CAPS identifiers (acronyms)
    allcaps_pattern = r'\b[A-Z]{2,}[A-Z0-9]*\b'
    for match in re.findall(allcaps_pattern, text):
        if len(match) >= 2 and match not in {'THE', 'AND', 'FOR', 'ARE', 'BUT', 'NOT', 'OR'}:
            scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 2.0

    # File paths/names
    filepath_pattern = r'[\w./]+\.(?:js|ts|jsx|tsx|py|md|json|yaml|yml|toml|css|scss|html|go|rs|java|cpp|c|h)'
    for match in re.findall(filepath_pattern, text):
        filename = match.split('/')[-1].split('.')[0]
        if len(filename) > 2:
            scored_keywords[filename.lower()] = scored_keywords.get(filename.lower(), 0) + 2.0
        scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 1.5

    # Hyphenated identifiers
    hyphenated_pattern = r'\b[a-zA-Z][a-zA-Z0-9]*(?:-[a-zA-Z0-9]+)+\b'
    for match in re.findall(hyphenated_pattern, text):
        if len(match) > 3:
            scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 2.0

    # === Strategy 2: Named entities / proper nouns ===

    # Capitalized sequences (e.g., "Machine Learning", "React Native", "EU5")
    cap_sequence_pattern = r'\b([A-Z][a-z]*(?:\s+[A-Z][a-z]*)+)\b'
    for match in re.findall(cap_sequence_pattern, text):
        if len(match) > 3:
            scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 2.5

    # Single capitalized words (not at sentence start)
    sentences = re.split(r'[.!?]\s+', text)
    for sentence in sentences:
        words = sentence.split()
        for i, word in enumerate(words[1:], 1):  # Skip first word
            cleaned = re.sub(r'[^a-zA-Z0-9]', '', word)
            if cleaned and cleaned[0].isupper() and len(cleaned) > 2:
                scored_keywords[cleaned.lower()] = scored_keywords.get(cleaned.lower(), 0) + 1.5

    # Alphanumeric identifiers (EU5, Python3, GPT4, etc.)
    alphanum_pattern = r'\b[A-Z]+\d+[A-Za-z]*\b|\b[A-Z][a-z]+\d+\b'
    for match in re.findall(alphanum_pattern, text):
        scored_keywords[match.lower()] = scored_keywords.get(match.lower(), 0) + 2.5

    # === Strategy 3: Domain terms and significant words ===

    # All words for frequency analysis
    all_words = re.findall(r'\b[a-zA-Z]{3,}\b', text.lower())
    word_counts: dict[str, int] = {}

    for word in all_words:
        if word not in STOPWORDS:
            word_counts[word] = word_counts.get(word, 0) + 1

    total_words = len(all_words)

    # Score words by adjusted frequency (TF-like)
    for word, count in word_counts.items():
        # Boost for longer words (typically more meaningful)
        length_bonus = min(len(word) / 8, 1.0)
        # Frequency score with diminishing returns
        freq_score = min(count / 3, 2.0)
        # Boost words that appear multiple times but aren't too common
        if 2 <= count <= total_words / 5:
            freq_score *= 1.5

        scored_keywords[word] = scored_keywords.get(word, 0) + freq_score + length_bonus

    # === Strategy 4: Two-word phrases ===
    # Look for common noun phrases: adj+noun, noun+noun patterns
    words_list = re.findall(r'\b[a-zA-Z]{3,}\b', text)
    for i in range(len(words_list) - 1):
        w1, w2 = words_list[i].lower(), words_list[i + 1].lower()
        if w1 not in STOPWORDS and w2 not in STOPWORDS:
            phrase = f"{w1} {w2}"
            # Only add if both words appear elsewhere (validates the phrase)
            if word_counts.get(w1, 0) >= 1 and word_counts.get(w2, 0) >= 1:
                scored_keywords[phrase] = scored_keywords.get(phrase, 0) + 1.5

    # === Rank and select top keywords ===

    # Filter out very low scores and stopwords that snuck through
    filtered = {
        k: v for k, v in scored_keywords.items()
        if v >= 1.0 and k not in STOPWORDS
    }

    # Sort by score and take top keywords
    sorted_keywords = sorted(filtered.items(), key=lambda x: x[1], reverse=True)

    # Prefer single words and specific identifiers over phrases when scores are close
    result = []
    for kw, score in sorted_keywords:
        if len(result) >= max_keywords:
            break
        # Skip if a very similar keyword already exists
        if any(_similar(kw, existing) for existing in result):
            continue
        result.append(kw)

    # FALLBACK: If still no keywords, use longest words
    if not result and all_words:
        unique_words = [w for w in set(all_words) if w not in STOPWORDS]
        unique_words.sort(key=len, reverse=True)
        result = unique_words[:max_keywords]

    return result


def _similar(a: str, b: str) -> bool:
    """Check if two keywords are too similar (one contains the other)."""
    a_lower, b_lower = a.lower(), b.lower()
    # Same word
    if a_lower == b_lower:
        return True
    # One is substring of other (with word boundary)
    if f" {a_lower}" in f" {b_lower} " or f" {b_lower}" in f" {a_lower} ":
        return True
    return False


def keyword_overlap_score(keywords1: list[str], keywords2: list[str]) -> float:
    """Compute Jaccard similarity between keyword sets."""
    if not keywords1 or not keywords2:
        return 0.0

    set1 = set(k.lower() for k in keywords1)
    set2 = set(k.lower() for k in keywords2)

    intersection = len(set1 & set2)
    union = len(set1 | set2)

    if union == 0:
        return 0.0

    return intersection / union
