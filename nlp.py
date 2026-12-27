"""Pure-Python NLP preprocessing and TF-IDF + character n-gram matcher."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "am",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "have",
        "has",
        "had",
        "to",
        "of",
        "in",
        "on",
        "at",
        "for",
        "with",
        "by",
        "from",
        "as",
        "it",
        "its",
        "this",
        "that",
        "these",
        "those",
        "and",
        "or",
        "but",
        "if",
        "so",
        "can",
        "could",
        "would",
        "should",
        "will",
        "shall",
        "may",
        "might",
        "me",
        "my",
        "your",
        "you",
        "i",
        "we",
        "they",
        "them",
        "about",
        "please",
        "what",
        "who",
        "how",
        "why",
        "when",
        "where",
        "explain",
        "tell",
        "show",
        "give",
    }
)

CONTRACTIONS = {
    "what's": "what is",
    "whats": "what is",
    "who's": "who is",
    "where's": "where is",
    "when's": "when is",
    "why's": "why is",
    "how's": "how is",
    "i'm": "i am",
    "im": "i am",
    "you're": "you are",
    "we're": "we are",
    "they're": "they are",
    "it's": "it is",
    "that's": "that is",
    "don't": "do not",
    "dont": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "cannot",
    "cant": "cannot",
    "won't": "will not",
    "isn't": "is not",
    "aren't": "are not",
    "i've": "i have",
    "i'll": "i will",
    "you'll": "you will",
    "tf-idf": "tfidf",
    "tf idf": "tfidf",
}

_PUNCT_RE = re.compile(r"[^a-z0-9\s]")
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Lowercase text, expand contractions, and strip punctuation."""
    cleaned = text.strip().lower()
    for src, dst in CONTRACTIONS.items():
        cleaned = re.sub(rf"\b{re.escape(src)}\b", dst, cleaned)
    cleaned = _PUNCT_RE.sub(" ", cleaned)
    return _SPACE_RE.sub(" ", cleaned).strip()


def simple_stem(token: str) -> str:
    """Apply lightweight suffix normalization without altering short words."""
    if len(token) <= 3:
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("es") and len(token) > 4 and not token.endswith("ses"):
        return token[:-2]
    if token.endswith("s") and len(token) > 3 and not token.endswith("ss"):
        return token[:-1]
    return token


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Tokenize and lightly stem normalized text."""
    normalized = normalize_text(text)
    if not normalized:
        return []
    raw_tokens = normalized.split()
    filtered = [
        simple_stem(tok)
        for tok in raw_tokens
        if not (remove_stopwords and tok in STOPWORDS)
    ]
    if filtered:
        return filtered
    # Keep stopwords when a query consists solely of them (e.g. "who are you")
    return [simple_stem(tok) for tok in raw_tokens]


def char_ngrams(text: str, n: int = 3) -> list[str]:
    """Generate padded character n-grams for typo-resilient matching."""
    norm = normalize_text(text)
    if not norm:
        return []
    padded = f" {norm} "
    if len(padded) < n:
        return [padded]
    return [padded[i : i + n] for i in range(len(padded) - n + 1)]


def _cosine_similarity(vec_a: dict[str, float], norm_a: float, vec_b: dict[str, float], norm_b: float) -> float:
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b[term] for term, val in vec_a.items() if term in vec_b)
    return dot / (norm_a * norm_b)


@dataclass(frozen=True)
class MatchResult:
    """Best knowledge-base match produced by the TF-IDF matcher."""

    entry_id: str
    score: float
    matched_pattern: str


class _TfidfSpace:
    """Single-feature TF-IDF vector index with L2-normalized document norms."""

    def __init__(self, docs: list[list[str]]) -> None:
        self.num_docs = len(docs)
        df: Counter[str] = Counter()
        for tokens in docs:
            df.update(set(tokens))

        self.idf: dict[str, float] = {
            term: math.log((self.num_docs + 1) / (freq + 1)) + 1.0
            for term, freq in df.items()
        }
        self.doc_vectors: list[tuple[dict[str, float], float]] = [
            self._vectorize(tokens) for tokens in docs
        ]

    def _vectorize(self, tokens: list[str]) -> tuple[dict[str, float], float]:
        if not tokens:
            return {}, 0.0
        counts = Counter(tokens)
        total = len(tokens)
        vec: dict[str, float] = {}
        sq_sum = 0.0
        for term, count in counts.items():
            idf = self.idf.get(term)
            if idf is None:
                continue
            weight = (count / total) * idf
            vec[term] = weight
            sq_sum += weight * weight
        return vec, math.sqrt(sq_sum)

    def score_all(self, query_tokens: list[str]) -> list[float]:
        if self.num_docs == 0:
            return []
        q_vec, q_norm = self._vectorize(query_tokens)
        return [
            _cosine_similarity(q_vec, q_norm, doc_vec, doc_norm)
            for doc_vec, doc_norm in self.doc_vectors
        ]


class TfidfMatcher:
    """Hybrid word TF-IDF + character trigram matcher for FAQ/intent retrieval."""

    def __init__(self, items: list[tuple[str, str]]) -> None:
        """Build index from a list of (entry_id, pattern_text) pairs."""
        self.items = items
        self._norm_patterns = [normalize_text(pattern) for _, pattern in items]
        self._exact_lookup: dict[str, tuple[str, str]] = {}
        word_docs: list[list[str]] = []
        char_docs: list[list[str]] = []

        for idx, (entry_id, pattern) in enumerate(items):
            norm = self._norm_patterns[idx]
            if norm and norm not in self._exact_lookup:
                self._exact_lookup[norm] = (entry_id, pattern)
            word_docs.append(tokenize(pattern, remove_stopwords=True))
            char_docs.append(char_ngrams(pattern, n=3))

        self._word_space = _TfidfSpace(word_docs)
        self._char_space = _TfidfSpace(char_docs)

    def match(self, query: str, threshold: float = 0.36) -> MatchResult | None:
        """Return the highest-scoring entry above threshold, or None."""
        norm_query = normalize_text(query)
        if not norm_query or not self.items:
            return None

        if norm_query in self._exact_lookup:
            entry_id, pattern = self._exact_lookup[norm_query]
            return MatchResult(entry_id=entry_id, score=1.0, matched_pattern=pattern)

        word_scores = self._word_space.score_all(tokenize(query, remove_stopwords=True))
        char_scores = self._char_space.score_all(char_ngrams(query, n=3))

        best_per_entry: dict[str, tuple[float, str]] = {}
        for idx, (entry_id, pattern) in enumerate(self.items):
            lexical = 0.65 * word_scores[idx] + 0.35 * char_scores[idx]
            seq_ratio = SequenceMatcher(None, norm_query, self._norm_patterns[idx]).ratio()
            fuzzy = 0.75 * (0.5 * char_scores[idx] + 0.5 * seq_ratio)
            blended = max(lexical, fuzzy)
            prev = best_per_entry.get(entry_id)
            if prev is None or blended > prev[0]:
                best_per_entry[entry_id] = (blended, pattern)

        best_entry_id, (best_score, best_pattern) = max(
            best_per_entry.items(), key=lambda item: item[1][0]
        )
        if best_score < threshold:
            return None
        return MatchResult(
            entry_id=best_entry_id,
            score=round(best_score, 4),
            matched_pattern=best_pattern,
        )
