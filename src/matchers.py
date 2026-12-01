"""Relevance matchers: how relevant is each page to a campaign description?

Every matcher exposes  score(query, docs) -> np.ndarray  (higher = more relevant).

Matchers
  TfidfMatcher     - lexical, TF-IDF cosine similarity (scikit-learn)
  BM25Matcher      - lexical, Okapi BM25 implemented from scratch
  KeywordMatcher   - keyword / entity matching with typo-tolerant fuzzy matching
  EmbeddingMatcher - semantic, sentence-transformers (optional dependency)
  HybridMatcher    - weighted combination of normalised signals
"""
from __future__ import annotations

import math
import re
from collections import Counter
from difflib import SequenceMatcher

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in ENGLISH_STOP_WORDS and len(t) > 1]


def min_max(scores: np.ndarray) -> np.ndarray:
    lo, hi = float(scores.min()), float(scores.max())
    if hi - lo < 1e-12:
        return np.zeros_like(scores, dtype=float)
    return (scores - lo) / (hi - lo)


class TfidfMatcher:
    name = "tfidf"

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        matrix = vec.fit_transform(docs + [query])
        return cosine_similarity(matrix[-1], matrix[:-1]).ravel()


class BM25Matcher:
    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        tokenized = [tokenize(d) for d in docs]
        n_docs = len(tokenized)
        avg_len = sum(len(d) for d in tokenized) / max(n_docs, 1)
        df = Counter(t for d in tokenized for t in set(d))
        idf = {t: math.log(1 + (n_docs - n + 0.5) / (n + 0.5)) for t, n in df.items()}

        scores = np.zeros(n_docs)
        for i, doc in enumerate(tokenized):
            tf = Counter(doc)
            norm = self.k1 * (1 - self.b + self.b * len(doc) / max(avg_len, 1e-9))
            for term in set(tokenize(query)):
                if term in tf:
                    scores[i] += idf.get(term, 0.0) * tf[term] * (self.k1 + 1) / (tf[term] + norm)
        return scores


class KeywordMatcher:
    """Exact + fuzzy keyword/entity matching against the campaign keyword list."""

    name = "keyword"

    def __init__(self, fuzzy_cutoff: float = 0.85):
        self.fuzzy_cutoff = fuzzy_cutoff

    def _term_score(self, term: str, text: str, tokens: set[str]) -> float:
        term = term.lower()
        if term in text:
            return 1.0
        parts = term.split()
        if len(parts) == 1:
            best = max(
                (SequenceMatcher(None, term, t).ratio() for t in tokens if abs(len(t) - len(term)) <= 2),
                default=0.0,
            )
            return best if best >= self.fuzzy_cutoff else 0.0
        hits = sum(1 for p in parts if p in tokens)
        return 0.5 * hits / len(parts)

    def score(self, query: str, docs: list[str], keywords: list[str] | None = None) -> np.ndarray:
        keywords = keywords or [query]
        scores = np.zeros(len(docs))
        for i, doc in enumerate(docs):
            text = doc.lower()
            tokens = set(_TOKEN.findall(text))
            scores[i] = sum(self._term_score(k, text, tokens) for k in keywords) / len(keywords)
        return scores


class EmbeddingMatcher:
    """Semantic matching with sentence embeddings. Needs: pip install sentence-transformers"""

    name = "embedding"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self.model = SentenceTransformer(model_name)

    def score(self, query: str, docs: list[str]) -> np.ndarray:
        emb = self.model.encode([query] + docs, normalize_embeddings=True)
        return emb[1:] @ emb[0]


class HybridMatcher:
    """Weighted blend of min-max-normalised scores from several matchers."""

    name = "hybrid"

    def __init__(self, matchers: dict[str, object], weights: dict[str, float] | None = None):
        self.matchers = matchers
        self.weights = weights or {k: 1.0 for k in matchers}

    def score(self, query: str, docs: list[str], keywords: list[str] | None = None) -> np.ndarray:
        total = np.zeros(len(docs))
        for key, matcher in self.matchers.items():
            if isinstance(matcher, KeywordMatcher):
                raw = matcher.score(query, docs, keywords)
            else:
                raw = matcher.score(query, docs)
            total += self.weights.get(key, 1.0) * min_max(raw)
        return total / sum(self.weights.get(k, 1.0) for k in self.matchers)


def build_matchers(use_embeddings: bool = True) -> dict[str, object]:
    """Create all available matchers (embeddings are skipped if not installed)."""
    matchers: dict[str, object] = {
        "tfidf": TfidfMatcher(),
        "bm25": BM25Matcher(),
        "keyword": KeywordMatcher(),
    }
    if use_embeddings:
        try:
            matchers["embedding"] = EmbeddingMatcher()
        except Exception as exc:  # ImportError or offline model download failure
            print(f"[info] embedding matcher disabled ({type(exc).__name__}). "
                  "Install sentence-transformers to enable it.")
    matchers["hybrid"] = HybridMatcher(dict(matchers))
    return matchers
