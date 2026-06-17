"""
Cache-Augmented Generation (CAG) layer for the Egyptian Legal RAG system.

Two tiers:
  1. QueryCache   - semantic cache of (question -> full retrieval/answer result)
  2. ArticleCache - frequency-ranked cache of hot article chunks for O(1) lookup
                    and a small FAISS sub-index for fast pre-search.

Both are in-memory, process-local. No external dependencies beyond what's
already in your stack (faiss, numpy, sentence-transformers via the embedding
model you already load).
"""

import time
import threading
from collections import OrderedDict, Counter
from typing import List, Dict, Optional, Tuple

import numpy as np
import faiss


# =====================================================================
# Tier 1: Semantic Query Cache
# =====================================================================

class QueryCache:
    """
    LRU cache keyed by question embedding. A new question is a "hit" if its
    cosine similarity to any cached question exceeds `sim_threshold`.

    Stores the full pipeline output (retrieved articles + context + answer)
    so a hit skips FAISS search, intent filtering, grouping, context build,
    AND the LLM call.
    """

    def __init__(self, max_size: int = 500, sim_threshold: float = 0.93):
        self.max_size = max_size
        self.sim_threshold = sim_threshold
        self._lock = threading.Lock()
        # OrderedDict preserves insertion order -> supports LRU eviction
        self._store: "OrderedDict[str, Dict]" = OrderedDict()
        # Parallel array of embeddings for fast similarity search
        self._embeddings: List[np.ndarray] = []
        self._keys: List[str] = []
        self.hits = 0
        self.misses = 0

    def _find_match(self, q_vec: np.ndarray) -> Optional[str]:
        if not self._embeddings:
            return None
        mat = np.vstack(self._embeddings)  # (N, dim), already normalized
        sims = mat @ q_vec  # cosine sim since vectors are normalized
        best_idx = int(np.argmax(sims))
        if sims[best_idx] >= self.sim_threshold:
            return self._keys[best_idx]
        return None

    def get(self, question: str, q_vec: np.ndarray) -> Optional[Dict]:
        with self._lock:
            key = self._find_match(q_vec)
            if key is None:
                self.misses += 1
                return None
            self.hits += 1
            # move to end = mark as recently used
            self._store.move_to_end(key)
            entry = self._store[key]
            entry["_cache_hits"] = entry.get("_cache_hits", 0) + 1
            return entry

    def put(self, question: str, q_vec: np.ndarray, value: Dict):
        with self._lock:
            if question in self._store:
                self._store.move_to_end(question)
                self._store[question] = value
                return

            self._store[question] = value
            self._keys.append(question)
            self._embeddings.append(q_vec)

            if len(self._store) > self.max_size:
                oldest_key, _ = self._store.popitem(last=False)
                idx = self._keys.index(oldest_key)
                del self._keys[idx]
                del self._embeddings[idx]

    def stats(self) -> Dict:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_ratio": self.hits / total if total else 0.0,
            "size": len(self._store),
        }


# =====================================================================
# Tier 2: Frequency-Based Article Cache
# =====================================================================

class ArticleCache:
    """
    Tracks how often each (law_name, article_number) is retrieved.
    Keeps the top `max_hot_articles` as a fast in-memory dict AND builds a
    small FAISS sub-index containing only their embeddings, so a query can
    be checked against "hot" articles before (or in parallel with) the
    full FAISS index.
    """

    def __init__(self, max_hot_articles: int = 200, promote_every: int = 50):
        self.max_hot_articles = max_hot_articles
        self.promote_every = promote_every  # rebuild hot sub-index every N retrievals
        self._lock = threading.Lock()
        self._freq: Counter = Counter()
        self._article_lookup: Dict[Tuple[str, str], Dict] = {}  # (law,art)->chunk meta
        self._article_vectors: Dict[Tuple[str, str], np.ndarray] = {}

        self._hot_index: Optional[faiss.Index] = None
        self._hot_keys: List[Tuple[str, str]] = []
        self._since_last_rebuild = 0

        self.hot_hits = 0
        self.hot_misses = 0

    def record_retrieval(self, meta: Dict, q_vec: Optional[np.ndarray] = None):
        """Call this for every chunk returned by a full FAISS search."""
        key = (meta.get("law_name"), str(meta.get("article_number")))
        with self._lock:
            self._freq[key] += 1
            self._article_lookup[key] = meta
            if q_vec is not None and key not in self._article_vectors:
                # Approximate the article's embedding by the query vector that
                # retrieved it the first time. (Cheap; avoids re-embedding text.)
                self._article_vectors[key] = meta["embedding"]
            self._since_last_rebuild += 1
            if self._since_last_rebuild >= self.promote_every:
                self._rebuild_hot_index()
                self._since_last_rebuild = 0

    def _rebuild_hot_index(self):
        """Rebuild the small FAISS index over the top-N most frequent articles."""
        top_keys = [k for k, _ in self._freq.most_common(self.max_hot_articles)
                    if k in self._article_vectors]
        if not top_keys:
            self._hot_index = None
            self._hot_keys = []
            return

        vectors = np.vstack([self._article_vectors[k] for k in top_keys]).astype(np.float32)
        dim = vectors.shape[1]
        idx = faiss.IndexFlatIP(dim)
        idx.add(vectors)
        self._hot_index = idx
        self._hot_keys = top_keys

    def search_hot(self, q_vec: np.ndarray, top_n: int = 10,
                   min_score: float = 0.35) -> List[Dict]:
        """Search only the hot sub-index. Returns [] if no hot index or no hit."""
        with self._lock:
            if self._hot_index is None or self._hot_index.ntotal == 0:
                self.hot_misses += 1
                return []

            D, I = self._hot_index.search(
                q_vec.reshape(1, -1).astype(np.float32),
                min(top_n, self._hot_index.ntotal)
            )
            results = []
            for score, idx in zip(D[0], I[0]):
                if score < min_score:
                    continue
                key = self._hot_keys[idx]
                meta = self._article_lookup[key].copy()
                meta["_score"] = float(score)
                meta["_from_cache"] = True
                results.append(meta)

            if results:
                self.hot_hits += 1
            else:
                self.hot_misses += 1
            return results

    def stats(self) -> Dict:
        total = self.hot_hits + self.hot_misses
        return {
            "hot_hits": self.hot_hits,
            "hot_misses": self.hot_misses,
            "hot_hit_ratio": self.hot_hits / total if total else 0.0,
            "hot_index_size": len(self._hot_keys),
            "top_10_articles": self._freq.most_common(10),
        }


# =====================================================================
# Combined CAG layer (what rag.py will actually call)
# =====================================================================

class CAGLayer:
    """
    Wraps QueryCache + ArticleCache behind a single retrieve_with_cache()
    function with the same signature/return shape as retrieve_candidates(),
    so it's a drop-in in rag.py.
    """

    def __init__(self, query_cache: QueryCache, article_cache: ArticleCache):
        self.query_cache = query_cache
        self.article_cache = article_cache
        self.latencies = {"cache_hit": [], "hot_hit": [], "full_search": []}

    def record_latency(self, tier: str, seconds: float):
        self.latencies[tier].append(seconds)

    def latency_report(self) -> Dict:
        report = {}
        for tier, vals in self.latencies.items():
            if vals:
                report[tier] = {
                    "mean_ms": float(np.mean(vals)) * 1000,
                    "p50_ms": float(np.percentile(vals, 50)) * 1000,
                    "p95_ms": float(np.percentile(vals, 95)) * 1000,
                    "n": len(vals),
                }
        return report