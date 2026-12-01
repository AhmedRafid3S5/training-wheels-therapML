"""Helpers shared by the Phase 5 tests: deterministic fake embedders, small
corpora with known answers, fake LLMs and reference retrieval code."""

import functools
import itertools
import random
import re
import threading
import time
import zlib

import numpy as np

from tests.common import load_tinyshakespeare


def words(text: str) -> list[str]:
    """Lowercase alphanumeric words."""
    return re.findall(r"[a-z0-9]+", text.lower())


def cosine_matrix(queries: np.ndarray, docs: np.ndarray) -> np.ndarray:
    q = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    d = docs / np.linalg.norm(docs, axis=1, keepdims=True)
    return q @ d.T


def rank_by_cosine(query_vec: np.ndarray, doc_vecs: np.ndarray) -> list[int]:
    """Document indices by decreasing cosine similarity (ties: lower index first)."""
    sims = cosine_matrix(query_vec[None, :].astype(np.float64), doc_vecs.astype(np.float64))[0]
    return sorted(range(len(sims)), key=lambda i: (-round(float(sims[i]), 12), i))


# ============================================================================
# Fake embedding models
# ============================================================================


class HashingEmbedder:
    """Lexical "embedding model": a signed bag-of-words hashed into *dim*
    buckets. Not normalised. Small *dim* = many collisions = a worse model."""

    def __init__(self, dim: int = 256, delay_per_text: float = 0.0):
        self.dim, self.delay_per_text = dim, delay_per_text
        self.calls: list[list[str]] = []
        self.lock = threading.Lock()

    def _vector(self, text):
        v = np.zeros(self.dim, dtype=np.float32)
        for w in words(text):
            h = zlib.crc32(w.encode())
            v[h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        v[0] += 0.01  # never the zero vector
        return v

    def __call__(self, texts):
        texts = list(texts)
        with self.lock:
            self.calls.append(texts)
        if self.delay_per_text:
            time.sleep(self.delay_per_text * len(texts))
        return np.stack([self._vector(t) for t in texts]) if texts else np.zeros((0, self.dim), np.float32)


# Each concept has words that appear in the corpus and one synonym that only
# ever appears in queries (so BM25 cannot match it, but a "semantic" model can).
CONCEPTS = [
    (["car", "automobile"], "motorcar"),
    (["doctor", "physician"], "medic"),
    (["buy", "purchase"], "procure"),
    (["fast", "quick"], "speedy"),
    (["house", "home"], "dwelling"),
    (["price", "cost"], "tariff"),
    (["repair", "fix"], "mend"),
    (["big", "large"], "enormous"),
    (["child", "kid"], "youngster"),
    (["boat", "ship"], "vessel"),
    (["law", "rule"], "statute"),
    (["old", "ancient"], "elderly"),
]
_CONCEPT_OF = {w: i for i, (corpus, query) in enumerate(CONCEPTS) for w in corpus + [query]}


class ConceptEmbedder:
    """ "Semantic" embedding model: synonyms map to the same concept and every
    other word (product codes, filler) is ignored. A constant bias component
    keeps vectors non-zero, so a query with no known concept has a low cosine
    similarity (≈0.14) with every document."""

    dim = len(CONCEPTS) + 1

    def __init__(self):
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        out[:, 0] = 0.25
        for row, text in enumerate(texts):
            for w in words(text):
                if w in _CONCEPT_OF:
                    out[row, 1 + _CONCEPT_OF[w]] = 1.0
        return out


# ============================================================================
# Hybrid-search corpus: 48 documents, keyword queries and semantic queries
# ============================================================================


@functools.cache
def hybrid_corpus():
    """``(documents, keyword_queries, semantic_queries)``.

    Document ``d{i}`` mentions three concepts (a unique combination, using
    corpus words) and a unique product code ``zx{100+i}``. A *keyword* query is
    just a product code: BM25 nails it, the semantic model sees nothing. A
    *semantic* query names the three concepts with query-only synonyms: the
    semantic model nails it, BM25 matches nothing. Queries are
    ``(text, relevant_doc_id)`` pairs.
    """
    triples = list(itertools.combinations(range(len(CONCEPTS)), 3))[::4][:48]
    docs, keyword, semantic = {}, [], []
    for i, triple in enumerate(triples):
        w = [CONCEPTS[c][0][(i + j) % 2] for j, c in enumerate(triple)]
        doc_id = f"d{i}"
        docs[doc_id] = f"A note about the {w[0]}, the {w[1]} and the {w[2]}. Item zx{100 + i}."
        if i % 2 == 0 and i >= 6:
            keyword.append((f"Find zx{100 + i}", doc_id))
        elif i % 2 == 1 and i >= 6:
            semantic.append((" ".join(CONCEPTS[c][1] for c in triple), doc_id))
    return docs, keyword[:12], semantic[:12]


# ============================================================================
# A small encyclopedia (HyDE, query decomposition, re-ranking, RAG pipeline)
# ============================================================================

FACT_DOCS = {
    "penicillin": "Penicillin was discovered by Alexander Fleming in 1928 after mould killed bacteria in a culture dish.",
    "eiffel": "The Eiffel Tower in Paris was completed in 1889 as the entrance arch to the world fair.",
    "python": "Python is a programming language created by Guido van Rossum and first released in 1991.",
    "reef": "The Great Barrier Reef off Queensland is the largest coral reef system on Earth.",
    "everest": "Mount Everest in the Himalayas is the highest mountain above sea level at 8849 metres.",
    "moon": "Apollo 11 landed the first humans on the Moon in July 1969, and Neil Armstrong stepped out first.",
    "dna": "The double helix structure of DNA was described by James Watson and Francis Crick in 1953.",
    "telephone": "Alexander Graham Bell was granted the first patent for the telephone in 1876.",
    "amazon": "The Amazon River carries more water than any other river and flows into the Atlantic Ocean.",
    "printing": "Johannes Gutenberg introduced the movable type printing press in Europe around 1440.",
    "relativity": "Albert Einstein published the special theory of relativity in 1905.",
    "nile": "The Nile flows north through eleven countries and empties into the Mediterranean Sea.",
}


class ScriptedLLM:
    """``llm(prompt) -> str``. Returns ``replies[i % len(replies)]`` on call
    ``i``, or ``reply_fn(prompt)`` if given. Records every prompt."""

    def __init__(self, replies=None, reply_fn=None):
        self.replies, self.reply_fn = replies or [""], reply_fn
        self.prompts: list[str] = []

    def __call__(self, prompt):
        self.prompts.append(prompt)
        if self.reply_fn is not None:
            return self.reply_fn(prompt)
        return self.replies[(len(self.prompts) - 1) % len(self.replies)]


# ============================================================================
# TinyShakespeare retrieval set (embedding benchmark, chunking comparison)
# ============================================================================


@functools.cache
def shakespeare_speeches(min_words: int = 30) -> tuple[str, ...]:
    """Speeches (blank-line separated blocks) with at least *min_words* words."""
    blocks = load_tinyshakespeare().split("\n\n")
    return tuple(b for b in blocks if len(b.split()) >= min_words)


def make_queries(texts, n_queries, seed=0, span=10, drop=3):
    """``(queries, relevant)``: each query is a lowercase *span*-word window
    from a random text with *drop* words removed. ``relevant[i]`` is the set
    holding that text's index."""
    rng = random.Random(seed)
    if n_queries <= len(texts):
        indices = rng.sample(range(len(texts)), n_queries)
    else:
        indices = [rng.randrange(len(texts)) for _ in range(n_queries)]
    queries, relevant = [], []
    for idx in indices:
        ws = words(texts[idx])
        start = rng.randrange(max(1, len(ws) - span))
        window = ws[start : start + span]
        for _ in range(min(drop, len(window) - 1)):
            window.pop(rng.randrange(len(window)))
        queries.append(" ".join(window))
        relevant.append({idx})
    return queries, relevant
