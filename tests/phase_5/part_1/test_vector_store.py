"""Phase 5 · Part 1 · Task 2 — Vector Database Integration

Tests validate your vector database wrapper (Qdrant / ChromaDB / Weaviate):

* CRUD: insert, nearest-neighbour search with cosine scores, update (vector
  and metadata) by re-upserting an id, delete, count, independent collections,
* metadata filtering: equality, ranges (``$gt`` / ``$gte`` / ``$lt`` /
  ``$lte``), ``$in`` and AND-combinations, checked against brute force,
* search quality against exact brute-force cosine search (approximate indexes
  such as HNSW must still reach ≥95% recall@10),
* latency: search time vs. brute-force cosine similarity in NumPy at 1K, 10K
  and 100K documents.
"""

import time

import numpy as np
import pytest

from tests.adapters_0 import get_vector_store

DIM = 32
SOURCES = ["wiki", "news", "forum", "paper"]


def _random_vectors(n, dim=DIM, seed=0):
    return np.random.default_rng(seed).standard_normal((n, dim)).astype(np.float32)


def _metadata(i):
    return {"source": SOURCES[i % 4], "year": 2015 + i % 10, "doc": i}


def _filled_store(n=300, seed=0):
    vectors = _random_vectors(n, seed=seed)
    ids = [f"id{i}" for i in range(n)]
    store = get_vector_store(DIM)
    store.upsert(ids, vectors, [_metadata(i) for i in range(n)])
    return store, ids, vectors


def _cosines(query, vectors):
    v = vectors.astype(np.float64)
    q = query.astype(np.float64)
    return v @ q / (np.linalg.norm(v, axis=1) * np.linalg.norm(q))


def _exact_top_k(query, vectors, ids, k, mask=None):
    sims = _cosines(query, vectors)
    if mask is not None:
        sims = np.where(mask, sims, -np.inf)
    order = np.argsort(-sims, kind="stable")[:k]
    return [(ids[i], float(sims[i])) for i in order if np.isfinite(sims[i])]


def _check_results(results, query, vectors, ids, k, mask=None, min_recall=0.95):
    exact = _exact_top_k(query, vectors, ids, k, mask)
    assert len(results) == len(exact), f"Expected {len(exact)} results, got {len(results)}"
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True), "Results must be sorted best first"
    index = {id_: i for i, id_ in enumerate(ids)}
    for id_, score in results:
        assert score == pytest.approx(_cosines(query, vectors[index[id_]][None])[0], abs=1e-4), (
            "Score must be the cosine"
        )
        if mask is not None:
            assert mask[index[id_]], f"{id_} does not match the filter"
    if not exact:
        return
    recall = len({i for i, _ in results} & {i for i, _ in exact}) / len(exact)
    assert recall >= min_recall, f"recall@{k} vs. exact search = {recall:.2f}"


# ============================================================================
# CRUD
# ============================================================================


class TestCrud:
    def test_insert_count_and_search(self):
        store, ids, vectors = _filled_store()
        assert store.count() == 300
        for seed in range(5):
            q = _random_vectors(1, seed=100 + seed)[0]
            _check_results(store.search(q, 10), q, vectors, ids, 10, min_recall=0.9)

    def test_exact_match_scores_one(self):
        store, _, vectors = _filled_store()
        top_id, score = store.search(vectors[42] * 7.5, 1)[0]  # cosine ignores the length
        assert top_id == "id42" and score == pytest.approx(1.0, abs=1e-4)

    def test_upsert_replaces_vector_and_metadata(self):
        store, _, vectors = _filled_store()
        new_vector = _random_vectors(1, seed=999)[0]
        store.upsert(["id7"], new_vector[None], [{"source": "blog", "year": 1999, "doc": 7}])
        assert store.count() == 300, "Upserting an existing id must not add a document"
        assert store.search(new_vector, 1)[0][0] == "id7"
        assert all(id_ != "id7" or s < 0.99 for id_, s in store.search(vectors[7], 5)), "The old vector is still there"
        assert [i for i, _ in store.search(new_vector, 5, where={"source": "blog"})] == ["id7"]
        assert "id7" not in [i for i, _ in store.search(new_vector, 300, where={"source": SOURCES[7 % 4]})]

    def test_delete(self):
        store, _, vectors = _filled_store()
        store.delete(["id3", "id4", "id5"])
        assert store.count() == 297
        for i in (3, 4, 5):
            assert all(id_ not in {"id3", "id4", "id5"} for id_, _ in store.search(vectors[i], 10))

    def test_k_larger_than_collection(self):
        store = get_vector_store(DIM)
        vectors = _random_vectors(4)
        store.upsert(["a", "b", "c", "d"], vectors)
        results = store.search(vectors[0], 10)
        assert sorted(i for i, _ in results) == ["a", "b", "c", "d"] and results[0][0] == "a"

    def test_collections_are_independent(self):
        first, second = get_vector_store(DIM), get_vector_store(DIM)
        first.upsert(["x"], _random_vectors(1))
        assert first.count() == 1 and second.count() == 0
        assert second.search(_random_vectors(1)[0], 3) == []


# ============================================================================
# Metadata filtering
# ============================================================================

FILTERS = {
    "equality": ({"source": "news"}, lambda m: m["source"] == "news"),
    "range": ({"year": {"$gte": 2018, "$lt": 2021}}, lambda m: 2018 <= m["year"] < 2021),
    "open range": ({"year": {"$gt": 2022}}, lambda m: m["year"] > 2022),
    "upper bound": ({"year": {"$lte": 2016}}, lambda m: m["year"] <= 2016),
    "membership": ({"source": {"$in": ["wiki", "paper"]}}, lambda m: m["source"] in ("wiki", "paper")),
    "and": ({"source": "forum", "year": {"$gte": 2020}}, lambda m: m["source"] == "forum" and m["year"] >= 2020),
    "no match": ({"source": "tv"}, lambda m: False),
}


class TestMetadataFiltering:
    @pytest.mark.parametrize("name", list(FILTERS))
    def test_filter_matches_brute_force(self, name):
        where, predicate = FILTERS[name]
        store, ids, vectors = _filled_store()
        mask = np.array([predicate(_metadata(i)) for i in range(len(ids))])
        for seed in range(3):
            q = _random_vectors(1, seed=200 + seed)[0]
            results = store.search(q, 10, where=where)
            _check_results(results, q, vectors, ids, 10, mask=mask, min_recall=0.9)


# ============================================================================
# Search quality vs. exact search
# ============================================================================


class TestSearchQuality:
    def test_recall_against_exact_search(self):
        n = 5000
        vectors = _random_vectors(n, dim=64, seed=1)
        ids = [f"v{i}" for i in range(n)]
        store = get_vector_store(64)
        store.upsert(ids, vectors)
        queries = _random_vectors(50, dim=64, seed=2)
        recalls = []
        for q in queries:
            got = {i for i, _ in store.search(q, 10)}
            recalls.append(len(got & {i for i, _ in _exact_top_k(q, vectors, ids, 10)}) / 10)
        print(f"\nmean recall@10 vs. exact search over {n} vectors: {np.mean(recalls):.3f}")
        assert np.mean(recalls) >= 0.95


# ============================================================================
# Latency: vector database vs. brute force
# ============================================================================


def _brute_force_search(normed, query, k):
    sims = normed @ (query / np.linalg.norm(query))
    top = np.argpartition(-sims, k)[:k]
    return top[np.argsort(-sims[top])]


class TestVectorStorePerformance:
    def test_search_latency_vs_brute_force(self):
        dim, k, n_queries = 128, 10, 50
        queries = _random_vectors(n_queries, dim=dim, seed=7)
        print("\n  docs      insert (s)   store (ms/query)   brute force (ms/query)")
        ratios = {}
        for n in (1_000, 10_000, 100_000):
            vectors = _random_vectors(n, dim=dim, seed=n)
            store = get_vector_store(dim)
            t0 = time.perf_counter()
            store.upsert([str(i) for i in range(n)], vectors)
            insert = time.perf_counter() - t0
            assert store.count() == n
            normed = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
            store.search(queries[0], k)
            _brute_force_search(normed, queries[0], k)  # warm-up
            t0 = time.perf_counter()
            for q in queries:
                store.search(q, k)
            ours = (time.perf_counter() - t0) / n_queries
            t0 = time.perf_counter()
            for q in queries:
                _brute_force_search(normed, q, k)
            brute = (time.perf_counter() - t0) / n_queries
            ratios[n] = ours / brute
            print(f"  {n:>7,}   {insert:>10.2f}   {ours * 1e3:>16.3f}   {brute * 1e3:>22.3f}")
        assert ratios[100_000] <= 5, f"Search at 100K docs is {ratios[100_000]:.1f}x slower than NumPy brute force"
