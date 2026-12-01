"""Phase 5 · Part 1 · Task 1 — Embedding Model Selection & Benchmarking

Tests validate:

* ``run_recall_at_k`` / ``run_precision_at_k`` on hand-worked examples,
* ``run_benchmark_embedder``: embedding dimension, per-document latency
  (against a fake model with a known cost per document), and Recall@5 /
  Recall@10 (against a reference brute-force cosine search) on a retrieval set
  built from TinyShakespeare speeches,
* a two-model comparison table where the better model wins.

To benchmark real models (e.g. the MTEB picks from the task), install
``sentence-transformers``, wire up ``get_embedding_model`` and run::

    PHASE5_EMBEDDING_MODELS=sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-large-en-v1.5 \\
        pytest tests/phase_5/part_1/test_embeddings.py -v -k RealModels

Recall on NarrativeQA is a written deliverable. The TinyShakespeare set here keeps
the tests offline and fast.
"""

import os
from typing import ClassVar

import numpy as np
import pytest

from tests.adapters_0 import get_embedding_model, run_benchmark_embedder, run_precision_at_k, run_recall_at_k
from tests.phase_5.common import HashingEmbedder, make_queries, rank_by_cosine, shakespeare_speeches

N_DOCS, N_QUERIES = 300, 60


@pytest.fixture(scope="module")
def retrieval_set():
    docs = list(shakespeare_speeches()[:N_DOCS])
    queries, relevant = make_queries(docs, N_QUERIES, seed=0)
    return docs, queries, relevant


def _reference_recall(embed_fn, docs, queries, relevant, k):
    doc_vecs, query_vecs = embed_fn(docs), embed_fn(queries)
    hits = [len(set(rank_by_cosine(q, doc_vecs)[:k]) & rel) / len(rel) for q, rel in zip(query_vecs, relevant)]
    return float(np.mean(hits))


# ============================================================================
# Retrieval metrics
# ============================================================================


class TestRetrievalMetrics:
    RETRIEVED: ClassVar[list[list[str]]] = [
        ["a", "b", "c", "d", "e"],
        ["x", "y", "z", "a", "b"],
        ["q", "r", "s", "t", "u"],
    ]
    RELEVANT: ClassVar[list[set[str]]] = [{"a", "c", "f"}, {"a"}, {"v"}]

    def test_recall_at_k(self):
        # query 1: {a, c} of {a, c, f} in top 5 → 2/3; query 2: a at rank 4 → 1; query 3: 0
        assert run_recall_at_k(self.RETRIEVED, self.RELEVANT, 5) == pytest.approx((2 / 3 + 1 + 0) / 3)
        # top 3: query 1 → 2/3, query 2 → 0
        assert run_recall_at_k(self.RETRIEVED, self.RELEVANT, 3) == pytest.approx((2 / 3) / 3)
        assert run_recall_at_k(self.RETRIEVED, self.RELEVANT, 1) == pytest.approx((1 / 3) / 3)

    def test_precision_at_k(self):
        assert run_precision_at_k(self.RETRIEVED, self.RELEVANT, 5) == pytest.approx((2 / 5 + 1 / 5 + 0) / 3)
        assert run_precision_at_k(self.RETRIEVED, self.RELEVANT, 1) == pytest.approx((1 + 0 + 0) / 3)

    def test_k_larger_than_list(self):
        assert run_recall_at_k([["a"]], [{"a", "b"}], 10) == pytest.approx(0.5)
        assert run_precision_at_k([["a"]], [{"a", "b"}], 10) == pytest.approx(0.1)


# ============================================================================
# Benchmarking an embedding model
# ============================================================================


class TestBenchmarkEmbedder:
    def test_report_matches_reference(self, retrieval_set):
        docs, queries, relevant = retrieval_set
        result = run_benchmark_embedder(HashingEmbedder(256), docs, queries, relevant)
        assert result["dimension"] == 256
        for k in (5, 10):
            assert result[f"recall@{k}"] == pytest.approx(
                _reference_recall(HashingEmbedder(256), docs, queries, relevant, k)
            )
        assert result["recall@10"] >= result["recall@5"] > 0.5

    def test_custom_ks(self, retrieval_set):
        docs, queries, relevant = retrieval_set
        result = run_benchmark_embedder(HashingEmbedder(64), docs, queries, relevant, ks=(1, 3))
        assert {"recall@1", "recall@3"} <= set(result) and result["dimension"] == 64
        assert result["recall@1"] == pytest.approx(_reference_recall(HashingEmbedder(64), docs, queries, relevant, 1))

    def test_documents_embedded_in_one_timed_call(self, retrieval_set):
        docs, queries, _ = retrieval_set
        model = HashingEmbedder(128, delay_per_text=0.002)
        result = run_benchmark_embedder(model, docs[:100], queries[:5], [{0}] * 5)
        assert any(call == docs[:100] for call in model.calls), "Embed all documents in a single embed_fn call"
        print(f"\nlatency: {result['latency_ms_per_doc']:.3f} ms/doc (fake model costs 2 ms/doc)")
        assert 2.0 - 0.05 <= result["latency_ms_per_doc"] <= 2.0 + 0.5

    def test_comparison_table_picks_the_better_model(self, retrieval_set):
        docs, queries, relevant = retrieval_set
        models = {"hash-8 (tiny)": HashingEmbedder(8), "hash-1024 (large)": HashingEmbedder(1024, delay_per_text=1e-4)}
        results = {name: run_benchmark_embedder(m, docs, queries, relevant) for name, m in models.items()}
        print("\n  model               dim   ms/doc   R@5    R@10")
        for name, r in results.items():
            print(
                f"  {name:<18} {r['dimension']:>4} {r['latency_ms_per_doc']:>8.3f} {r['recall@5']:.3f}  {r['recall@10']:.3f}"
            )
        small, large = results["hash-8 (tiny)"], results["hash-1024 (large)"]
        assert large["recall@5"] > small["recall@5"] + 0.2
        assert large["latency_ms_per_doc"] > small["latency_ms_per_doc"]


# ============================================================================
# Optional: real embedding models
# ============================================================================


@pytest.mark.skipif(not os.environ.get("PHASE5_EMBEDDING_MODELS"), reason="PHASE5_EMBEDDING_MODELS not set")
class TestRealModels:
    def test_embedding_benchmark_table(self, retrieval_set):
        docs, queries, relevant = retrieval_set
        print("\n  model                                      dim   ms/doc   R@5    R@10")
        for name in os.environ["PHASE5_EMBEDDING_MODELS"].split(","):
            embed_fn = get_embedding_model(name.strip())
            embed_fn(docs[:8])  # warm-up
            r = run_benchmark_embedder(embed_fn, docs, queries, relevant)
            print(
                f"  {name:<42} {r['dimension']:>4} {r['latency_ms_per_doc']:>8.3f} {r['recall@5']:.3f}  {r['recall@10']:.3f}"
            )
            assert r["recall@10"] >= r["recall@5"] > 0.3
