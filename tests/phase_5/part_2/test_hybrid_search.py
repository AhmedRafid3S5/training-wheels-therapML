"""Phase 5 · Part 2 · Tasks 4–5 — Hybrid Search (BM25 + Dense + RRF) and Re-ranking

Tests validate:

* ``get_bm25_index``: BM25 scores from scratch, against a hand-worked example
  and a reference implementation, plus the properties that make BM25 work
  (term-frequency saturation, IDF, length normalisation),
* ``run_reciprocal_rank_fusion``: exact RRF scores and ordering,
* BM25 only vs. dense only vs. hybrid (RRF) on a corpus built so that each
  retriever fails on one kind of query (exact product codes vs. synonyms),
  and hybrid search gets both,
* ``run_rerank``: one batched cross-encoder call, correct ordering, and the
  Precision@5 gain of retrieve-top-20 → re-rank → top-5,
* latency.

To try a real cross-encoder, install ``sentence-transformers``, wire up
``get_cross_encoder`` and run::

    PHASE5_CROSS_ENCODER=cross-encoder/ms-marco-MiniLM-L-12-v2 \\
        pytest tests/phase_5/part_2/test_hybrid_search.py -v -k RealCrossEncoder
"""

import math
import os
import random
from collections import Counter

import numpy as np
import pytest

from tests.adapters_0 import get_bm25_index, get_cross_encoder, run_reciprocal_rank_fusion, run_rerank
from tests.phase_2.common import benchmark
from tests.phase_5.common import FACT_DOCS, ConceptEmbedder, hybrid_corpus, rank_by_cosine, shakespeare_speeches, words


class _ReferenceBM25:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.k1, self.b, self.n = k1, b, len(corpus)
        self.lengths = np.array([len(d) for d in corpus], dtype=float)
        self.avgdl = self.lengths.mean()
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for i, doc in enumerate(corpus):
            for term, tf in Counter(doc).items():
                self.postings.setdefault(term, []).append((i, tf))

    def get_scores(self, query):
        scores = np.zeros(self.n)
        for term in query:
            postings = self.postings.get(term, [])
            if not postings:
                continue
            idf = math.log(1 + (self.n - len(postings) + 0.5) / (len(postings) + 0.5))
            for i, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avgdl)
                scores[i] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores


def _reference_rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (k + rank)
    return scores


def _bm25_ranking(index, ids, query_tokens):
    """Ids with a positive BM25 score, best first (ties: corpus order)."""
    scores = np.asarray(index.get_scores(query_tokens), dtype=float)
    return [ids[i] for i in sorted(range(len(ids)), key=lambda i: (-scores[i], i)) if scores[i] > 0]


@pytest.fixture(scope="module")
def speech_corpus():
    return [words(s) for s in shakespeare_speeches()[:2000]]


# ============================================================================
# BM25
# ============================================================================


class TestBM25:
    def test_hand_example(self):
        corpus = [["a", "b"], ["a", "c", "c"], ["d"]]
        scores = np.asarray(get_bm25_index(corpus).get_scores(["c"]))
        # N = 3, n(c) = 1, avgdl = 2, doc 1: tf = 2, |D| = 3
        idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
        expected = idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 3 / 2))
        assert scores.shape == (3,)
        np.testing.assert_allclose(scores, [0.0, expected, 0.0], rtol=1e-9)

    @pytest.mark.parametrize("k1, b", [(1.5, 0.75), (1.2, 0.75), (2.0, 0.0), (0.9, 1.0)])
    def test_matches_reference(self, speech_corpus, k1, b):
        ours, ref = get_bm25_index(speech_corpus, k1=k1, b=b), _ReferenceBM25(speech_corpus, k1=k1, b=b)
        rng = random.Random(0)
        for _ in range(30):
            doc = rng.choice(speech_corpus)
            query = rng.sample(doc, min(4, len(doc))) + ["notaword"]
            np.testing.assert_allclose(np.asarray(ours.get_scores(query)), ref.get_scores(query), rtol=1e-9, atol=1e-12)

    def test_term_frequency_saturates(self):
        corpus = [["x"] * tf + ["pad"] * (10 - tf) for tf in range(1, 11)] + [["other"] * 10]
        scores = np.asarray(get_bm25_index(corpus).get_scores(["x"]))[:10]
        gains = np.diff(scores)
        assert (gains > 0).all(), "More occurrences should score higher"
        assert (np.diff(gains) < 0).all(), "...with diminishing returns"
        idf = math.log(1 + (11 - 10 + 0.5) / (10 + 0.5))
        assert scores.max() < idf * (1.5 + 1), "A single term can never contribute more than IDF·(k1 + 1)"

    def test_rare_terms_weigh_more(self):
        corpus = [["common", "rare"]] + [["common", "filler"]] * 9
        index = get_bm25_index(corpus)
        rare, common = np.asarray(index.get_scores(["rare"]))[0], np.asarray(index.get_scores(["common"]))[0]
        assert rare > 3 * common

    def test_length_normalisation(self):
        corpus = [["term", "a"], ["term"] + ["b"] * 20, ["c"] * 5]
        short, long_ = np.asarray(get_bm25_index(corpus, b=0.75).get_scores(["term"]))[:2]
        assert short > long_, "With b > 0 the same tf in a longer document scores lower"
        flat = np.asarray(get_bm25_index(corpus, b=0.0).get_scores(["term"]))[:2]
        assert flat[0] == pytest.approx(flat[1]), "b = 0 disables length normalisation"

    def test_repeated_query_terms_and_unknown_terms(self, speech_corpus):
        index = get_bm25_index(speech_corpus)
        once = np.asarray(index.get_scores(["king"]))
        np.testing.assert_allclose(np.asarray(index.get_scores(["king", "king"])), 2 * once)
        assert not np.asarray(index.get_scores(["qwertyuiop"])).any()


# ============================================================================
# Reciprocal Rank Fusion
# ============================================================================


class TestRRF:
    def test_hand_example(self):
        out = run_reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]], k=60)
        assert [d for d, _ in out] == ["b", "c", "a", "d"]
        expected = {"a": 1 / 61, "b": 1 / 62 + 1 / 61, "c": 1 / 63 + 1 / 62, "d": 1 / 63}
        for doc, score in out:
            assert score == pytest.approx(expected[doc])

    def test_k_parameter(self):
        out = dict(run_reciprocal_rank_fusion([["a", "b"], ["b"]], k=0))
        assert out == pytest.approx({"a": 1.0, "b": 0.5 + 1.0})

    def test_matches_reference_on_random_rankings(self):
        rng = random.Random(0)
        docs = [f"doc{i}" for i in range(50)]
        for _ in range(20):
            rankings = [rng.sample(docs, rng.randint(1, 30)) for _ in range(rng.randint(1, 4))]
            out = run_reciprocal_rank_fusion(rankings)
            expected = _reference_rrf(rankings)
            assert {d for d, _ in out} == set(expected)
            scores = [s for _, s in out]
            assert scores == sorted(scores, reverse=True)
            for doc, score in out:
                assert score == pytest.approx(expected[doc])

    def test_agreement_beats_a_single_first_place(self):
        """A document ranked 2nd by both retrievers beats one ranked 1st by only one."""
        out = run_reciprocal_rank_fusion([["x", "both", "p"], ["y", "both", "q"]])
        assert out[0][0] == "both"


# ============================================================================
# BM25 vs. dense vs. hybrid
# ============================================================================


class TestHybridSearch:
    def test_hybrid_beats_both_retrievers(self):
        docs, keyword, semantic = hybrid_corpus()
        ids = list(docs)
        index = get_bm25_index([words(docs[i]) for i in ids])
        embed = ConceptEmbedder()
        doc_vecs = embed([docs[i] for i in ids])

        def retrieve(query):
            bm25 = _bm25_ranking(index, ids, words(query))
            dense = [ids[i] for i in rank_by_cosine(embed([query])[0], doc_vecs)]
            hybrid = [d for d, _ in run_reciprocal_rank_fusion([bm25, dense])]
            return {"BM25": bm25, "dense": dense, "hybrid (RRF)": hybrid}

        recall = {}
        print("\n  retriever       keyword R@5  semantic R@5  all R@5")
        for name in ("BM25", "dense", "hybrid (RRF)"):
            per_type = {}
            for kind, queries in (("keyword", keyword), ("semantic", semantic)):
                per_type[kind] = np.mean([doc in retrieve(q)[name][:5] for q, doc in queries])
            recall[name] = (per_type["keyword"] + per_type["semantic"]) / 2
            print(f"  {name:<14} {per_type['keyword']:>12.2f} {per_type['semantic']:>13.2f} {recall[name]:>8.2f}")
        assert recall["BM25"] == pytest.approx(0.5) and recall["dense"] == pytest.approx(0.5)
        assert recall["hybrid (RRF)"] == 1.0


# ============================================================================
# Re-ranking
# ============================================================================


def _overlap_cross_encoder(calls):
    """Fake cross-encoder: number of shared words between query and passage."""

    def score_fn(pairs):
        calls.append(list(pairs))
        return [float(len(set(words(q)) & set(words(p)))) for q, p in pairs]

    return score_fn


class TestRerank:
    def test_single_batched_call_and_order(self):
        calls = []
        candidates = [("c0", "red apple"), ("c1", "green apple pie"), ("c2", "banana"), ("c3", "apple pie with cream")]
        out = run_rerank("apple pie", candidates, _overlap_cross_encoder(calls), top_n=3)
        assert len(calls) == 1, "Score all candidates in one cross-encoder call"
        assert calls[0] == [("apple pie", text) for _, text in candidates]
        assert out == ["c1", "c3", "c0"], "Sort by score; ties keep the original order"

    def test_top_n_larger_than_candidates(self):
        out = run_rerank("q", [("a", "x"), ("b", "q")], _overlap_cross_encoder([]), top_n=10)
        assert out == ["b", "a"]

    def test_precision_at_5_improves(self):
        """First stage returns the 4 relevant passages at ranks 7–10 of 20."""
        relevant = {f"r{i}" for i in range(4)}
        candidates = [(f"n{i}", f"unrelated passage number {i}") for i in range(6)]
        candidates += [(f"r{i}", f"penicillin was discovered by fleming, fact {i}") for i in range(4)]
        candidates += [(f"n{i}", f"another unrelated passage {i}") for i in range(6, 16)]
        before = sum(c in relevant for c, _ in candidates[:5]) / 5
        after_ids = run_rerank("who discovered penicillin", candidates, _overlap_cross_encoder([]), top_n=5)
        after = sum(c in relevant for c in after_ids) / 5
        print(f"\nPrecision@5: first stage {before:.2f} → after re-ranking {after:.2f}")
        assert before == 0.0 and after == pytest.approx(0.8)


@pytest.mark.skipif(not os.environ.get("PHASE5_CROSS_ENCODER"), reason="PHASE5_CROSS_ENCODER not set")
class TestRealCrossEncoder:
    def test_reranks_the_right_passage_first(self):
        score_fn = get_cross_encoder(os.environ["PHASE5_CROSS_ENCODER"])
        candidates = list(FACT_DOCS.items())[::-1]
        out = run_rerank("Who discovered penicillin?", candidates, score_fn, top_n=5)
        print(f"\nre-ranked: {out}")
        assert out[0] == "penicillin"


# ============================================================================
# Latency
# ============================================================================


class TestHybridSearchPerformance:
    def test_bm25_speed(self, speech_corpus):
        rng = random.Random(1)
        queries = [rng.sample(rng.choice(speech_corpus), 3) for _ in range(200)]

        def run(factory):
            index = factory(speech_corpus)
            for q in queries:
                index.get_scores(q)

        ours = benchmark(lambda: run(get_bm25_index), "BM25 (ours)", n_iter=3)
        ref = benchmark(lambda: run(_ReferenceBM25), "BM25 (reference)", n_iter=3)
        print(
            f"\nBM25 index 2000 docs + 200 queries: ours={ours * 1e3:.0f} ms  ref={ref * 1e3:.0f} ms  ratio={ours / ref:.1f}x"
        )
        assert ours <= 5 * ref
