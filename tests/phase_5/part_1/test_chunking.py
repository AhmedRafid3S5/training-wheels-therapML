"""Phase 5 · Part 1 · Task 3 — Chunking Strategy Comparison

Tests validate the three chunking strategies:

* ``run_fixed_size_chunks``: fixed-size windows with overlap (hand-worked
  examples, a reference implementation, coverage / overlap invariants),
* ``run_recursive_split``: recursive character splitting that respects
  paragraph → line → sentence → word boundaries, is lossless
  (``"".join(chunks) == text``), never exceeds the chunk size and merges
  greedily,
* ``run_parent_document_retrieval``: search small chunks, return whole
  parent documents (deduplicated, in rank order),
* a comparison table (Recall@5, average chunk size, chunks per document) on 50
  TinyShakespeare documents, standing in for the top-10 NarrativeQA documents,
* latency.
"""

import itertools
import random
import time

import numpy as np
import pytest

from tests.adapters_0 import run_fixed_size_chunks, run_parent_document_retrieval, run_recursive_split
from tests.common import load_tinyshakespeare
from tests.phase_5.common import HashingEmbedder, make_queries, rank_by_cosine, shakespeare_speeches


def _reference_fixed(tokens, size, overlap):
    out = []
    for start in range(0, len(tokens), size - overlap):
        out.append(tokens[start : start + size])
        if start + size >= len(tokens):
            break
    return out


def _reference_parent(query, parents, embed_fn, split_fn, k):
    children = [(pid, c) for pid, text in parents.items() for c in split_fn(text)]
    order = rank_by_cosine(embed_fn([query])[0], embed_fn([c for _, c in children]))
    out = []
    for i in order:
        if children[i][0] not in out:
            out.append(children[i][0])
        if len(out) == k:
            break
    return out


def _lines(text):
    return [line for line in text.split("\n") if line.strip()]


# ============================================================================
# Fixed-size chunking
# ============================================================================


class TestFixedSizeChunks:
    @pytest.mark.parametrize(
        "n, size, overlap, expected",
        [
            (10, 4, 1, [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]),
            (11, 4, 1, [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9], [9, 10]]),
            (6, 3, 0, [[0, 1, 2], [3, 4, 5]]),
            (3, 5, 2, [[0, 1, 2]]),
            (0, 4, 1, []),
        ],
    )
    def test_hand_examples(self, n, size, overlap, expected):
        assert run_fixed_size_chunks(list(range(n)), size, overlap) == expected

    def test_matches_reference(self):
        rng = random.Random(0)
        for _ in range(200):
            n, size = rng.randint(0, 300), rng.randint(1, 64)
            overlap = rng.randint(0, size - 1)
            tokens = [f"t{i}" for i in range(n)]
            assert run_fixed_size_chunks(tokens, size, overlap) == _reference_fixed(tokens, size, overlap)

    def test_invariants_512_50(self):
        tokens = load_tinyshakespeare()[:200_000].split()
        chunks = run_fixed_size_chunks(tokens, 512, 50)
        assert all(len(c) <= 512 for c in chunks) and all(len(c) == 512 for c in chunks[:-1])
        assert chunks[0][0] == tokens[0] and chunks[-1][-1] == tokens[-1]
        for a, b in itertools.pairwise(chunks):
            assert a[-50:] == b[:50], "Consecutive chunks must share exactly `overlap` tokens"
        assert sum(len(c) for c in chunks) - 50 * (len(chunks) - 1) == len(tokens)


# ============================================================================
# Recursive character splitting
# ============================================================================


class TestRecursiveSplit:
    TEXT = "Para one is here.\n\nPara two is longer here.\n\nThree."

    @pytest.mark.parametrize(
        "chunk_size, expected",
        [
            (30, ["Para one is here.\n\n", "Para two is longer here.\n\n", "Three."]),
            (50, ["Para one is here.\n\nPara two is longer here.\n\n", "Three."]),
            (100, [TEXT]),
        ],
    )
    def test_paragraph_example(self, chunk_size, expected):
        assert run_recursive_split(self.TEXT, chunk_size) == expected

    def test_falls_back_to_sentences_then_words(self):
        text = "One. Two two. Three three three."
        # ". " pieces: "One. " (5), "Two two. " (9), "Three three three." (18 > 15 → split on " ")
        assert run_recursive_split(text, 15) == ["One. Two two. ", "Three three ", "three."]

    def test_falls_back_to_characters(self):
        assert run_recursive_split("abcdefghij", 4) == ["abcd", "efgh", "ij"]

    def test_custom_separators(self):
        assert run_recursive_split("a|b|c|d", 4, separators=("|", "")) == ["a|b|", "c|d"]

    def test_empty_text(self):
        assert run_recursive_split("", 100) == []

    @pytest.mark.parametrize("chunk_size", [50, 200, 1000])
    def test_lossless_and_bounded(self, chunk_size):
        text = load_tinyshakespeare()[:30_000]
        chunks = run_recursive_split(text, chunk_size)
        assert "".join(chunks) == text, "Chunks must concatenate back to the original text"
        assert all(0 < len(c) <= chunk_size for c in chunks)

    def test_respects_paragraphs_and_merges_greedily(self):
        paragraphs = [s for s in shakespeare_speeches(10) if len(s) < 380][:60]
        text = "\n\n".join(paragraphs)
        chunks = run_recursive_split(text, 400)
        assert "".join(chunks) == text
        assert all(c.endswith("\n\n") for c in chunks[:-1]), "Split at paragraph boundaries when paragraphs fit"
        for a, b in itertools.pairwise(chunks):
            assert len(a) + len(b) > 400, "Two adjacent chunks fit together: merge greedily"

    def test_respects_sentences_inside_long_paragraphs(self):
        rng = random.Random(0)
        vocab = ["the", "king", "and", "queen", "of", "england", "spoke", "to", "their", "loyal", "subjects", "war"]
        sentences = [" ".join(rng.choice(vocab) for _ in range(rng.randint(3, 12))).capitalize() for _ in range(80)]
        text = ". ".join(sentences) + "."
        chunks = run_recursive_split(text, 120)
        assert "".join(chunks) == text and all(len(c) <= 120 for c in chunks)
        assert all(c.endswith(". ") for c in chunks[:-1]), "Split between sentences when sentences fit"


# ============================================================================
# Parent-document retriever
# ============================================================================


class TestParentDocumentRetrieval:
    @pytest.fixture(scope="class")
    def parents(self):
        return {f"speech{i}": s for i, s in enumerate(shakespeare_speeches(40)[:40])}

    def test_matches_reference(self, parents):
        queries, _ = make_queries(list(parents.values()), 20, seed=3)
        for q in queries:
            expected = _reference_parent(q, parents, HashingEmbedder(512), _lines, 4)
            assert run_parent_document_retrieval(q, parents, HashingEmbedder(512), _lines, 4) == expected

    def test_returns_whole_unique_parents(self, parents):
        ids = list(parents)
        target = parents[ids[7]]
        query = _lines(target)[1]  # one line of speech 7
        out = run_parent_document_retrieval(query, parents, HashingEmbedder(512), _lines, 5)
        assert out[0] == ids[7], "The parent of the best-matching child comes first"
        assert len(out) == 5 == len(set(out)) and set(out) <= set(ids)

    def test_k_larger_than_number_of_parents(self):
        parents = {"a": "alpha line\nbeta line", "b": "gamma line\ndelta line"}
        out = run_parent_document_retrieval("beta", parents, HashingEmbedder(64), _lines, 10)
        assert out == ["a", "b"]


# ============================================================================
# Comparison table
# ============================================================================


class TestChunkingComparison:
    def test_comparison_table(self):
        text = load_tinyshakespeare()[:250_000]
        docs = [text[i : i + 5000] for i in range(0, 250_000, 5000)]
        queries, relevant = make_queries(docs, 100, seed=1)
        embed = HashingEmbedder(1024)

        def chunk_recall(chunks_per_doc):
            owners = [d for d, chunks in enumerate(chunks_per_doc) for _ in chunks]
            vecs = embed([c for chunks in chunks_per_doc for c in chunks])
            hits = []
            for q, rel in zip(embed(queries), relevant):
                hits.append(bool({owners[i] for i in rank_by_cosine(q, vecs)[:5]} & rel))
            return float(np.mean(hits))

        fixed = [[" ".join(c) for c in run_fixed_size_chunks(d.split(), 512, 50)] for d in docs]
        recursive = [run_recursive_split(d, 1000) for d in docs]
        parents = {str(i): d for i, d in enumerate(docs)}
        children = lambda d: run_recursive_split(d, 200)
        parent_hits = [
            bool({int(p) for p in run_parent_document_retrieval(q, parents, embed, children, 5)} & rel)
            for q, rel in zip(queries, relevant)
        ]
        rows = {
            "fixed (512 words, 50 overlap)": (chunk_recall(fixed), fixed, 0.45),
            "recursive (1000 chars)": (chunk_recall(recursive), recursive, 0.6),
            "parent-document (200-char children)": (float(np.mean(parent_hits)), [children(d) for d in docs], 0.9),
        }
        print("\n  strategy                               R@5    avg chunk (chars)  chunks/doc")
        for name, (recall, chunks, floor) in rows.items():
            sizes = [len(c) for cs in chunks for c in cs]
            print(f"  {name:<37} {recall:.3f}  {np.mean(sizes):>17.0f}  {len(sizes) / len(docs):>10.1f}")
            assert recall >= floor, f"{name}: Recall@5 = {recall:.2f}"
        # Large chunks dilute the match; small children match precisely and still return full context.
        recalls = [r for r, _, _ in rows.values()]
        assert recalls[2] > max(recalls[:2])


# ============================================================================
# Latency
# ============================================================================


class TestChunkingPerformance:
    def test_recursive_split_speed(self):
        text = load_tinyshakespeare()
        t0 = time.perf_counter()
        chunks = run_recursive_split(text, 1000)
        elapsed = time.perf_counter() - t0
        print(f"\nrecursive split of {len(text):,} chars: {elapsed:.2f}s, {len(chunks):,} chunks")
        assert "".join(chunks) == text
        assert elapsed < 3.0

    def test_fixed_size_speed(self):
        tokens = list(range(2_000_000))
        t0 = time.perf_counter()
        chunks = run_fixed_size_chunks(tokens, 512, 50)
        elapsed = time.perf_counter() - t0
        print(f"\nfixed-size chunking of 2M tokens: {elapsed * 1e3:.0f} ms, {len(chunks):,} chunks")
        assert elapsed < 1.0
