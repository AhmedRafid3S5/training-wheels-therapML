"""Phase 5 · Part 2 · Task 6 — Query Transformation (HyDE and Query Decomposition)

Tests validate:

* ``run_hyde_retrieve``: the LLM is asked for hypothetical answers, the
  *answers* (not the query) are embedded and averaged, and the search uses that
  vector. On a small encyclopedia, HyDE finds a document that the raw query
  misses because they share no words,
* ``run_decompose_query``: sub-query parsing (numbered / bulleted lists, empty
  replies),
* ``run_decomposed_retrieve``: one retrieval per sub-query, fused with RRF,
* a comparison of original query vs. HyDE vs. decomposition on multi-hop
  questions.

Scripted fake LLMs make the tests deterministic.
"""

import numpy as np
import pytest

from tests.adapters_0 import run_decompose_query, run_decomposed_retrieve, run_hyde_retrieve
from tests.phase_5.common import FACT_DOCS, HashingEmbedder, ScriptedLLM, cosine_matrix, rank_by_cosine

IDS = list(FACT_DOCS)


class DenseIndex:
    """Brute-force cosine search over FACT_DOCS with a hashing embedder."""

    def __init__(self, dim=512):
        self.embed = HashingEmbedder(dim)
        self.doc_vecs = self.embed(list(FACT_DOCS.values()))
        self.searched: list[np.ndarray] = []

    def search(self, vector, k):
        self.searched.append(np.asarray(vector, dtype=np.float64))
        return [IDS[i] for i in rank_by_cosine(np.asarray(vector), self.doc_vecs)[:k]]

    def retrieve(self, text, k=5):
        return self.search(self.embed([text])[0], k)


def _reference_rrf_top(rankings, k, rrf_k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (rrf_k + rank)
    return sorted(scores, key=lambda d: -scores[d])[:k]


# ============================================================================
# HyDE
# ============================================================================

ANTIBIOTIC_QUERY = "Which scientist found the earliest antibiotic?"
HYPOTHETICAL = [
    "The earliest antibiotic, penicillin, was discovered by Alexander Fleming in 1928 when mould killed bacteria.",
    "Alexander Fleming discovered penicillin after a mould killed the bacteria in a culture dish.",
    "Penicillin was discovered in 1928 by the scientist Alexander Fleming.",
]


class TestHyDE:
    def test_embeds_and_averages_hypothetical_documents(self):
        index, llm = DenseIndex(), ScriptedLLM(HYPOTHETICAL)
        out = run_hyde_retrieve(ANTIBIOTIC_QUERY, llm, index.embed, index.search, k=3, num_hypotheses=3)
        assert len(llm.prompts) == 3 and all(ANTIBIOTIC_QUERY in p for p in llm.prompts)
        assert len(index.searched) == 1, "Search once, with the averaged vector"
        expected = index.embed(HYPOTHETICAL).mean(axis=0)
        cos = cosine_matrix(index.searched[0][None], expected[None].astype(np.float64))[0, 0]
        assert cos == pytest.approx(1.0, abs=1e-6), "Search with the mean embedding of the hypothetical documents"
        assert not any(ANTIBIOTIC_QUERY in call for call in index.embed.calls[1:]), "Embed the answers, not the query"
        assert out == index.search(expected, 3)

    def test_finds_what_the_raw_query_misses(self):
        index = DenseIndex()
        plain = index.retrieve(ANTIBIOTIC_QUERY, k=3)
        hyde = run_hyde_retrieve(ANTIBIOTIC_QUERY, ScriptedLLM(HYPOTHETICAL[:1]), index.embed, index.search, k=3)
        print(f"\nraw query top-3: {plain}\nHyDE top-3:      {hyde}")
        assert "penicillin" not in plain
        assert hyde[0] == "penicillin"


# ============================================================================
# Query decomposition
# ============================================================================


class TestDecomposeQuery:
    def test_parses_list_formats(self):
        llm = ScriptedLLM(
            [
                "1. Who discovered penicillin?\n2) When was the Eiffel Tower completed?\n\n- What is DNA?\n  * Where is Everest?  \n"
            ]
        )
        query = "Was penicillin discovered before the Eiffel Tower was completed?"
        assert run_decompose_query(query, llm) == [
            "Who discovered penicillin?",
            "When was the Eiffel Tower completed?",
            "What is DNA?",
            "Where is Everest?",
        ]
        assert query in llm.prompts[0]

    @pytest.mark.parametrize("reply", ["", "   \n\n  "])
    def test_empty_reply_falls_back_to_the_query(self, reply):
        assert run_decompose_query("What is BM25?", ScriptedLLM([reply])) == ["What is BM25?"]


class TestDecomposedRetrieve:
    def test_fuses_sub_query_results_with_rrf(self):
        rankings = {
            "sub a": ["d1", "d2", "d3"],
            "sub b": ["d4", "d2", "d5"],
            "sub c": ["d6", "d4", "d1", "d7"],
        }
        calls = []

        def retrieve_fn(q):
            calls.append(q)
            return rankings[q]

        out = run_decomposed_retrieve("complex question", ScriptedLLM(["sub a\nsub b\nsub c"]), retrieve_fn, k=4)
        assert sorted(calls) == ["sub a", "sub b", "sub c"], "Retrieve once per sub-query"
        assert out == _reference_rrf_top(list(rankings.values()), 4)
        assert out[:2] == ["d4", "d1"]

    def test_rrf_constant(self):
        """A small constant rewards top ranks; a large one rewards appearing high in both lists."""
        rankings = {"x": ["d", "f", "c", "a"], "y": ["a", "f", "d", "c"]}
        llm = ScriptedLLM(["x\ny"])
        assert run_decomposed_retrieve("q", llm, rankings.__getitem__, k=3, rrf_k=1) == ["d", "a", "f"]
        assert run_decomposed_retrieve("q", llm, rankings.__getitem__, k=3, rrf_k=60) == ["d", "f", "a"]


# ============================================================================
# Comparison on multi-hop questions
# ============================================================================

MULTI_HOP = [
    (
        "Who found the earliest antibiotic, and what did the physicist famous for E=mc2 put forward?",
        "1. Who discovered penicillin?\n2. What did Albert Einstein publish?",
        "The earliest antibiotic, penicillin, was discovered by Alexander Fleming. Albert Einstein published relativity.",
        {"penicillin", "relativity"},
    ),
    (
        "Which arrived sooner: the language from Guido van Rossum, or the patent of Graham Bell?",
        "1. When was Python first released?\n2. When was the telephone patent granted to Alexander Graham Bell?",
        "Python was first released in 1991, while Alexander Graham Bell was granted the telephone patent in 1876.",
        {"python", "telephone"},
    ),
    (
        "How tall is the summit in the Himalayas, and which pair worked out the helix shape?",
        "- How high is Mount Everest above sea level?\n- Who described the double helix structure of DNA?",
        "Mount Everest is 8849 metres high, and Watson and Crick described the double helix of DNA.",
        {"everest", "dna"},
    ),
]


class TestQueryTransformationComparison:
    def test_comparison_table(self):
        index, k = DenseIndex(), 2
        recall = {"original": [], "HyDE": [], "decomposition": []}
        for query, sub_queries, hypothetical, relevant in MULTI_HOP:
            results = {
                "original": index.retrieve(query, k),
                "HyDE": run_hyde_retrieve(query, ScriptedLLM([hypothetical]), index.embed, index.search, k),
                # Each sub-query contributes its own top-2, then RRF merges them.
                "decomposition": run_decomposed_retrieve(
                    query, ScriptedLLM([sub_queries]), lambda q: index.retrieve(q, 2), k
                ),
            }
            for name, got in results.items():
                recall[name].append(len(set(got) & relevant) / len(relevant))
        print(f"\n  multi-hop Recall@{k}: " + "  ".join(f"{name}={np.mean(r):.2f}" for name, r in recall.items()))
        assert np.mean(recall["decomposition"]) == 1.0
        assert np.mean(recall["decomposition"]) > np.mean(recall["original"])
