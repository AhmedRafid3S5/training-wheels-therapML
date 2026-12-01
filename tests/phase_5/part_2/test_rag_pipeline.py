"""Phase 5 · Part 2 · Tasks 4–9 — The Full RAG Pipeline (rag_pipeline.py)

Tests validate ``get_rag_pipeline`` end to end, with a fake "semantic"
embedding model, a fake LLM and an optional fake cross-encoder:

* retrieval is hybrid: exact product-code queries (BM25's strength) and
  synonym queries (the dense model's strength) are both answered, documents
  are embedded once, and the cross-encoder re-ranks the RRF candidates,
* answering: the prompt holds the question and every selected context, the
  contexts are the retrieved documents in order, and they fit the token budget,
* **failure modes:** a query with no relevant document makes the pipeline
  abstain without calling the LLM; a multi-hop query retrieves both
  documents; an adversarial query retrieves a confident but unhelpful document,
  and a faithfulness check flags the made-up answer,
* an evaluation report for the best configuration (context precision / recall,
  faithfulness, answer relevancy).
"""

import numpy as np
import pytest

from tests.adapters_0 import (
    get_rag_pipeline,
    run_answer_relevancy,
    run_context_precision,
    run_context_recall,
    run_faithfulness,
)
from tests.phase_5.common import ConceptEmbedder, ScriptedLLM, hybrid_corpus

MIN_RELEVANCE = 0.3


def _encode(text):
    return list(text.encode("utf-8"))


def _decode(ids):
    return bytes(ids).decode("utf-8", errors="ignore")


def _pipeline(llm=None, embed=None, **kw):
    docs, _, _ = hybrid_corpus()
    kw.setdefault("context_budget", 1000)
    kw.setdefault("min_relevance", MIN_RELEVANCE)
    return get_rag_pipeline(
        docs, embed or ConceptEmbedder(), llm or ScriptedLLM(["ANSWER"]), encode=_encode, decode=_decode, **kw
    )


def _all_queries():
    _, keyword, semantic = hybrid_corpus()
    return keyword + semantic


def _copy_llm(prompt):
    """Answers with the first document of the context that it finds in the prompt."""
    docs, _, _ = hybrid_corpus()
    found = sorted((prompt.find(text), text) for text in docs.values() if text in prompt)
    return found[0][1] if found else "I could not find anything."


# ============================================================================
# Retrieval
# ============================================================================


class TestPipelineRetrieval:
    def test_hybrid_retrieval_answers_both_query_types(self):
        pipeline = _pipeline()
        for query, doc in _all_queries():
            got = pipeline.retrieve(query)
            assert len(got) == 5 and len(set(got)) == 5
            assert got[0] == doc, f"{query!r}: expected {doc} first, got {got}"

    def test_documents_are_embedded_once(self):
        embed = ConceptEmbedder()
        pipeline = _pipeline(embed=embed)
        n_before = sum(len(c) for c in embed.calls)
        assert n_before >= 48
        for query, _ in _all_queries():
            pipeline.retrieve(query)
        n_after = sum(len(c) for c in embed.calls)
        assert n_after - n_before <= len(_all_queries()), "Only the query should be embedded at search time"

    def test_top_n(self):
        assert len(_pipeline(top_n=3).retrieve(_all_queries()[0][0])) == 3

    def test_cross_encoder_reranks_the_candidates(self):
        docs, _, _ = hybrid_corpus()
        by_text = {text: doc_id for doc_id, text in docs.items()}
        calls = []

        def score_fn(pairs):
            calls.append(pairs)
            return [float(len(text)) + (0.5 if "kid" in text else 0.0) for _, text in pairs]

        pipeline = _pipeline(score_fn=score_fn, num_candidates=10)
        for query, relevant in _all_queries()[:6]:
            calls.clear()
            got = pipeline.retrieve(query)
            assert len(calls) == 1, "Re-rank all candidates in one call"
            pairs = calls[0]
            assert len(pairs) == 10 and all(q == query for q, _ in pairs)
            candidates = [by_text[text] for _, text in pairs]
            assert relevant in candidates
            scores = score_fn(pairs)
            expected = [candidates[i] for i in sorted(range(10), key=lambda i: -scores[i])[:5]]
            assert got == expected


# ============================================================================
# Answering
# ============================================================================


class TestPipelineAnswer:
    def test_prompt_contains_question_and_contexts(self):
        docs, _, _ = hybrid_corpus()
        llm = ScriptedLLM(["The answer."])
        pipeline = _pipeline(llm)
        query, relevant = _all_queries()[3]
        out = pipeline.answer(query)
        assert out["answer"] == "The answer." and out["abstained"] is False
        assert len(llm.prompts) == 1
        prompt = llm.prompts[0]
        assert query in prompt
        assert out["doc_ids"] == pipeline.retrieve(query)[: len(out["contexts"])]
        assert out["doc_ids"][0] == relevant
        for doc_id, context in zip(out["doc_ids"], out["contexts"]):
            assert context == docs[doc_id] and context in prompt

    def test_contexts_fit_the_budget(self):
        docs, _, _ = hybrid_corpus()
        for budget in (40, 100, 150):
            out = _pipeline(context_budget=budget).answer(_all_queries()[0][0])
            used = sum(len(_encode(c)) for c in out["contexts"])
            assert used == budget, f"budget {budget}: used {used} bytes"
            *whole, last = out["contexts"]
            assert all(c == docs[d] for c, d in zip(whole, out["doc_ids"]))
            assert docs[out["doc_ids"][-1]].startswith(last)


# ============================================================================
# Failure modes (Task 8)
# ============================================================================


class TestFailureModes:
    def test_no_relevant_document_abstains(self):
        llm = ScriptedLLM(["should not be called"])
        out = _pipeline(llm).answer("weather forecast tomorrow")
        assert out["abstained"] is True and out["doc_ids"] == [] and out["contexts"] == []
        assert llm.prompts == [], "Do not call the LLM when nothing relevant was retrieved"

    def test_keyword_and_semantic_queries_do_not_abstain(self):
        """The keyword query has a low dense similarity, but BM25 matches it."""
        pipeline = _pipeline()
        for query, _ in _all_queries()[::4]:
            assert pipeline.answer(query)["abstained"] is False

    def test_failure_mode_report(self):
        _, keyword, _ = hybrid_corpus()
        pipeline = _pipeline()
        (kw_query_a, doc_a), (kw_query_b, doc_b) = keyword[0], keyword[1]
        multi_hop = f"{kw_query_a.split()[-1]} or {kw_query_b.split()[-1]}"  # e.g. "zx106 or zx108"
        multi = pipeline.retrieve(multi_hop)

        no_doc = pipeline.answer("quantum chromodynamics lecture notes")

        # Looks like corpus content (a real product code) but asks something the corpus cannot answer.
        adversarial_query = f"Was {kw_query_a.split()[-1]} recalled by its manufacturer?"
        hallucinating = ScriptedLLM([f"Yes, {kw_query_a.split()[-1]} was recalled in 2019."])
        adversarial = _pipeline(hallucinating).answer(adversarial_query)
        claims = lambda answer: [answer]
        faithfulness = run_faithfulness(adversarial["answer"], adversarial["contexts"], claims, lambda c, ctx: c in ctx)

        print("\n  failure mode            outcome")
        print(f"  multi-hop               top-5 = {multi}")
        print(f"  no relevant document    abstained = {no_doc['abstained']}")
        print(
            f"  adversarial             retrieved {adversarial['doc_ids'][:1]}, answer faithfulness = {faithfulness:.1f}"
        )
        assert {doc_a, doc_b} <= set(multi[:2])
        assert no_doc["abstained"]
        assert adversarial["doc_ids"][0] == doc_a and faithfulness == 0.0


# ============================================================================
# Evaluation report (Task 9)
# ============================================================================


class TestPipelineEvaluation:
    def test_evaluation_report(self):
        embed = ConceptEmbedder()
        pipeline = _pipeline(ScriptedLLM(reply_fn=_copy_llm), embed=embed, top_n=3)
        rows = []
        for query, relevant in _all_queries():
            out = pipeline.answer(query)
            sentences = lambda text: [s.strip() for s in text.split(".") if s.strip()]
            rows.append(
                {
                    "context_precision": run_context_precision(out["doc_ids"], {relevant}),
                    "context_recall": run_context_recall(out["doc_ids"], {relevant}),
                    "faithfulness": run_faithfulness(
                        out["answer"], out["contexts"], sentences, lambda c, ctx: c in ctx
                    ),
                    "answer_relevancy": run_answer_relevancy(query, out["answer"], lambda a, n: [a] * n, embed, n=2),
                }
            )
        print("\n  metric              mean")
        means = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        for name, value in means.items():
            print(f"  {name:<19} {value:.3f}")
        assert means["context_precision"] == pytest.approx(1.0)
        assert means["context_recall"] == pytest.approx(1.0)
        assert means["faithfulness"] == pytest.approx(1.0)
        assert 0 < means["answer_relevancy"] <= 1
