"""Phase 5 · Part 2 · Task 9 — RAG Evaluation (Ragas-style metrics)

Tests validate the four Ragas metrics, with the LLM-backed steps (claim
extraction, claim verification, question generation) passed in as fakes:

* ``run_context_precision``: rank-aware precision of the retrieved contexts,
* ``run_context_recall``: how many relevant contexts were retrieved,
* ``run_faithfulness``: fraction of the answer's claims supported by the
  retrieved context,
* ``run_answer_relevancy``: mean cosine similarity between the question and
  questions generated back from the answer.

The full pipeline is scored with these metrics in ``test_rag_pipeline.py``.
Running the Ragas / DeepEval frameworks themselves on your pipeline is a
written deliverable.
"""

import math
import random
from typing import ClassVar

import numpy as np
import pytest

from tests.adapters_0 import run_answer_relevancy, run_context_precision, run_context_recall, run_faithfulness
from tests.phase_5.common import HashingEmbedder, cosine_matrix


def _reference_context_precision(retrieved, relevant):
    hits, total = 0, 0.0
    for k, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            hits += 1
            total += hits / k
    return total / hits if hits else 0.0


class TestContextPrecision:
    @pytest.mark.parametrize(
        "retrieved, relevant, expected",
        [
            (["r1", "n1", "r2"], {"r1", "r2"}, (1 / 1 + 2 / 3) / 2),
            (["n1", "r1"], {"r1"}, 1 / 2),
            (["r1", "r2", "n1"], {"r1", "r2"}, 1.0),
            (["n1", "n2"], {"r1"}, 0.0),
            ([], {"r1"}, 0.0),
        ],
    )
    def test_hand_examples(self, retrieved, relevant, expected):
        assert run_context_precision(retrieved, relevant) == pytest.approx(expected)

    def test_rewards_relevant_items_ranked_higher(self):
        assert run_context_precision(["r", "n", "n"], {"r"}) > run_context_precision(["n", "n", "r"], {"r"})

    def test_matches_reference(self):
        rng = random.Random(0)
        for _ in range(100):
            retrieved = rng.sample(range(30), rng.randint(0, 10))
            relevant = set(rng.sample(range(30), rng.randint(1, 6)))
            assert run_context_precision(retrieved, relevant) == pytest.approx(
                _reference_context_precision(retrieved, relevant)
            )


class TestContextRecall:
    def test_hand_examples(self):
        assert run_context_recall(["a", "b", "x"], {"a", "b", "c", "d"}) == pytest.approx(0.5)
        assert run_context_recall(["x"], {"a"}) == 0.0
        assert run_context_recall(["b", "a"], {"a", "b"}) == 1.0


class TestFaithfulness:
    CONTEXTS: ClassVar[list[str]] = [
        "Penicillin was discovered by Alexander Fleming in 1928.",
        "It was mass produced in the 1940s.",
    ]

    @staticmethod
    def _claims(answer):
        return [c.strip() for c in answer.split(";") if c.strip()]

    def test_fraction_of_supported_claims(self):
        seen = []

        def is_supported(claim, context):
            seen.append(context)
            return claim.lower() in context.lower()

        answer = "discovered by Alexander Fleming; in 1928; by Marie Curie; in 1950"
        assert run_faithfulness(answer, self.CONTEXTS, self._claims, is_supported) == pytest.approx(0.5)
        assert len(seen) == 4 and all(c == "\n\n".join(self.CONTEXTS) for c in seen), (
            "Check each claim against all contexts joined with a blank line"
        )

    def test_fully_faithful_and_hallucinated(self):
        supported = lambda claim, context: claim in context
        assert run_faithfulness("Alexander Fleming; 1928; 1940s", self.CONTEXTS, self._claims, supported) == 1.0
        assert run_faithfulness("Marie Curie; 1950", self.CONTEXTS, self._claims, supported) == 0.0

    def test_no_claims_is_nan(self):
        assert math.isnan(run_faithfulness("", self.CONTEXTS, self._claims, lambda c, ctx: True))


class TestAnswerRelevancy:
    def test_mean_cosine_with_generated_questions(self):
        embed = HashingEmbedder(256)
        generated = ["Who discovered penicillin?", "When was penicillin discovered?", "What did Fleming find in 1928?"]
        calls = []

        def generate_questions(answer, n):
            calls.append((answer, n))
            return generated[:n]

        question = "Who discovered penicillin and when?"
        answer = "Alexander Fleming discovered penicillin in 1928."
        out = run_answer_relevancy(question, answer, generate_questions, embed, n=3)
        expected = cosine_matrix(embed([question]).astype(np.float64), embed(generated).astype(np.float64)).mean()
        assert calls == [(answer, 3)]
        assert out == pytest.approx(expected, abs=1e-6)

    def test_relevant_answer_scores_higher(self):
        embed = HashingEmbedder(256)
        question = "Who discovered penicillin?"
        on_topic = lambda answer, n: ["Who discovered penicillin?", "Which scientist discovered penicillin?"][:n]
        off_topic = lambda answer, n: ["What is the tallest mountain?", "Where is the Great Barrier Reef?"][:n]
        good = run_answer_relevancy(question, "Fleming discovered penicillin.", on_topic, embed, n=2)
        bad = run_answer_relevancy(question, "Everest is tall.", off_topic, embed, n=2)
        assert good > 0.7 > bad
