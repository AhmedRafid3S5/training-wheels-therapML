"""Phase 5 · Part 2 · Task 7 — Context Window Engineering

Tests validate:

* ``run_build_context``: naive stuffing vs. relevance-ordered contexts (most
  relevant first / last), with stable ordering of ties,
* ``run_context_budget``: the context budget manager keeps the most relevant
  chunks whole, truncates the first one that does not fit, and never exceeds
  the token budget,
* a "Lost in the Middle" experiment: a reader that only pays attention to the
  start and end of its context gives unfaithful answers with naive stuffing,
  and faithful ones when the most relevant chunk is placed first or last
  (answer faithfulness measured with ``run_faithfulness``),
* latency.
"""

import random
import time
from typing import ClassVar

import numpy as np
import pytest

from tests.adapters_0 import run_build_context, run_context_budget, run_faithfulness


def _encode(text):
    return list(text.encode("utf-8"))


def _decode(ids):
    return bytes(ids).decode("utf-8", errors="ignore")


def _reference_budget(chunks, scores, budget):
    order = sorted(range(len(chunks)), key=lambda i: -scores[i])
    out, remaining = [], budget
    for i in order:
        ids = _encode(chunks[i])
        if len(ids) <= remaining:
            out.append(chunks[i])
            remaining -= len(ids)
        else:
            if remaining > 0:
                out.append(_decode(ids[:remaining]))
            break
    return out


# ============================================================================
# Context construction strategies
# ============================================================================


class TestBuildContext:
    CHUNKS: ClassVar[list[str]] = ["c0", "c1", "c2", "c3"]
    SCORES: ClassVar[list[float]] = [0.2, 0.9, 0.5, 0.9]

    def test_naive_keeps_retrieval_order(self):
        assert run_build_context(self.CHUNKS, self.SCORES, "naive") == "c0\n\nc1\n\nc2\n\nc3"

    def test_relevance_first(self):
        assert run_build_context(self.CHUNKS, self.SCORES, "relevance_first") == "c1\n\nc3\n\nc2\n\nc0"

    def test_relevance_last(self):
        # Ascending, and the tie between c1 and c3 keeps the given order.
        assert run_build_context(self.CHUNKS, self.SCORES, "relevance_last") == "c0\n\nc2\n\nc1\n\nc3"

    def test_custom_separator_and_single_chunk(self):
        assert run_build_context(self.CHUNKS, self.SCORES, "relevance_first", separator=" | ") == "c1 | c3 | c2 | c0"
        assert run_build_context(["only"], [1.0], "relevance_last") == "only"


# ============================================================================
# Context budget manager
# ============================================================================


class TestContextBudget:
    CHUNKS: ClassVar[list[str]] = ["aaaa", "bbbbbb", "cc"]
    SCORES: ClassVar[list[float]] = [0.5, 0.9, 0.1]

    @pytest.mark.parametrize(
        "budget, expected",
        [
            (12, ["bbbbbb", "aaaa", "cc"]),  # everything fits
            (11, ["bbbbbb", "aaaa", "c"]),
            (9, ["bbbbbb", "aaa"]),  # "aaaa" does not fit: truncate it and stop
            (6, ["bbbbbb"]),  # budget used up exactly
            (3, ["bbb"]),
            (0, []),
        ],
    )
    def test_hand_examples(self, budget, expected):
        assert run_context_budget(self.CHUNKS, self.SCORES, budget, _encode, _decode) == expected

    def test_stops_at_the_first_chunk_that_does_not_fit(self):
        """A smaller, less relevant chunk is not squeezed in after a truncation."""
        out = run_context_budget(["x" * 50, "y" * 10, "z" * 5], [0.9, 0.8, 0.7], 55, _encode, _decode)
        assert out == ["x" * 50, "y" * 5]

    def test_matches_reference_and_respects_budget(self):
        rng = random.Random(0)
        for _ in range(100):
            n = rng.randint(1, 12)
            chunks = ["".join(rng.choice("abcdefgh ") for _ in range(rng.randint(1, 80))) for _ in range(n)]
            scores = [rng.choice([0.1, 0.3, 0.5, 0.7, 0.9]) for _ in range(n)]  # with ties
            budget = rng.randint(0, 400)
            out = run_context_budget(chunks, scores, budget, _encode, _decode)
            assert out == _reference_budget(chunks, scores, budget)
            used = sum(len(_encode(c)) for c in out)
            assert used <= budget
            if sum(len(_encode(c)) for c in chunks) >= budget:
                assert used == budget, "Fill the budget when there is enough text"


# ============================================================================
# Lost in the Middle
# ============================================================================

FACT = "The vault code is {code}."
DISTRACTORS = [
    "The vault has reinforced steel doors.",
    "The bank opened its first branch in 1902.",
    "Guards patrol the vault every two hours.",
    "The lobby was renovated last spring.",
    "Visitors must sign in at the front desk.",
    "The vault is located in the basement.",
]


def edge_reader(context: str, separator: str = "\n\n") -> str:
    """A reader with a "lost in the middle" problem: it only attends to the
    first and the last chunk of its context, and makes up an answer otherwise."""
    chunks = context.split(separator)
    for chunk in (chunks[0], chunks[-1]):
        if "vault code is" in chunk:
            return chunk
    return "The vault code is 0000."


def _sentences(text):
    return [s.strip() + "." for s in text.split(".") if s.strip()]


def _supported(claim, context):
    return claim in context


class TestLostInTheMiddle:
    def test_relevance_ordering_fixes_unfaithful_answers(self):
        rng = random.Random(0)
        faithfulness = {"naive": [], "relevance_first": [], "relevance_last": []}
        for case in range(10):
            code = rng.randint(1000, 9999)
            chunks = rng.sample(DISTRACTORS, 6)
            gold = rng.randint(2, 4)  # somewhere in the middle of the retrieval order
            chunks.insert(gold, FACT.format(code=code))
            scores = [round(rng.uniform(0.1, 0.8), 3) for _ in chunks]
            scores[gold] = 0.95  # the retriever knows it is the most relevant one
            for strategy, values in faithfulness.items():
                answer = edge_reader(run_build_context(chunks, scores, strategy))
                values.append(run_faithfulness(answer, chunks, _sentences, _supported))
        print("\n  strategy           answer faithfulness")
        for strategy, values in faithfulness.items():
            print(f"  {strategy:<18} {np.mean(values):.2f}")
        assert np.mean(faithfulness["naive"]) == 0.0
        assert np.mean(faithfulness["relevance_first"]) == 1.0
        assert np.mean(faithfulness["relevance_last"]) == 1.0


# ============================================================================
# Latency
# ============================================================================


class TestContextPerformance:
    def test_budget_speed(self):
        rng = random.Random(1)
        chunks = ["".join(rng.choice("abcdefgh ") for _ in range(500)) for _ in range(2000)]
        scores = [rng.random() for _ in chunks]
        t0 = time.perf_counter()
        out = run_context_budget(chunks, scores, 200_000, _encode, _decode)
        elapsed = time.perf_counter() - t0
        print(f"\nbudget manager over 2000 chunks: {elapsed * 1e3:.1f} ms")
        assert sum(map(len, out)) == 200_000
        assert elapsed < 1.0
