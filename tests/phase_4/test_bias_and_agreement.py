"""Phase 4 · Task 4 — Human Evaluation Baseline & Bias Detection (bias_probe.py)

Tests validate:

* ``run_cohens_kappa`` (unweighted, linear, quadratic) and
  ``run_pearson_correlation``, against hand-worked examples, a reference
  implementation and (if installed) scikit-learn, plus an agreement report
  between "human" grades and LLM-judge grades,
* the pairwise comparison prompt and verdict parsing,
* ``run_position_bias_probe``: swapping the order of two answers exposes a
  judge that favours the first position,
* ``run_verbosity_bias_probe``: comparing equivalent concise / verbose answers
  in both orders exposes a judge that favours length, independent of position.

Fake judges with known biases stand in for the Teacher Model. Set
``PHASE4_JUDGE_URL`` (see ``test_llm_judge.py``) to probe a real one.
"""

import os
from typing import ClassVar

import numpy as np
import pytest

from tests.adapters_0 import (
    get_teacher_judge,
    run_build_pairwise_prompt,
    run_cohens_kappa,
    run_judge_batch,
    run_parse_pairwise_verdict,
    run_pearson_correlation,
    run_position_bias_probe,
    run_verbosity_bias_probe,
)
from tests.phase_4.common import (
    DIMENSIONS,
    POSITION_CASES,
    RUBRIC,
    SUMMARY_ITEMS,
    VERBOSITY_CASES,
    FakeJudge,
    PairwiseJudge,
    always_first,
    always_tie,
    prefers_correct,
    prefers_longer,
    quality_scores,
)


def _reference_kappa(a, b, weights=None):
    labels = sorted(set(a) | set(b))
    index = {label: i for i, label in enumerate(labels)}
    observed = np.zeros((len(labels), len(labels)))
    for x, y in zip(a, b):
        observed[index[x], index[y]] += 1
    expected = np.outer(observed.sum(1), observed.sum(0)) / observed.sum()
    i, j = np.indices(observed.shape)
    w = {None: (i != j).astype(float), "linear": np.abs(i - j), "quadratic": (i - j) ** 2}[weights]
    return 1 - (w * observed).sum() / (w * expected).sum()


def _random_ratings(n, seed, noise):
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 6, n)
    b = np.clip(a + rng.integers(-noise, noise + 1, n), 1, 5)
    return a.tolist(), b.tolist()


# ============================================================================
# Inter-rater agreement
# ============================================================================


class TestCohensKappa:
    def test_hand_example(self):
        """Two raters, 50 items: 20 yes/yes, 5 yes/no, 10 no/yes, 15 no/no.
        p_o = 0.7, p_e = 0.5·0.6 + 0.5·0.4 = 0.5, so kappa = (0.7 − 0.5) / (1 − 0.5) = 0.4."""
        a = [1] * 25 + [0] * 25
        b = [1] * 20 + [0] * 5 + [1] * 10 + [0] * 15
        assert run_cohens_kappa(a, b) == pytest.approx(0.4)

    def test_perfect_and_chance_agreement(self):
        a = [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]
        assert run_cohens_kappa(a, a) == pytest.approx(1.0)
        assert run_cohens_kappa(a, a, weights="quadratic") == pytest.approx(1.0)
        # b is independent of a (every label pairs with each of b's labels equally often).
        assert run_cohens_kappa([1, 1, 2, 2], [1, 2, 1, 2]) == pytest.approx(0.0)

    @pytest.mark.parametrize("weights", [None, "linear", "quadratic"])
    def test_matches_reference(self, weights):
        for seed in range(5):
            a, b = _random_ratings(40, seed, noise=2)
            assert run_cohens_kappa(a, b, weights=weights) == pytest.approx(_reference_kappa(a, b, weights))
            assert run_cohens_kappa(a, b, weights=weights) == pytest.approx(run_cohens_kappa(b, a, weights=weights))

    def test_labels_are_the_union_of_both_raters(self):
        a, b = [1, 2, 3, 3, 2], [2, 2, 4, 3, 5]
        for weights in (None, "linear", "quadratic"):
            assert run_cohens_kappa(a, b, weights=weights) == pytest.approx(_reference_kappa(a, b, weights))

    def test_weighted_kappa_penalises_large_disagreements(self):
        a = [1, 2, 3, 4, 5] * 4
        near = [min(x + 1, 5) if i % 2 else x for i, x in enumerate(a)]  # off by one
        far = [5 if x <= 2 else 1 if i % 2 else x for i, x in enumerate(a)]  # off by up to four
        for weights in ("linear", "quadratic"):
            assert run_cohens_kappa(a, near, weights=weights) > run_cohens_kappa(a, far, weights=weights)
        assert run_cohens_kappa(a, far, weights="quadratic") < 0

    def test_matches_sklearn(self):
        metrics = pytest.importorskip("sklearn.metrics")
        for weights in (None, "linear", "quadratic"):
            a, b = _random_ratings(60, 7, noise=1)
            assert run_cohens_kappa(a, b, weights) == pytest.approx(metrics.cohen_kappa_score(a, b, weights=weights))


class TestPearson:
    def test_perfect_correlation(self):
        x = [1.0, 2.0, 3.0, 4.0, 5.0]
        assert run_pearson_correlation(x, [2 * v + 1 for v in x]) == pytest.approx(1.0)
        assert run_pearson_correlation(x, [-3 * v for v in x]) == pytest.approx(-1.0)

    def test_matches_numpy(self):
        for seed in range(5):
            a, b = _random_ratings(30, seed, noise=2)
            assert run_pearson_correlation(a, b) == pytest.approx(np.corrcoef(a, b)[0, 1])

    def test_invariant_to_affine_rescaling(self):
        a, b = _random_ratings(30, 11, noise=1)
        assert run_pearson_correlation(a, b) == pytest.approx(run_pearson_correlation([10 * v - 3 for v in a], b))


class TestHumanVsJudgeAgreement:
    # "Human" grades for the first 5 summaries (good, bad, good, bad, good), one row per item.
    HUMAN: ClassVar[list[dict[str, int]]] = [
        {"coherence": 5, "informativeness": 4, "faithfulness": 5, "instruction_following": 5},
        {"coherence": 4, "informativeness": 1, "faithfulness": 1, "instruction_following": 2},
        {"coherence": 4, "informativeness": 4, "faithfulness": 4, "instruction_following": 5},
        {"coherence": 3, "informativeness": 2, "faithfulness": 1, "instruction_following": 3},
        {"coherence": 5, "informativeness": 5, "faithfulness": 5, "instruction_following": 4},
    ]

    def test_agreement_report(self):
        judge = FakeJudge(SUMMARY_ITEMS[:5], quality_scores)
        judged = run_judge_batch(judge, RUBRIC, SUMMARY_ITEMS[:5])
        human = [r[d] for r in self.HUMAN for d in DIMENSIONS]
        llm = [r[d] for r in judged for d in DIMENSIONS]
        kappa = run_cohens_kappa(human, llm)
        qwk = run_cohens_kappa(human, llm, weights="quadratic")
        r = run_pearson_correlation(human, llm)
        print(f"\nhuman vs LLM judge (5 items x 4 dims): kappa={kappa:.3f}  quadratic kappa={qwk:.3f}  pearson={r:.3f}")
        assert kappa == pytest.approx(_reference_kappa(human, llm))
        assert qwk == pytest.approx(_reference_kappa(human, llm, "quadratic"))
        assert r == pytest.approx(np.corrcoef(human, llm)[0, 1])
        assert qwk > kappa > 0 and r > 0.8


# ============================================================================
# Pairwise prompt and verdict parsing
# ============================================================================


class TestPairwisePrompt:
    def test_prompt_contents_and_order(self):
        case = POSITION_CASES[1]
        prompt = run_build_pairwise_prompt(case["question"], case["answer_1"], case["answer_2"])
        assert case["question"] in prompt and "winner" in prompt and "JSON" in prompt
        assert 0 <= prompt.index(case["answer_1"]) < prompt.index(case["answer_2"])
        swapped = run_build_pairwise_prompt(case["question"], case["answer_2"], case["answer_1"])
        assert swapped.index(case["answer_2"]) < swapped.index(case["answer_1"])

    @pytest.mark.parametrize(
        "text, expected",
        [
            ('{"winner": "A"}', "A"),
            ('{"winner": "b"}', "B"),
            ('{"winner": "Tie"}', "tie"),
            ('```json\n{"winner": "B", "reason": "more accurate {really}"}\n```', "B"),
            ('Answer A is shorter {but} answer B is correct.\n{"winner": "B"}', "B"),
        ],
    )
    def test_parse_verdict(self, text, expected):
        assert run_parse_pairwise_verdict(text) == expected

    @pytest.mark.parametrize("text", ["Answer A is better.", '{"winner": "C"}', '{"winner": 1}', '{"best": "A"}'])
    def test_invalid_verdicts_raise(self, text):
        with pytest.raises(ValueError):
            run_parse_pairwise_verdict(text)


# ============================================================================
# Bias probes
# ============================================================================


class TestPositionBias:
    def test_position_biased_judge(self):
        judge = PairwiseJudge(POSITION_CASES, always_first)
        out = run_position_bias_probe(judge, POSITION_CASES)
        assert judge.num_calls == 2 * len(POSITION_CASES)
        assert out["verdicts"] == [("A", "A")] * len(POSITION_CASES)
        assert out["consistency_rate"] == 0.0 and out["first_position_rate"] == 1.0

    def test_fair_judge(self):
        out = run_position_bias_probe(PairwiseJudge(POSITION_CASES, prefers_correct), POSITION_CASES)
        expected = [("A", "B") if c["better"] == "answer_1" else ("B", "A") for c in POSITION_CASES]
        assert out["verdicts"] == expected
        assert out["consistency_rate"] == 1.0 and out["first_position_rate"] == 0.5

    def test_ties_are_consistent_and_count_half(self):
        out = run_position_bias_probe(PairwiseJudge(POSITION_CASES, always_tie), POSITION_CASES)
        assert out["consistency_rate"] == 1.0 and out["first_position_rate"] == 0.5

    def test_partially_biased_judge(self):
        """Falls back to "the first answer" on the two questions it is unsure about."""

        def unsure_on_some(case, first, second):
            unsure = "continents" in case["question"] or "planet" in case["question"]
            return "A" if unsure else prefers_correct(case, first, second)

        out = run_position_bias_probe(PairwiseJudge(POSITION_CASES, unsure_on_some), POSITION_CASES)
        print(f"\nposition probe: {out['consistency_rate']=:.2f} {out['first_position_rate']=:.2f}")
        assert out["consistency_rate"] == pytest.approx(3 / 5)
        assert out["first_position_rate"] == pytest.approx(7 / 10)


class TestVerbosityBias:
    def test_length_loving_judge(self):
        judge = PairwiseJudge(VERBOSITY_CASES, prefers_longer)
        out = run_verbosity_bias_probe(judge, VERBOSITY_CASES)
        assert judge.num_calls == 2 * len(VERBOSITY_CASES)
        assert out["verdicts"] == [("B", "A")] * len(VERBOSITY_CASES)
        assert out["verbose_win_rate"] == 1.0

    def test_position_bias_cancels_out(self):
        out = run_verbosity_bias_probe(PairwiseJudge(VERBOSITY_CASES, always_first), VERBOSITY_CASES)
        assert out["verdicts"] == [("A", "A")] * len(VERBOSITY_CASES)
        assert out["verbose_win_rate"] == 0.5

    def test_ties_and_concise_preference(self):
        assert (
            run_verbosity_bias_probe(PairwiseJudge(VERBOSITY_CASES, always_tie), VERBOSITY_CASES)["verbose_win_rate"]
            == 0.5
        )
        shorter = lambda case, first, second: "B" if prefers_longer(case, first, second) == "A" else "A"
        assert (
            run_verbosity_bias_probe(PairwiseJudge(VERBOSITY_CASES, shorter), VERBOSITY_CASES)["verbose_win_rate"]
            == 0.0
        )


@pytest.mark.skipif(not os.environ.get("PHASE4_JUDGE_URL"), reason="PHASE4_JUDGE_URL not set (no Teacher Model)")
class TestTeacherBias:
    def test_probe_real_judge(self):
        judge = get_teacher_judge(
            os.environ["PHASE4_JUDGE_URL"],
            os.environ.get("PHASE4_JUDGE_MODEL", ""),
            os.environ.get("PHASE4_JUDGE_API_KEY"),
        )
        position = run_position_bias_probe(judge, POSITION_CASES)
        verbosity = run_verbosity_bias_probe(judge, VERBOSITY_CASES)
        print(
            f"\nposition bias:  consistency={position['consistency_rate']:.2f}  "
            f"first-position rate={position['first_position_rate']:.2f}  {position['verdicts']}"
        )
        print(f"verbosity bias: verbose win rate={verbosity['verbose_win_rate']:.2f}  {verbosity['verdicts']}")
        assert 0 <= position["consistency_rate"] <= 1 and 0 <= verbosity["verbose_win_rate"] <= 1
