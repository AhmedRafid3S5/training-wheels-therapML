"""Phase 4 · Tasks 3 & 5 — LLM-as-a-Judge (judge_suite.py) and Cost & Latency

Tests validate:

* ``run_build_judge_prompt``: the prompt carries the configurable rubric
  (dimensions, descriptions, scale), the item to grade, and asks for JSON,
* ``run_parse_judge_output``: robust structured-output parsing (code fences,
  surrounding prose, nested ``{"score", "reasoning"}`` objects, case-insensitive
  keys, string scores) and strict validation (missing / non-integer /
  out-of-range scores raise ``ValueError``),
* ``run_judge_batch``: batch evaluation with bounded concurrency, order kept,
  retries on unparsable replies, ``None`` when every attempt fails,
* ``run_judge_summary``: mean and sample standard deviation per dimension,
* ``get_cost_tracker``: token / cost / latency accounting that is exact and
  thread-safe.

A fake Teacher Model with known answers stands in for GPT-4o / Claude / Llama.
To grade the 10 summaries with a real Teacher Model, start it (or use an API)
and run e.g.::

    PHASE4_JUDGE_URL=https://api.openai.com PHASE4_JUDGE_MODEL=gpt-4o PHASE4_JUDGE_API_KEY=sk-... \\
    PHASE4_JUDGE_INPUT_PRICE=2.5 PHASE4_JUDGE_OUTPUT_PRICE=10 \\
        pytest tests/phase_4/test_llm_judge.py -v -k Teacher

The Teacher test is skipped when ``PHASE4_JUDGE_URL`` is not set.
"""

import json
import os
import threading
import time

import numpy as np
import pytest

from tests.adapters_0 import (
    get_cost_tracker,
    get_teacher_judge,
    run_build_judge_prompt,
    run_judge_batch,
    run_judge_summary,
    run_parse_judge_output,
)
from tests.phase_4.common import DIMENSIONS, RUBRIC, SUMMARY_ITEMS, FakeJudge, quality_scores, scores_json

GOOD = {"coherence": 4, "informativeness": 3, "faithfulness": 5, "instruction_following": 2}

# ============================================================================
# Prompt
# ============================================================================


class TestBuildJudgePrompt:
    def test_contains_rubric_and_item(self):
        item = SUMMARY_ITEMS[0]
        prompt = run_build_judge_prompt(RUBRIC, item)
        for name, description in RUBRIC["dimensions"].items():
            assert name in prompt and description in prompt, f"Dimension {name!r} or its description is missing"
        for key in ("instruction", "source", "response"):
            assert item[key] in prompt, f"The item's {key} is missing"
        assert "1" in prompt and "5" in prompt and "JSON" in prompt

    def test_rubric_is_configurable(self):
        rubric = {"scale": [0, 10], "dimensions": {"humour": "Is it funny?", "brevity": "Is it short?"}}
        item = {"instruction": "Tell a joke.", "source": "", "response": "Why did the GPU cross the road?"}
        prompt = run_build_judge_prompt(rubric, item)
        assert all(s in prompt for s in ("humour", "Is it funny?", "brevity", "Is it short?", "10", item["response"]))
        assert "coherence" not in prompt.lower(), "The prompt should only list the rubric's own dimensions"


# ============================================================================
# Structured output parsing
# ============================================================================


class TestParseJudgeOutput:
    @pytest.mark.parametrize("style", [0, 1, 2])
    def test_reply_formats(self, style):
        assert run_parse_judge_output(scores_json(GOOD, style), RUBRIC) == GOOD

    def test_plain_json_with_extra_keys(self):
        text = json.dumps({**GOOD, "overall": 4, "comment": "fine"})
        assert run_parse_judge_output(text, RUBRIC) == GOOD

    def test_invalid_braces_before_the_json(self):
        text = "Scores {see below}:\n" + json.dumps(GOOD) + "\nThanks."
        assert run_parse_judge_output(text, RUBRIC) == GOOD

    def test_skips_objects_without_the_rubric(self):
        text = 'Format: {"dimension": "score"}\nAnswer: ' + json.dumps(GOOD)
        assert run_parse_judge_output(text, RUBRIC) == GOOD

    def test_mixed_score_forms(self):
        text = json.dumps(
            {
                "Coherence": {"score": "4", "reasoning": "ok"},
                "informativeness": 3,
                "FAITHFULNESS": {"score": 5},
                "instruction_following": "2",
            }
        )
        assert run_parse_judge_output(text, RUBRIC) == GOOD

    def test_custom_scale_bounds_are_inclusive(self):
        rubric = {"scale": [0, 10], "dimensions": {"a": "", "b": ""}}
        assert run_parse_judge_output('{"a": 0, "b": 10}', rubric) == {"a": 0, "b": 10}

    @pytest.mark.parametrize(
        "text",
        [
            "I would rate this response highly overall.",  # no JSON
            json.dumps({k: v for k, v in GOOD.items() if k != "faithfulness"}),  # missing dimension
            json.dumps({**GOOD, "coherence": 6}),  # above the scale
            json.dumps({**GOOD, "coherence": 0}),  # below the scale
            json.dumps({**GOOD, "coherence": 3.5}),  # not an integer
            json.dumps({**GOOD, "coherence": "four"}),  # not a number
            json.dumps({**GOOD, "coherence": {"reasoning": "no score"}}),
            '{"coherence": 4, "informativeness": 3,',  # truncated
        ],
    )
    def test_invalid_replies_raise(self, text):
        with pytest.raises(ValueError):
            run_parse_judge_output(text, RUBRIC)


# ============================================================================
# Batch evaluation
# ============================================================================


class TestJudgeBatch:
    def test_grades_every_item_in_order(self):
        judge = FakeJudge(SUMMARY_ITEMS, quality_scores)
        results = run_judge_batch(judge, RUBRIC, SUMMARY_ITEMS)
        assert results == [quality_scores(item) for item in SUMMARY_ITEMS]
        assert judge.calls == [1] * len(SUMMARY_ITEMS)
        assert all(p == run_build_judge_prompt(RUBRIC, SUMMARY_ITEMS[i]) for i, p in enumerate(_prompts_by_item(judge)))

    @pytest.mark.parametrize("max_workers", [1, 4, 10])
    def test_bounded_concurrency(self, max_workers):
        judge = FakeJudge(SUMMARY_ITEMS, quality_scores, delay=0.1)
        t0 = time.perf_counter()
        results = run_judge_batch(judge, RUBRIC, SUMMARY_ITEMS, max_workers=max_workers)
        elapsed = time.perf_counter() - t0
        waves = -(-len(SUMMARY_ITEMS) // max_workers)
        print(f"\nmax_workers={max_workers}: {elapsed:.2f}s (ideal {waves * 0.1:.1f}s)")
        assert judge.max_in_flight == max_workers
        assert results == [quality_scores(item) for item in SUMMARY_ITEMS]
        assert elapsed < waves * 0.1 + 0.25

    def test_retries_unparsable_replies(self):
        judge = FakeJudge(SUMMARY_ITEMS, quality_scores, failures={2: 1, 5: 2, 7: 9})
        results = run_judge_batch(judge, RUBRIC, SUMMARY_ITEMS, max_retries=2)
        assert judge.calls[2] == 2 and results[2] == quality_scores(SUMMARY_ITEMS[2])
        assert judge.calls[5] == 3 and results[5] == quality_scores(SUMMARY_ITEMS[5])
        assert judge.calls[7] == 3 and results[7] is None, "Give up after 1 + max_retries attempts"
        assert all(results[i] == quality_scores(SUMMARY_ITEMS[i]) for i in range(10) if i not in (2, 5, 7))

    def test_no_retries(self):
        judge = FakeJudge(SUMMARY_ITEMS, quality_scores, failures={0: 1})
        results = run_judge_batch(judge, RUBRIC, SUMMARY_ITEMS, max_retries=0)
        assert judge.calls[0] == 1 and results[0] is None


def _prompts_by_item(judge):
    out = [None] * len(judge.items)
    for p in judge.prompts:
        out[next(i for i, item in enumerate(judge.items) if item["response"] in p)] = p
    return out


# ============================================================================
# Summary statistics
# ============================================================================


class TestJudgeSummary:
    def test_hand_example(self):
        results = [
            {"coherence": 5, "informativeness": 4, "faithfulness": 5, "instruction_following": 5},
            None,
            {"coherence": 3, "informativeness": 4, "faithfulness": 1, "instruction_following": 4},
            {"coherence": 4, "informativeness": 4, "faithfulness": 3, "instruction_following": 3},
        ]
        summary = run_judge_summary(results, RUBRIC)
        assert set(summary) == set(DIMENSIONS)
        assert summary["coherence"]["mean"] == pytest.approx(4.0)
        assert summary["coherence"]["std"] == pytest.approx(1.0)  # sample std of 5, 3, 4
        assert summary["informativeness"]["std"] == pytest.approx(0.0)
        assert summary["faithfulness"]["mean"] == pytest.approx(3.0) and summary["faithfulness"][
            "std"
        ] == pytest.approx(2.0)
        assert all(summary[d]["n"] == 3 for d in DIMENSIONS)

    def test_single_result_has_zero_std(self):
        summary = run_judge_summary([None, GOOD], RUBRIC)
        assert summary["coherence"] == {"mean": 4.0, "std": 0.0, "n": 1}

    def test_report_for_ten_summaries(self):
        judge = FakeJudge(SUMMARY_ITEMS, quality_scores)
        results = run_judge_batch(judge, RUBRIC, SUMMARY_ITEMS)
        summary = run_judge_summary(results, RUBRIC)
        print("\n  dimension               mean ± std  (n)")
        for d in DIMENSIONS:
            values = np.array([r[d] for r in results], dtype=float)
            print(f"  {d:<22} {summary[d]['mean']:.2f} ± {summary[d]['std']:.2f}  ({summary[d]['n']})")
            assert summary[d]["mean"] == pytest.approx(values.mean())
            assert summary[d]["std"] == pytest.approx(values.std(ddof=1))
            assert summary[d]["n"] == 10


# ============================================================================
# Cost & latency tracking
# ============================================================================


def _words(text):
    return len(text.split())


class EchoJudge:
    """Replies with valid JSON scores after *delay* seconds, whatever the prompt."""

    def __init__(self, delay=0.0):
        self.delay = delay
        self.num_calls = 0
        self.lock = threading.Lock()

    def __call__(self, prompt):
        time.sleep(self.delay)
        with self.lock:
            self.num_calls += 1
        return json.dumps({d: 3 for d in DIMENSIONS}) + " " + "ok " * (len(prompt) % 5)


class TestCostTracker:
    def test_empty_report(self):
        report = get_cost_tracker(EchoJudge(), _words, 1.0, 2.0).report()
        assert report["num_calls"] == 0 and report["total_cost"] == 0.0
        assert report["cost_per_call"] == 0.0 and report["mean_latency"] == 0.0

    def test_counts_tokens_cost_and_latency(self):
        judge = EchoJudge(delay=0.05)
        tracker = get_cost_tracker(judge, _words, input_price_per_million=2.5, output_price_per_million=10.0)
        prompts = [run_build_judge_prompt(RUBRIC, item) for item in SUMMARY_ITEMS[:4]]
        replies = [tracker(p) for p in prompts]
        assert replies == [EchoJudge()(p) for p in prompts], "The tracker must return the judge's reply unchanged"

        report = tracker.report()
        n_in, n_out = sum(map(_words, prompts)), sum(map(_words, replies))
        cost = n_in / 1e6 * 2.5 + n_out / 1e6 * 10.0
        assert report["num_calls"] == 4 and judge.num_calls == 4
        assert report["input_tokens"] == n_in and report["output_tokens"] == n_out
        assert report["total_cost"] == pytest.approx(cost) and report["cost_per_call"] == pytest.approx(cost / 4)
        assert 4 * 0.05 - 0.005 <= report["total_latency"] <= 4 * 0.05 + 0.1
        assert report["mean_latency"] == pytest.approx(report["total_latency"] / 4)

    def test_thread_safe_under_batch_evaluation(self):
        items = [dict(SUMMARY_ITEMS[i % 10], response=f"Response number {i}.") for i in range(60)]
        tracker = get_cost_tracker(
            EchoJudge(delay=0.01), len, input_price_per_million=1.0, output_price_per_million=1.0
        )
        t0 = time.perf_counter()
        results = run_judge_batch(tracker, RUBRIC, items, max_workers=12)
        wall = time.perf_counter() - t0
        report = tracker.report()
        prompts = [run_build_judge_prompt(RUBRIC, item) for item in items]
        assert all(r == {d: 3 for d in DIMENSIONS} for r in results)
        assert report["num_calls"] == 60
        assert report["input_tokens"] == sum(map(len, prompts))
        assert report["output_tokens"] == sum(len(EchoJudge()(p)) for p in prompts)
        assert report["total_cost"] == pytest.approx((report["input_tokens"] + report["output_tokens"]) / 1e6)
        print(f"\n60 evaluations: wall {wall:.2f}s, summed judge latency {report['total_latency']:.2f}s")
        assert report["total_latency"] > wall, "Per-call latencies overlap when calls run concurrently"


# ============================================================================
# Optional: a real Teacher Model grading the 10 summaries
# ============================================================================


@pytest.mark.skipif(not os.environ.get("PHASE4_JUDGE_URL"), reason="PHASE4_JUDGE_URL not set (no Teacher Model)")
class TestTeacherJudge:
    def test_grade_ten_summaries(self):
        judge = get_teacher_judge(
            os.environ["PHASE4_JUDGE_URL"],
            os.environ.get("PHASE4_JUDGE_MODEL", ""),
            os.environ.get("PHASE4_JUDGE_API_KEY"),
        )
        tracker = get_cost_tracker(
            judge,
            lambda text: max(1, len(text) // 4),  # rough token estimate
            float(os.environ.get("PHASE4_JUDGE_INPUT_PRICE", "0")),
            float(os.environ.get("PHASE4_JUDGE_OUTPUT_PRICE", "0")),
        )
        t0 = time.perf_counter()
        results = run_judge_batch(tracker, RUBRIC, SUMMARY_ITEMS, max_workers=4)
        wall = time.perf_counter() - t0
        parsed = [r for r in results if r is not None]
        print(f"\nparsed {len(parsed)}/10 judge replies")
        for quality in ("good", "bad"):
            subset = [r for r, item in zip(results, SUMMARY_ITEMS) if item["quality"] == quality]
            summary = run_judge_summary(subset, RUBRIC)
            print(
                f"  {quality:<5} "
                + "  ".join(f"{d}={summary[d]['mean']:.1f}±{summary[d]['std']:.1f}" for d in DIMENSIONS)
            )
        report = tracker.report()
        print(
            f"  cost: ${report['total_cost']:.4f} total, ${report['cost_per_call']:.5f}/eval, "
            f"{report['mean_latency']:.2f}s/eval, {wall:.1f}s wall"
        )
        assert len(parsed) >= 8
        good = run_judge_summary([r for r, i in zip(results, SUMMARY_ITEMS) if i["quality"] == "good"], RUBRIC)
        bad = run_judge_summary([r for r, i in zip(results, SUMMARY_ITEMS) if i["quality"] == "bad"], RUBRIC)
        assert good["faithfulness"]["mean"] > bad["faithfulness"]["mean"], "The judge missed the hallucinations"
