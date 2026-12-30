"""Phase 6 · Part 2 · Step 1 — Dataset quality pass and train/validation split

Tests validate:

* ``run_quality_filter``: empty and too-short examples are dropped, duplicates
  are detected after normalising case and whitespace, the first occurrence is
  kept, each removed example is logged under exactly one reason, and the input
  is not modified,
* ``run_train_val_split``: a seeded 90/10 split that is a partition of the
  data, reproducible, shuffled, and does not touch the global RNG,
* latency on a dataset of the size Phase 6 asks for.
"""

import copy
import random
import time

import pytest

from tests.adapters_0 import run_quality_filter, run_train_val_split


def ex(instruction, response, **extra):
    return {"instruction": instruction, "response": response, **extra}


# ============================================================================
# Quality filter
# ============================================================================


class TestQualityFilter:
    def test_hand_example(self):
        data = [
            ex("What is BMI?", "Body mass index: weight in kg divided by height in m squared."),  # keep
            ex("   ", "An answer without a question."),  # empty instruction
            ex("Define sepsis.", ""),  # empty response
            ex("Define sepsis.", "Infection."),  # too short (1 word)
            ex("what is  BMI?", "body mass index: weight in kg divided by height in m squared. "),  # duplicate of #0
            ex("What is BMI?", "A ratio of weight to height squared, used to screen for obesity."),  # different response: keep
            ex("Define sepsis.", "A life-threatening response to infection."),  # keep
            ex("DEFINE SEPSIS.", "a life-threatening\nresponse to   infection."),  # duplicate of #6
        ]
        kept, removed = run_quality_filter(data, min_response_words=3)
        assert kept == [data[0], data[5], data[6]]
        assert removed == {"empty": 2, "too_short": 1, "duplicate": 2}

    def test_reasons_are_exclusive_and_ordered(self):
        data = [
            ex("q", "one two three"),
            ex("q", "one two three"),  # duplicate
            ex("q", "one"),  # too short (checked before duplicates)
            ex("q", "one"),  # too short again, not a duplicate
            ex("", "one"),  # empty wins over too short
        ]
        kept, removed = run_quality_filter(data, min_response_words=3)
        assert kept == [data[0]]
        assert removed == {"empty": 1, "too_short": 2, "duplicate": 1}
        assert len(kept) + sum(removed.values()) == len(data)

    def test_min_response_words_boundary(self):
        data = [ex("a", "w1 w2"), ex("b", "w1 w2 w3"), ex("c", "  w1\tw2\n w3 w4 ")]
        kept, removed = run_quality_filter(data, min_response_words=3)
        assert kept == data[1:]
        assert removed["too_short"] == 1
        kept, _ = run_quality_filter(data, min_response_words=1)
        assert kept == data

    def test_all_keys_present_and_original_dicts_returned(self):
        data = [ex("q1", "a b c", source="medqa", id=1), ex("q2", "d e f", source="medqa", id=2)]
        kept, removed = run_quality_filter(data)
        assert removed == {"empty": 0, "too_short": 0, "duplicate": 0}
        assert all(a is b for a, b in zip(kept, data, strict=True)), "Return the original example dicts"
        assert kept[0]["source"] == "medqa", "Extra fields must be preserved"

    def test_does_not_modify_input(self):
        data = [ex("  Q  ", "  The Answer is here  "), ex("q", "the answer is here"), ex("", "")]
        snapshot = copy.deepcopy(data)
        run_quality_filter(data)
        assert data == snapshot

    def test_empty_input(self):
        assert run_quality_filter([]) == ([], {"empty": 0, "too_short": 0, "duplicate": 0})


# ============================================================================
# Train / validation split
# ============================================================================


def _dataset(n):
    return [ex(f"question {i}", f"answer number {i}", id=i) for i in range(n)]


class TestTrainValSplit:
    @pytest.mark.parametrize("n, val_fraction, n_val", [(5000, 0.1, 500), (1234, 0.1, 123), (40, 0.25, 10), (7, 0.1, 1)])
    def test_sizes_and_partition(self, n, val_fraction, n_val):
        data = _dataset(n)
        train, val = run_train_val_split(data, val_fraction=val_fraction, seed=0)
        assert len(val) == n_val and len(train) == n - n_val
        ids = sorted(e["id"] for e in train + val)
        assert ids == list(range(n)), "Every example must end up in exactly one split"

    def test_reproducible_and_seed_dependent(self):
        data = _dataset(1000)
        a = run_train_val_split(data, 0.1, seed=7)
        b = run_train_val_split(data, 0.1, seed=7)
        c = run_train_val_split(data, 0.1, seed=8)
        assert [e["id"] for e in a[1]] == [e["id"] for e in b[1]]
        assert {e["id"] for e in a[1]} != {e["id"] for e in c[1]}

    def test_shuffled(self):
        data = _dataset(1000)
        _, val = run_train_val_split(data, 0.1, seed=0)
        val_ids = {e["id"] for e in val}
        assert val_ids != set(range(900, 1000)) and val_ids != set(range(100)), "Shuffle before splitting"
        assert min(val_ids) < 300 and max(val_ids) > 700

    def test_does_not_touch_global_rng_or_input(self):
        data = _dataset(200)
        snapshot = copy.deepcopy(data)
        random.seed(123)
        expected = random.random()
        random.seed(123)
        run_train_val_split(data, 0.1, seed=0)
        assert random.random() == expected, "Use a local generator, e.g. random.Random(seed)"
        assert data == snapshot


# ============================================================================
# Latency
# ============================================================================


class TestDataPerformance:
    def test_quality_filter_is_linear_time(self):
        rng = random.Random(0)
        data = [ex(f"question {rng.randint(0, 40_000)}", f"answer {rng.randint(0, 3)} with some words") for _ in range(50_000)]
        t0 = time.perf_counter()
        kept, removed = run_quality_filter(data)
        elapsed = time.perf_counter() - t0
        print(f"\nquality filter over 50K examples: {elapsed * 1e3:.0f} ms, removed {removed}")
        assert removed["duplicate"] > 0 and len(kept) + sum(removed.values()) == len(data)
        assert elapsed < 2.0, "Use a hash set for deduplication, not pairwise comparisons"
