"""Phase 4 · Task 1 — Benchmark Evaluation: MMLU

Tests validate a few-shot multiple-choice evaluation loop in the style of
MMLU / ``lm-evaluation-harness``:

* ``run_format_mmlu_prompt``: the exact MMLU prompt (header, few-shot blocks,
  ``"Answer:"`` suffix),
* ``run_continuation_logprob``: log-likelihood of a continuation, checked
  against hand-computed values, the chain rule, and left-truncation to the
  context window,
* ``run_mmlu_eval``: an "answer key" model scores 100%, a constant model scores
  its base rate, the number of few-shot examples is right, accuracy is
  micro-averaged, and the loop runs on your Mini-Llama.

The real MMLU subjects (Computer Science, Elementary Math, Jurisprudence) are
evaluated in ``test_evaluation_integration.py``.
"""

import pytest
import torch
import torch.nn.functional as F

from tests.adapters_0 import run_continuation_logprob, run_format_mmlu_prompt, run_mmlu_eval
from tests.phase_2.common import benchmark
from tests.phase_3.common import SMALL_CONFIG, BigramModel, FixedLogitsModel
from tests.phase_4.common import (
    BYTE_VOCAB,
    LETTERS,
    MMLU_DEV,
    MMLU_TEST,
    AnswerKeyModel,
    FirstTokenModel,
    ShotCountingModel,
    byte_encode,
)

EXAMPLE = {"question": "What is 2 + 2?", "choices": ["3", "4", "5", "22"], "answer": 1}
SHOTS = [
    {"question": "What is 1 + 1?", "choices": ["2", "3", "4", "5"], "answer": 0},
    {"question": "What is 3 + 3?", "choices": ["5", "9", "33", "6"], "answer": 3},
]


def _reference_prompt(subject, question, choices, few_shot):
    def block(q, cs):
        return q + "".join(f"\n{letter}. {c}" for letter, c in zip(LETTERS, cs)) + "\nAnswer:"

    out = f"The following are multiple choice questions (with answers) about {subject.replace('_', ' ')}.\n\n"
    for ex in few_shot:
        out += block(ex["question"], ex["choices"]) + f" {LETTERS[ex['answer']]}\n\n"
    return out + block(question, choices)


@torch.no_grad()
def _reference_logprob(model, context, continuation, context_length):
    window = (context + continuation)[:-1][-context_length:]
    logp = F.log_softmax(model(torch.tensor([window])).double(), dim=-1)[0]
    positions = range(len(window) - len(continuation), len(window))
    return sum(logp[pos, tok].item() for pos, tok in zip(positions, continuation))


def _letter_model(letter):
    """Always puts most probability on " <letter>"."""
    logits = torch.zeros(BYTE_VOCAB)
    logits[ord(" ")] = 6.0
    logits[ord(letter)] = 6.0
    return FixedLogitsModel(logits)


def _llama_encode(text):
    return [b % SMALL_CONFIG["vocab_size"] for b in text.encode()]


# ============================================================================
# Prompt format
# ============================================================================


class TestFormatPrompt:
    def test_zero_shot_exact(self):
        expected = (
            "The following are multiple choice questions (with answers) about elementary mathematics.\n\n"
            "What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 22\nAnswer:"
        )
        assert run_format_mmlu_prompt("elementary_mathematics", EXAMPLE["question"], EXAMPLE["choices"], []) == expected

    def test_few_shot_exact(self):
        expected = (
            "The following are multiple choice questions (with answers) about elementary mathematics.\n\n"
            "What is 1 + 1?\nA. 2\nB. 3\nC. 4\nD. 5\nAnswer: A\n\n"
            "What is 3 + 3?\nA. 5\nB. 9\nC. 33\nD. 6\nAnswer: D\n\n"
            "What is 2 + 2?\nA. 3\nB. 4\nC. 5\nD. 22\nAnswer:"
        )
        out = run_format_mmlu_prompt("elementary_mathematics", EXAMPLE["question"], EXAMPLE["choices"], SHOTS)
        assert out == expected

    @pytest.mark.parametrize("subject", list(MMLU_DEV))
    def test_matches_reference_for_every_subject(self, subject):
        for ex in MMLU_TEST[subject]:
            out = run_format_mmlu_prompt(subject, ex["question"], ex["choices"], MMLU_DEV[subject])
            assert out == _reference_prompt(subject, ex["question"], ex["choices"], MMLU_DEV[subject])

    def test_prompt_ends_without_trailing_space(self):
        out = run_format_mmlu_prompt("jurisprudence", EXAMPLE["question"], EXAMPLE["choices"], SHOTS)
        assert out.endswith("\nAnswer:"), "The answer letter is scored as the continuation ' A' ... ' D'"


# ============================================================================
# Continuation log-likelihood
# ============================================================================


class TestContinuationLogprob:
    def test_matches_hand_computation(self):
        model = BigramModel(16, seed=0)
        context, continuation = [3, 1, 4], [1, 5]
        table = F.log_softmax(model.table.double(), dim=-1)
        expected = table[4, 1].item() + table[1, 5].item()  # p(1 | 4) · p(5 | 1)
        out = run_continuation_logprob(model, context, continuation, context_length=32)
        assert isinstance(out, float)
        assert out == pytest.approx(expected, abs=1e-5)

    def test_one_forward_pass(self):
        model = BigramModel(16)
        run_continuation_logprob(model, [1, 2, 3, 4], [5, 6, 7], context_length=32)
        assert model.num_calls == 1
        assert model.max_seen_len == 6, "Feed (context + continuation)[:-1], i.e. 4 + 3 - 1 = 6 tokens"

    @pytest.mark.parametrize("context_length", [5, 10, 17])
    def test_left_truncation(self, context_length):
        model = FirstTokenModel(32, seed=1)
        context = torch.randint(0, 32, (30,), generator=torch.Generator().manual_seed(2)).tolist()
        continuation = [7, 8, 9]
        out = run_continuation_logprob(model, context, continuation, context_length)
        assert model.seen_lengths == [context_length], "Feed exactly the last context_length tokens"
        assert out == pytest.approx(_reference_logprob(model, context, continuation, context_length), abs=1e-5)

    def test_chain_rule(self, small_llama):
        """log p(a b | c) = log p(a | c) + log p(b | c a)."""
        c, a, b = [5, 9, 2, 6, 5], [3, 5], [8, 9, 7]
        with torch.no_grad():
            joint = run_continuation_logprob(small_llama, c, a + b, context_length=64)
            split = run_continuation_logprob(small_llama, c, a, 64) + run_continuation_logprob(
                small_llama, c + a, b, 64
            )
        assert joint == pytest.approx(split, abs=1e-4)

    def test_mini_llama_matches_reference(self, small_llama):
        context = torch.randint(0, 128, (100,), generator=torch.Generator().manual_seed(3)).tolist()
        for continuation in ([1], [4, 2], [10, 20, 30, 40]):
            with torch.no_grad():
                out = run_continuation_logprob(small_llama, context, continuation, context_length=64)
            assert out == pytest.approx(_reference_logprob(small_llama, context, continuation, 64), abs=1e-4)
            assert out < 0


# ============================================================================
# The few-shot evaluation loop
# ============================================================================


def _eval(model, num_shots=5, test=MMLU_TEST, context_length=4096, encode=byte_encode):
    with torch.no_grad():
        return run_mmlu_eval(model, encode, MMLU_DEV, test, num_shots=num_shots, context_length=context_length)


class TestMMLUEval:
    def test_answer_key_model_scores_100_percent(self):
        model = AnswerKeyModel([ex for exs in MMLU_TEST.values() for ex in exs])
        result = _eval(model)
        assert result["predictions"] == {s: [ex["answer"] for ex in exs] for s, exs in MMLU_TEST.items()}
        assert result["per_subject"] == {s: 1.0 for s in MMLU_TEST}
        assert result["overall"] == 1.0
        assert model.num_calls == 4 * sum(len(exs) for exs in MMLU_TEST.values()), "Score each of A–D once"

    @pytest.mark.parametrize("letter", list(LETTERS))
    def test_constant_model_scores_its_base_rate(self, letter):
        result = _eval(_letter_model(letter))
        idx = LETTERS.index(letter)
        for subject, exs in MMLU_TEST.items():
            assert result["predictions"][subject] == [idx] * len(exs)
            assert result["per_subject"][subject] == pytest.approx(sum(ex["answer"] == idx for ex in exs) / len(exs))

    @pytest.mark.parametrize("num_shots", [0, 1, 2, 3, 5])
    def test_number_of_few_shot_examples(self, num_shots):
        result = _eval(ShotCountingModel(), num_shots=num_shots)
        for subject, exs in MMLU_TEST.items():
            assert result["predictions"][subject] == [num_shots % 4] * len(exs), (
                f"Expected {num_shots} answered examples in every prompt"
            )

    def test_overall_is_micro_average(self):
        test = {
            "college_computer_science": [dict(ex, answer=2) for ex in MMLU_TEST["college_computer_science"][:2]],
            "jurisprudence": [dict(ex, answer=0) for ex in MMLU_TEST["jurisprudence"][:6]],
        }
        result = _eval(_letter_model("C"), test=test)
        assert result["per_subject"] == {"college_computer_science": 1.0, "jurisprudence": 0.0}
        assert result["overall"] == pytest.approx(2 / 8), (
            "overall = correct / total questions (not the mean of subjects)"
        )

    def test_ties_pick_the_lowest_index(self):
        result = _eval(FixedLogitsModel(torch.zeros(BYTE_VOCAB)))
        assert all(p == 0 for preds in result["predictions"].values() for p in preds)

    def test_runs_on_mini_llama(self, small_llama):
        """An untrained Mini-Llama with a 64-token window: prompts are truncated
        from the left, and the score is whatever chance gives."""
        result = _eval(small_llama, context_length=SMALL_CONFIG["context_length"], encode=_llama_encode)
        correct = total = 0
        for subject, exs in MMLU_TEST.items():
            preds = result["predictions"][subject]
            assert len(preds) == len(exs) and all(p in range(4) for p in preds)
            hits = sum(p == ex["answer"] for p, ex in zip(preds, exs))
            assert result["per_subject"][subject] == pytest.approx(hits / len(exs))
            correct, total = correct + hits, total + len(exs)
        assert result["overall"] == pytest.approx(correct / total)
        print(f"\nuntrained Mini-Llama: {result['per_subject']}  overall={result['overall']:.3f}")

    def test_uses_continuation_logprob(self, small_llama):
        result = _eval(small_llama, num_shots=2, context_length=64, encode=_llama_encode)
        subject = "elementary_mathematics"
        for i, ex in enumerate(MMLU_TEST[subject][:3]):
            prompt = _llama_encode(_reference_prompt(subject, ex["question"], ex["choices"], MMLU_DEV[subject][:2]))
            scores = [_reference_logprob(small_llama, prompt, _llama_encode(" " + letter), 64) for letter in LETTERS]
            assert result["predictions"][subject][i] == max(range(4), key=lambda j: (scores[j], -j))


# ============================================================================
# Latency
# ============================================================================


class TestMMLUPerformance:
    def test_eval_speed(self, small_llama):
        def reference():
            for subject, exs in MMLU_TEST.items():
                for ex in exs:
                    prompt = _llama_encode(_reference_prompt(subject, ex["question"], ex["choices"], MMLU_DEV[subject]))
                    [_reference_logprob(small_llama, prompt, _llama_encode(" " + c), 64) for c in LETTERS]

        ours = benchmark(lambda: _eval(small_llama, context_length=64, encode=_llama_encode), "run_mmlu_eval", n_iter=3)
        ref = benchmark(reference, "reference", n_iter=3)
        print(f"\nMMLU eval (24 questions): ours={ours:.3f}s  ref={ref:.3f}s  ratio={ours / ref:.1f}x")
        assert ours <= 3 * ref
