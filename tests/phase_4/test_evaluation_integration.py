"""Phase 4 · Tasks 1–5 — Integration Test: Evaluating a Trained Mini-Llama

Trains the same small Mini-Llama as the Phase 3 integration test on
TinyShakespeare (your BPE tokenizer, optimizer, LR schedule and gradient
clipping; CPU-friendly, uses CUDA if available) and runs the evaluation
toolkit on it, next to an *untrained* copy as a baseline:

* **MMLU:** the 3-subject benchmark in MMLU format (Computer Science,
  Elementary Math, Jurisprudence). A Shakespeare model scores near chance.
  This is expected: the point is the harness. Optionally, the real MMLU
  subjects are evaluated when ``PHASE4_MMLU_DIR`` points to the original MMLU
  ``data/`` directory (with ``dev/`` and ``test/`` CSV files)::

      PHASE4_MMLU_DIR=~/data/mmlu/data pytest tests/phase_4/test_evaluation_integration.py -v -k MMLU

* **NLG metrics:** 10 greedy completions of held-out passages, scored with
  ROUGE-L and BLEU-4 against the true continuations. The trained model must
  beat the untrained one.
* **LLM-as-a-Judge + cost:** a stand-in judge grades the 10 completions in a
  batch, with the cost tracker metering the run. The trained model must get
  higher coherence scores.
"""

import csv
import os
import pathlib
import re
import time

import pytest
import torch
import torch.nn.functional as F

from tests.adapters import (
    get_adam_cls,
    get_mini_llama,
    run_bpe_decode,
    run_bpe_encode,
    run_gradient_clipping,
    run_lr_schedule,
    run_train_bpe,
)
from tests.adapters_0 import (
    get_cost_tracker,
    run_bleu,
    run_decode,
    run_judge_batch,
    run_judge_summary,
    run_mmlu_eval,
    run_rouge_l,
)
from tests.common import load_tinyshakespeare
from tests.phase_2.common import BPE_TRAIN_CHARS, HELDOUT_END, HELDOUT_START
from tests.phase_4.common import DIMENSIONS, MMLU_DEV, MMLU_TEST, RUBRIC, AnswerKeyModel, FakeJudge, byte_encode

VOCAB_SIZE = 512
TRAIN_CHARS = 300_000
CONFIG = {
    "vocab_size": VOCAB_SIZE,
    "context_length": 64,
    "d_model": 128,
    "num_layers": 4,
    "num_heads": 4,
    "num_kv_heads": 2,
    "d_ff": 344,
    "rope_theta": 10000.0,
}
STEPS, BATCH_SIZE, MAX_LR, MIN_LR = 600, 32, 3e-3, 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_COMPLETIONS, PROMPT_TOKENS, NEW_TOKENS = 10, 16, 48
MMLU_SUBJECTS = ["college_computer_science", "elementary_mathematics", "jurisprudence"]


def _batches(data, ctx, batch_size, generator):
    while True:
        starts = torch.randint(0, len(data) - ctx - 1, (batch_size,), generator=generator)
        x = torch.stack([data[s : s + ctx] for s in starts])
        y = torch.stack([data[s + 1 : s + ctx + 1] for s in starts])
        yield x.to(DEVICE), y.to(DEVICE)


@pytest.fixture(scope="module")
def models():
    text = load_tinyshakespeare()
    tokenizer = run_train_bpe(text[:BPE_TRAIN_CHARS], VOCAB_SIZE)
    train_data = torch.tensor(run_bpe_encode(tokenizer, text[:TRAIN_CHARS]), dtype=torch.long)

    torch.manual_seed(0)
    untrained = get_mini_llama(**CONFIG).eval()
    torch.manual_seed(0)
    model = get_mini_llama(**CONFIG).to(DEVICE)
    optimizer = get_adam_cls()(model.parameters(), lr=MAX_LR, betas=(0.9, 0.95), weight_decay=0.1)
    batches = _batches(train_data, CONFIG["context_length"], BATCH_SIZE, torch.Generator().manual_seed(0))
    model.train()
    for step in range(STEPS):
        lr = run_lr_schedule(step, STEPS, MAX_LR, MIN_LR)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = next(batches)
        loss = F.cross_entropy(model(x).reshape(-1, VOCAB_SIZE), y.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        run_gradient_clipping(model.parameters(), max_norm=1.0)
        optimizer.step()
        if step % 100 == 0:
            print(f"\nstep {step:4d}  loss {loss.item():.3f}", end="")
    return {
        "trained": model.cpu().eval(),
        "untrained": untrained,
        "tokenizer": tokenizer,
        "vocab": set(re.findall(r"[a-z]+", text[:TRAIN_CHARS].lower())),
    }


def _encoder(models):
    return lambda s: run_bpe_encode(models["tokenizer"], s)


# ============================================================================
# Task 1: MMLU
# ============================================================================


def _load_mmlu_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [{"question": r[0], "choices": r[1:5], "answer": "ABCD".index(r[5].strip())} for r in csv.reader(f)]


def _print_mmlu(title, result):
    print(f"\n{title}")
    for subject, acc in result["per_subject"].items():
        print(f"  {subject:<26} {acc:6.1%}  ({len(result['predictions'][subject])} questions)")
    print(f"  {'overall':<26} {result['overall']:6.1%}   (random chance: 25%)")


class TestMMLUIntegration:
    def test_mmlu_format_benchmark(self, models):
        with torch.no_grad():
            result = run_mmlu_eval(
                models["trained"],
                _encoder(models),
                MMLU_DEV,
                MMLU_TEST,
                num_shots=5,
                context_length=CONFIG["context_length"],
            )
            oracle = run_mmlu_eval(
                AnswerKeyModel([ex for exs in MMLU_TEST.values() for ex in exs]),
                byte_encode,
                MMLU_DEV,
                MMLU_TEST,
                num_shots=5,
                context_length=4096,
            )
        _print_mmlu("Mini-Llama (TinyShakespeare), 5-shot, 64-token window", result)
        _print_mmlu("Answer-key model (sanity check of the harness)", oracle)
        assert oracle["overall"] == 1.0
        assert set(result["per_subject"]) == set(MMLU_TEST)
        assert result["overall"] < 0.6, "A Shakespeare model should not know CS or law. Does the prompt leak answers?"

    @pytest.mark.skipif(not os.environ.get("PHASE4_MMLU_DIR"), reason="PHASE4_MMLU_DIR not set (no MMLU data)")
    def test_real_mmlu_subjects(self, models):
        root = pathlib.Path(os.environ["PHASE4_MMLU_DIR"]).expanduser()
        dev = {s: _load_mmlu_csv(root / "dev" / f"{s}_dev.csv") for s in MMLU_SUBJECTS}
        test = {s: _load_mmlu_csv(root / "test" / f"{s}_test.csv") for s in MMLU_SUBJECTS}
        t0 = time.perf_counter()
        with torch.no_grad():
            result = run_mmlu_eval(
                models["trained"], _encoder(models), dev, test, num_shots=5, context_length=CONFIG["context_length"]
            )
        _print_mmlu(f"MMLU, Mini-Llama, 5-shot ({time.perf_counter() - t0:.1f}s)", result)
        print("  Compare against a public baseline, e.g. GPT-2 small or Phi-1.5, in your report.")
        assert 0.15 <= result["overall"] <= 0.40, "An untuned small model should score near 25% (chance)"


# ============================================================================
# Task 2: ROUGE-L / BLEU-4 on 10 completions
# ============================================================================


@pytest.fixture(scope="module")
def completions(models):
    """10 held-out passages: prompt (16 tokens), true continuation (48 tokens),
    and greedy completions from the trained and the untrained model."""
    tok = models["tokenizer"]
    val = run_bpe_encode(tok, load_tinyshakespeare()[HELDOUT_START:HELDOUT_END])
    stride = (len(val) - PROMPT_TOKENS - NEW_TOKENS) // N_COMPLETIONS
    out = []
    with torch.no_grad():
        for i in range(N_COMPLETIONS):
            start = i * stride
            prompt = val[start : start + PROMPT_TOKENS]
            reference = val[start + PROMPT_TOKENS : start + PROMPT_TOKENS + NEW_TOKENS]
            row = {"prompt": run_bpe_decode(tok, prompt), "reference": run_bpe_decode(tok, reference)}
            for name in ("trained", "untrained"):
                new = run_decode(
                    models[name],
                    prompt,
                    NEW_TOKENS,
                    temperature=0.0,
                    context_length=CONFIG["context_length"],
                    use_kv_cache=True,
                )
                row[name] = run_bpe_decode(tok, new)
            out.append(row)
    return out


def _words(text):
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


class TestNLGMetricsIntegration:
    def test_rouge_and_bleu(self, completions):
        scores = {}
        print("\n  model       ROUGE-L P   ROUGE-L R   ROUGE-L F1   BLEU-4   BLEU-1")
        for name in ("trained", "untrained"):
            rouge = [run_rouge_l(c["reference"], c[name]) for c in completions]
            refs = [[_words(c["reference"])] for c in completions]
            hyps = [_words(c[name]) for c in completions]
            mean = {k: sum(r[k] for r in rouge) / len(rouge) for k in ("precision", "recall", "fmeasure")}
            bleu4, bleu1 = run_bleu(refs, hyps), run_bleu(refs, hyps, max_n=1)
            scores[name] = mean["fmeasure"]
            print(
                f"  {name:<10} {mean['precision']:>10.3f} {mean['recall']:>11.3f} {mean['fmeasure']:>12.3f}"
                f" {bleu4:>8.3f} {bleu1:>8.3f}"
            )
            assert all(0 <= r["fmeasure"] <= 1 for r in rouge) and 0 <= bleu4 <= bleu1 <= 1
        c = completions[0]
        print(f"\n--- prompt ---\n{c['prompt']}\n--- reference ---\n{c['reference']}\n--- trained ---\n{c['trained']}")
        print(f"--- untrained ---\n{c['untrained']}")
        assert scores["trained"] > scores["untrained"], "Training should increase overlap with real Shakespeare"


# ============================================================================
# Tasks 3 & 5: judge the completions in a batch, with cost tracking
# ============================================================================


class TestJudgeIntegration:
    def test_batch_judge_with_cost_tracking(self, models, completions):
        """A stand-in Teacher grades each completion by the fraction of its words
        that are real (TinyShakespeare) words: 1 = gibberish, 5 = all real words."""
        vocab = models["vocab"]

        def word_score(item):
            words = re.findall(r"[a-z]+", item["completion"].lower())
            real = sum(w in vocab for w in words) / max(len(words), 1)
            score = 1 + round(4 * real)
            return {d: score for d in DIMENSIONS}

        items = [
            {
                "instruction": "Continue the passage in the style of Shakespeare.",
                "source": c["prompt"],
                "response": f"[completion {i} by the {name} model]\n{c[name]}",
                "completion": c[name],
            }
            for name in ("trained", "untrained")
            for i, c in enumerate(completions)
        ]
        judge = FakeJudge(items, word_score)
        count_tokens = lambda text: len(run_bpe_encode(models["tokenizer"], text))
        tracker = get_cost_tracker(judge, count_tokens, input_price_per_million=0.0, output_price_per_million=0.0)
        t0 = time.perf_counter()
        results = run_judge_batch(tracker, RUBRIC, items, max_workers=4)
        wall = time.perf_counter() - t0
        trained = run_judge_summary(results[:N_COMPLETIONS], RUBRIC)
        untrained = run_judge_summary(results[N_COMPLETIONS:], RUBRIC)
        report = tracker.report()
        print(
            f"\n  coherence: trained {trained['coherence']['mean']:.2f} ± {trained['coherence']['std']:.2f}   "
            f"untrained {untrained['coherence']['mean']:.2f} ± {untrained['coherence']['std']:.2f}"
        )
        print(
            f"  {report['num_calls']} judge calls, {report['input_tokens']:,} prompt tokens, "
            f"{report['mean_latency'] * 1e3:.2f} ms/eval, {wall:.2f}s total"
        )
        assert all(r is not None for r in results)
        assert report["num_calls"] == 2 * N_COMPLETIONS
        assert trained["coherence"]["mean"] > untrained["coherence"]["mean"]
