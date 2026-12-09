# =============================================================================
# PURPOSE OF THIS SCRIPT
# -----------------------------------------------------------------------------
# Evaluate the saved Qwen3-8B model (Qwen/Qwen3-8B, already in the local
# Hugging Face cache) on the SAME 3-subject MMLU subset used for the Mini-Llama
# in therapml/phase_4/trainMMLU.py, and print the evaluation in the terminal:
#     - Computer Science  (MMLU subject: college_computer_science)
#     - Elementary Math   (MMLU subject: elementary_mathematics)
#     - Jurisprudence     (MMLU subject: jurisprudence)
#
# Same questions (the `test` split of each subject), same prompt format and the
# same two log-likelihood scoring methods as trainMMLU.py, so the numbers are
# directly comparable:
#   1. Letter scoring: argmax over log P(" A" | prompt) ... log P(" D" | prompt)
#      -- the standard MMLU protocol.
#   2. Cloze scoring : argmax over the length-normalised log-likelihood of each
#      answer's full text.
# Random-guess baseline is 25%. If bench_results/mmlu_mini_llama.json exists
# (written by trainMMLU.py), the Mini-Llama scores are printed alongside.
#
# Usage (from the project root):
#     .venv/bin/python -m therapml.phase_4.evalQwenMMLU                 # zero-shot, as for Mini-Llama
#     .venv/bin/python -m therapml.phase_4.evalQwenMMLU --shots 5       # standard 5-shot MMLU (dev split)
#     .venv/bin/python -m therapml.phase_4.evalQwenMMLU --model ./Qwen3-8B-autoawq-4bit   # a saved quantized copy
#
# Memory: Qwen3-8B in bf16 needs ~17 GB of free GPU memory.
# =============================================================================

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

# Reuse the benchmark definition from the Mini-Llama MMLU script
from therapml.phase_4.trainMMLU import (
    CHOICE_LETTERS,
    EVAL_SUBJECTS,
    format_example,
    format_prompt,
    load_mmlu_split,
    print_mmlu_results,
)

MODEL_ID = "Qwen/Qwen3-8B"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MINI_LLAMA_RESULTS = PROJECT_ROOT / "bench_results" / "mmlu_mini_llama.json"


# =============================================================================
# 1. Model Loading
# =============================================================================

def load_model(model_path: str, dtype_name: str):
    """Loads the tokenizer and model from the local HF cache (or a saved directory)."""
    print(f"Loading tokenizer and model: {model_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=getattr(torch, dtype_name),
        device_map={"": 0} if torch.cuda.is_available() else None,
        low_cpu_mem_usage=True,
    )
    model.eval()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer, model


# =============================================================================
# 2. Prompt Construction
# =============================================================================

def build_prompt(subject_config: str, question: str, choices, shots: list) -> str:
    """
    Zero-shot: the exact prompt used for Mini-Llama in trainMMLU.py.
    k-shot   : standard MMLU header + k solved dev examples + the test question.
    """
    if not shots:
        return format_prompt(question, choices)
    subject = subject_config.replace("_", " ")
    header = f"The following are multiple choice questions (with answers) about {subject}.\n\n"
    demos = "".join(format_example(s.question, s.choices, int(s.answer)) + "\n\n" for s in shots)
    return header + demos + format_prompt(question, choices)


# =============================================================================
# 3. Log-likelihood Scoring
# =============================================================================

@torch.inference_mode()
def score_letters(model, prompt_ids: list[int], letter_token_ids: list[int]) -> list[float]:
    """One forward pass: log-probs of the 4 single-token letters after 'Answer:'."""
    x = torch.tensor([prompt_ids], device=model.device)
    last_logits = model(input_ids=x).logits[0, -1].float()
    log_probs = F.log_softmax(last_logits, dim=-1)
    return [float(log_probs[t]) for t in letter_token_ids]


@torch.inference_mode()
def score_cloze(model, pad_id: int, prompt_ids: list[int], conts: list[list[int]]) -> list[float]:
    """
    Length-normalised log P(choice text | prompt) for all choices in a single
    right-padded batch.
    """
    seqs = [prompt_ids + c for c in conts]
    max_len = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), max_len), pad_id, dtype=torch.long)
    attention = torch.zeros((len(seqs), max_len), dtype=torch.long)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = torch.tensor(s)
        attention[i, : len(s)] = 1

    logits = model(input_ids=input_ids.to(model.device), attention_mask=attention.to(model.device)).logits

    p = len(prompt_ids)
    scores = []
    for i, cont in enumerate(conts):
        # logits at position t predict token t+1 -> continuation is predicted by [p-1, p-1+len)
        cont_logits = logits[i, p - 1 : p - 1 + len(cont)].float()
        log_probs = F.log_softmax(cont_logits, dim=-1)
        targets = torch.tensor(cont, device=log_probs.device)
        scores.append(float(log_probs.gather(1, targets[:, None]).sum()) / len(cont))
    return scores


# =============================================================================
# 4. MMLU Evaluation
# =============================================================================

def evaluate_mmlu(model, tokenizer, num_shots: int) -> dict:
    letter_token_ids = []
    for letter in CHOICE_LETTERS:
        ids = tokenizer.encode(f" {letter}", add_special_tokens=False)
        assert len(ids) == 1, f"' {letter}' is not a single token for this tokenizer: {ids}"
        letter_token_ids.append(ids[0])

    results = {}
    for name, config in EVAL_SUBJECTS.items():
        test_df = load_mmlu_split(config, "test")
        shots = list(load_mmlu_split(config, "dev").itertuples())[:num_shots] if num_shots else []

        letter_correct = cloze_correct = 0
        letter_preds = Counter()
        t0 = time.perf_counter()

        for i, row in enumerate(test_df.itertuples(), start=1):
            answer = int(row.answer)
            prompt = build_prompt(config, row.question, row.choices, shots)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)

            # 1) Letter scoring
            letter_scores = score_letters(model, prompt_ids, letter_token_ids)
            letter_pred = max(range(4), key=lambda k: letter_scores[k])
            letter_preds[CHOICE_LETTERS[letter_pred]] += 1
            letter_correct += int(letter_pred == answer)

            # 2) Cloze scoring
            conts = [tokenizer.encode(f" {str(c).strip()}", add_special_tokens=False) for c in row.choices]
            conts = [c if c else tokenizer.encode(" ", add_special_tokens=False) for c in conts]
            cloze_scores = score_cloze(model, tokenizer.pad_token_id, prompt_ids, conts)
            cloze_pred = max(range(4), key=lambda k: cloze_scores[k])
            cloze_correct += int(cloze_pred == answer)

            if i % 50 == 0 or i == len(test_df):
                print(f"  [{name}] {i}/{len(test_df)}  "
                      f"letter acc {100 * letter_correct / i:5.1f}%  cloze acc {100 * cloze_correct / i:5.1f}%")

        n = len(test_df)
        print(f"  [{name}] done in {time.perf_counter() - t0:.1f}s")
        results[name] = {
            "mmlu_config": config,
            "num_questions": n,
            "letter_accuracy": letter_correct / n,
            "cloze_accuracy": cloze_correct / n,
            "letter_prediction_distribution": {k: letter_preds.get(k, 0) for k in CHOICE_LETTERS},
            "gold_answer_distribution": {CHOICE_LETTERS[k]: int(v) for k, v in
                                         sorted(Counter(test_df.answer.astype(int)).items())},
        }

    total = sum(r["num_questions"] for r in results.values())
    results["Overall (micro-avg)"] = {
        "num_questions": total,
        "letter_accuracy": sum(r["letter_accuracy"] * r["num_questions"] for r in results.values()) / total,
        "cloze_accuracy": sum(r["cloze_accuracy"] * r["num_questions"] for r in results.values()) / total,
    }
    return results


def print_comparison(qwen_results: dict, label: str):
    """Side-by-side with the Mini-Llama results, if trainMMLU.py has been run."""
    if not MINI_LLAMA_RESULTS.exists():
        print(f"(No Mini-Llama results at {MINI_LLAMA_RESULTS}; run therapml.phase_4.trainMMLU to compare.)")
        return
    with open(MINI_LLAMA_RESULTS) as f:
        mini = json.load(f)["mmlu"]

    print("=" * 75)
    print(f"  {label} vs Mini-Llama (letter / cloze accuracy)")
    print("=" * 75)
    print(f"{'Subject':<22} | {'Qwen letter':>11} | {'Mini letter':>11} | {'Qwen cloze':>10} | {'Mini cloze':>10}")
    print("-" * 75)
    for name, q in qwen_results.items():
        m = mini.get(name)
        if m is None:
            continue
        print(f"{name:<22} | {100 * q['letter_accuracy']:>10.1f}% | {100 * m['letter_accuracy']:>10.1f}% | "
              f"{100 * q['cloze_accuracy']:>9.1f}% | {100 * m['cloze_accuracy']:>9.1f}%")
    print("=" * 75 + "\n")


# =============================================================================
# 5. Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Evaluate Qwen3-8B on the 3-subject MMLU subset.")
    parser.add_argument("--model", default=MODEL_ID, help="HF model id or path to a saved model directory")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--shots", type=int, default=0, choices=range(0, 6),
                        help="few-shot examples from the dev split (0 = same zero-shot setup as Mini-Llama)")
    args = parser.parse_args()

    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    tokenizer, model = load_model(args.model, args.dtype)
    print(f"Total model parameters: {sum(p.numel() for p in model.parameters()):,}")

    print(f"\nRunning {args.shots}-shot MMLU evaluation on:",
          ", ".join(f"{k} ({v})" for k, v in EVAL_SUBJECTS.items()))
    t0 = time.perf_counter()
    results = evaluate_mmlu(model, tokenizer, args.shots)
    print(f"Evaluation took {time.perf_counter() - t0:.1f}s")

    print_mmlu_results(results, setting="zero-shot" if args.shots == 0 else f"{args.shots}-shot")
    print_comparison(results, label=f"{args.model} ({args.shots}-shot)")


if __name__ == "__main__":
    main()
