"""
Generate summaries for 10 random XLSum English test articles using Qwen3-8B,
score them with ROUGE-L and BLEU from therapml.phase_4.nlg_metrics, and save everything
to a JSON file.
"""

import json
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from therapml.phase_4.nlg_metrics import ROGUE_L, _tokenize, bleu


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "xlsum_english" / "english_test.jsonl"
OUTPUT_PATH = PROJECT_ROOT / "bench_results" / "xlsum_qwen3_8b_summaries.json"
MODEL_ID = "Qwen/Qwen3-8B"
NUM_SAMPLES = 10
SEED = 42


def sample_articles(jsonl_path: Path, n: int, seed: int) -> list[dict]:
    """Load all rows from jsonl_path and return n randomly sampled items."""
    with open(jsonl_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    rng = random.Random(seed)
    return rng.sample(rows, n)


@torch.inference_mode()
def generate_summary(model, tokenizer, text: str, max_new_tokens: int = 128) -> str:
    """Prompt Qwen3-8B (without thinking tokens) to summarize the given article text."""
    messages = [
        {
            "role": "system",
            "content": "Summarize the following news article concisely in 1 to 2 sentences.",
        },
        {"role": "user", "content": text},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=3584).to(model.device)
    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    gen_ids = output_ids[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(gen_ids, skip_special_tokens=True).strip()


def main():
    samples = sample_articles(DATA_PATH, NUM_SAMPLES, SEED)

    print(f"Loading {MODEL_ID} on CUDA...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    model.eval()

    records = []
    for idx, row in enumerate(samples, start=1):
        gen_summary = generate_summary(model, tokenizer, row["text"])
        records.append({
            "index": idx,
            "id": row.get("id"),
            "title": row.get("title"),
            "text": row["text"],
            "reference_summary": row["summary"],
            "generated_summary": gen_summary,
        })
        print(f"[{idx}/{NUM_SAMPLES}] Generated summary ({len(gen_summary)} chars)")

    # Save generated texts & summaries first
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"model": MODEL_ID, "seed": SEED, "samples": records}, f, indent=2, ensure_ascii=False)

    # Score with ROUGE-L and BLEU and update the same JSON file
    all_refs = []
    all_hyps = []
    for rec in records:
        ref = rec["reference_summary"]
        cand = rec["generated_summary"]
        rouge = ROGUE_L(ref, cand)
        ref_tok = _tokenize(ref)
        cand_tok = _tokenize(cand)
        sent_bleu = bleu([[ref_tok]], [cand_tok])

        rec["scores"] = {
            "rouge_l": rouge,
            "bleu": sent_bleu,
        }
        all_refs.append([ref_tok])
        all_hyps.append(cand_tok)

    corpus_bleu = bleu(all_refs, all_hyps)
    avg_rouge = {
        k: sum(r["scores"]["rouge_l"][k] for r in records) / len(records)
        for k in ("precision", "recall", "fmeasure")
    }

    output_payload = {
        "model": MODEL_ID,
        "seed": SEED,
        "num_samples": len(records),
        "aggregate_scores": {
            "rouge_l_avg": avg_rouge,
            "corpus_bleu": corpus_bleu,
        },
        "samples": records,
    }
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved summaries and scores to: {OUTPUT_PATH}")
    print(f"Avg ROUGE-L -> P: {avg_rouge['precision']:.4f}, R: {avg_rouge['recall']:.4f}, F1: {avg_rouge['fmeasure']:.4f}")
    print(f"Corpus BLEU -> {corpus_bleu:.4f}")


judge_prompt = """
Score the summaries of the provided text-generated summary pair and score the summaries based on the evaluation criteria
Evaluation dimensions (scored 1-5 each):
* Coherence — Is the text logically structured and readable?
* Informativeness — Does it contain relevant, accurate information?
* Faithfulness — Is it grounded in the source material (no hallucination)?
* Instruction Following — Does it address the actual instruction/question?

Output the judgement for each summaries as formatted json, follow this output schema:

{
  "coherence": {
    "reason": "Sentences flow logically and transitions are clear.",
    "score": 5
  },
  "informativeness": {
    "reason": "Captures the main event but omits the key outcome mentioned in the final paragraph.",
    "score": 3
  },
  "faithfulness": {
    "reason": "All stated facts directly match the source article with no invented details.",
    "score": 5
  },
  "instruction_following": {
    "reason": "Follows the summarization prompt and length constraint.",
    "score": 5
  }
}

"""

if __name__ == "__main__":
    main()
