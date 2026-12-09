# =============================================================================
# PURPOSE OF THIS SCRIPT
# -----------------------------------------------------------------------------
# Train a BPE tokenizer and a Mini-Llama language model from scratch on the
# MMLU dataset, then evaluate that model on a 3-subject subset of the MMLU
# benchmark:
#     - Computer Science  (MMLU subject: college_computer_science)
#     - Elementary Math   (MMLU subject: elementary_mathematics)
#     - Jurisprudence     (MMLU subject: jurisprudence)
#
# It follows the same training sequence as therapml/phase_2/part_2/trainLLM.py:
#   device selection -> data prep + tokenizer training -> model instantiation
#   -> mixed-precision speed benchmark -> AdamW (MyAdam) + GradScaler
#   -> warmup + cosine LR loop with grad clipping, periodic val loss / samples
#   -> checkpoint save
# and then adds an MMLU evaluation step at the end.
#
# Data split (no test leakage):
#   * Training corpus = MMLU `auxiliary_train` (99,842 multiple-choice questions
#     drawn from ARC, OBQA, RACE and MCTest) + the `dev` and `validation`
#     splits of the 3 target subjects, all formatted as MMLU prompts with the
#     answer letter appended.
#   * Evaluation      = the `test` split of the 3 target subjects (never trained on).
#
# Evaluation methods (zero-shot, log-likelihood based, no generation):
#   1. Letter scoring: compare log P(" A" | prompt), ..., log P(" D" | prompt)
#      -- the standard MMLU protocol.
#   2. Cloze scoring : compare the length-normalised log-likelihood of each
#      answer's full text -- often more informative for tiny models.
# Random-guess baseline is 25%.
#
# The dataset is downloaded straight from the Hugging Face Hub (cais/mmlu)
# as parquet files via huggingface_hub, and cached in ~/.cache/huggingface.
#
# Usage (from the project root):
#     .venv/bin/python -m therapml.phase_4.trainMMLU
# =============================================================================

import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

# Import our custom components
from therapml.phase_2.part_2.miniLLaMa import MiniLlama
from therapml.phase_1.part_2.adamw import MyAdam
from therapml.phase_2.part_1.tokenizer import BasicTokenizer

# Reuse the shared training helpers from the original training script
from therapml.phase_2.part_2.trainLLM import (
    get_learning_rate,
    generate_sample,
    compare_training_speed,
)

# Optional Weights & Biases logger
try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False


# =============================================================================
# 1. Configuration & Hyperparameters
# =============================================================================

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_PATH = PROJECT_ROOT / "mini_llama_mmlu_trained.pt"
TOKENIZER_PREFIX = PROJECT_ROOT / "bpe_mmlu_4096"
RESULTS_PATH = PROJECT_ROOT / "bench_results" / "mmlu_mini_llama.json"

# MMLU dataset
MMLU_REPO = "cais/mmlu"
EVAL_SUBJECTS = {                       # display name -> MMLU config name
    "Computer Science": "college_computer_science",
    "Elementary Math": "elementary_mathematics",
    "Jurisprudence": "jurisprudence",
}
CHOICE_LETTERS = ["A", "B", "C", "D"]
EXAMPLE_SEPARATOR = "\n\n"             # Separates training examples in the corpus
MAX_CORPUS_CHARS = None                 # Optional cap on training corpus size (None = use all ~165M chars)
IN_DOMAIN_REPEATS = 5                   # Up-sample the (small) dev/val splits of the target subjects
TOKENIZER_TRAIN_CHARS = 2_000_000       # Characters sampled from the corpus to learn BPE merges
ENCODE_CHUNK_CHARS = 4_000_000          # Corpus is encoded in chunks of this size to bound GPU memory
SEED = 1337

# Model Architecture (slightly larger than trainLLM.py: MMLU prompts are long)
VOCAB_SIZE = 4096          # 256 raw bytes + 3836 merges + 4 specials
CONTEXT_LENGTH = 512       # Maximum sequence length (tokens per sample)
D_MODEL = 384              # Embedding / hidden representation dimension
NUM_LAYERS = 12             # Number of stacked Transformer blocks
NUM_HEADS = 8              # Number of query attention heads
NUM_KV_HEADS = 2           # Number of key/value heads for Grouped Query Attention (4:1 ratio)
D_FF = 1024                # Hidden dimension for the SwiGLU Feed-Forward Network
ROPE_THETA = 10000.0       # Base frequency for Rotary Positional Embeddings

# Training Parameters
BATCH_SIZE = 16             # Sequences per micro-batch (small: the GPU is shared, ~4 GB free)
GRAD_ACCUM_STEPS = 1       # Micro-batches per optimizer step -> effective batch = 32 sequences
TOTAL_STEPS = 10_000         # Total optimization steps
MAX_LR = 1e-3              # Peak learning rate reached at end of warmup
MIN_LR = 1e-4              # Minimum learning rate at end of cosine decay
WARMUP_FRAC = 0.1          # 10% of total steps for linear warmup
WEIGHT_DECAY = 0.01        # Decoupled weight decay for AdamW
MAX_NORM = 1.0             # Maximum gradient L2 norm for clipping
ANSWER_LOSS_WEIGHT = 10.0  # Up-weight the answer token in the LM cross-entropy loss
CHOICE_LOSS_WEIGHT = 2.0   # Weight for 4-way contrastive cross-entropy over {A, B, C, D}

# Evaluation and Logging Intervals
EVAL_INTERVAL = 250        # Evaluate validation loss every 250 steps
EVAL_STEPS = 20            # Number of batches to average for validation loss
SAMPLE_INTERVAL = 1000     # Generate sample text every 1000 steps
BENCHMARK_SPEED = False     # Run FP32 vs mixed-precision speed comparison before training
USE_WANDB = False          # Set to True to log to Weights & Biases (if installed and logged in)


# =============================================================================
# 2. MMLU Download & Prompt Formatting
# =============================================================================

def load_mmlu_split(config: str, split: str) -> pd.DataFrame:
    """Downloads (or reads from the HF cache) one MMLU parquet split."""
    if config == "auxiliary_train":
        filename = "all/auxiliary_train-00000-of-00001.parquet"
    else:
        filename = f"{config}/{split}-00000-of-00001.parquet"
    local_path = hf_hub_download(MMLU_REPO, filename, repo_type="dataset")
    return pd.read_parquet(local_path)


def format_prompt(question: str, choices) -> str:
    """MMLU-style prompt, ending right before the answer letter."""
    lines = [f"Question: {question.strip()}"]
    for letter, choice in zip(CHOICE_LETTERS, choices):
        lines.append(f"{letter}. {str(choice).strip()}")
    lines.append("Answer:")
    return "\n".join(lines)


def format_example(question: str, choices, answer: int) -> str:
    """Full training example: prompt followed by the correct answer letter."""
    return f"{format_prompt(question, choices)} {CHOICE_LETTERS[answer]}"


# =============================================================================
# 3. Dataset Preparation (corpus -> tokenizer -> token tensors)
# =============================================================================

def encode_examples_batched(examples: list[str], tokenizer: BasicTokenizer, chunk_chars: int) -> list[list[int]]:
    """
    Encode a list of formatted examples on GPU in large chunks using '\\x00' as
    a lossless delimiter (byte 0 never appears in MMLU merges).
    """
    assert all(0 not in pair for pair in tokenizer.merges), "Byte 0 must not be merged"
    encoded_examples: list[list[int]] = []
    batch_strs: list[str] = []
    batch_len = 0

    def flush_batch() -> None:
        if not batch_strs:
            return
        joined = "\x00".join(s.replace("\x00", "") for s in batch_strs)
        flat_ids = tokenizer.encode(joined)
        cur: list[int] = []
        for tid in flat_ids:
            if tid == 0:
                encoded_examples.append(cur)
                cur = []
            else:
                cur.append(tid)
        encoded_examples.append(cur)

    for ex in examples:
        batch_strs.append(ex)
        batch_len += len(ex) + 1
        if batch_len >= chunk_chars:
            flush_batch()
            batch_strs.clear()
            batch_len = 0
    flush_batch()
    return encoded_examples


def pack_examples(
    example_ids: list[list[int]],
    example_answers: list[int],
    row_len: int,
    pad_id: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Boundary-aligned packing: pack complete examples into fixed-length rows of
    `row_len` (= CONTEXT_LENGTH + 1), padding only the unused tail of each row.
    Also returns `answer_labels` of shape (num_rows, row_len - 1) with -1 at
    non-answer positions and 0..3 at each example's answer-token target in y.
    """
    rows: list[list[int]] = []
    ans_rows: list[list[int]] = []
    current: list[int] = []
    current_ans = [-1] * (row_len - 1)

    def flush_current() -> None:
        nonlocal current, current_ans
        if current:
            rows.append(current + [pad_id] * (row_len - len(current)))
            ans_rows.append(current_ans)
            current = []
            current_ans = [-1] * (row_len - 1)

    for ex, ans in zip(example_ids, example_answers):
        if len(ex) > row_len:
            flush_current()
            rows.append(ex[-row_len:])
            ans_row = [-1] * (row_len - 1)
            ans_row[row_len - 2] = ans  # last token of ex is predicted at y[row_len - 2]
            ans_rows.append(ans_row)
        else:
            if len(current) + len(ex) > row_len:
                flush_current()
            offset = len(current)
            current.extend(ex)
            if len(ex) >= 2:
                current_ans[offset + len(ex) - 2] = ans

    flush_current()
    return torch.tensor(rows, dtype=torch.long), torch.tensor(ans_rows, dtype=torch.int8)


def get_packed_batch(
    packed_data: torch.Tensor,
    answer_labels: torch.Tensor,
    batch_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample `batch_size` packed rows and return (x, y, ans_labels) on `device`."""
    row_indices = torch.randint(low=0, high=packed_data.size(0), size=(batch_size,))
    batch = packed_data[row_indices].to(device)
    ans = answer_labels[row_indices].to(device)
    return batch[:, :-1], batch[:, 1:], ans


def compute_mmlu_loss(
    logits: torch.Tensor,
    y_batch: torch.Tensor,
    ans_labels: torch.Tensor,
    choice_token_ids: torch.Tensor,
    pad_id: int,
) -> torch.Tensor:
    """
    Hybrid MMLU loss:
      1. Answer-weighted LM cross-entropy (valid tokens weight=1.0, answer token weight=ANSWER_LOSS_WEIGHT).
      2. 4-way choice-contrastive cross-entropy over {A, B, C, D} logits at answer positions.
    """
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = y_batch.reshape(-1)
    flat_ans = ans_labels.reshape(-1)

    per_tok_loss = F.cross_entropy(flat_logits, flat_targets, reduction="none")
    valid_mask = flat_targets != pad_id
    is_answer = flat_ans >= 0

    tok_weights = torch.where(is_answer, ANSWER_LOSS_WEIGHT, 1.0) * valid_mask.to(logits.dtype)
    lm_loss = (per_tok_loss * tok_weights).sum() / tok_weights.sum().clamp(min=1.0)

    if is_answer.any():
        choice_logits = flat_logits[is_answer][:, choice_token_ids]
        choice_loss = F.cross_entropy(choice_logits, flat_ans[is_answer].long())
        return lm_loss + CHOICE_LOSS_WEIGHT * choice_loss
    return lm_loss


def prepare_data(vocab_size: int, device: str):
    """
    Downloads MMLU, builds the training corpus, trains a BasicTokenizer on it,
    and packs encoded examples at question boundaries into train/val tensors.
    """
    rng = random.Random(SEED)

    # ── Download ────────────────────────────────────────────────────────────
    print(f"Downloading MMLU ({MMLU_REPO}) from the Hugging Face Hub...")
    aux_df = load_mmlu_split("auxiliary_train", "train")
    print(f"  auxiliary_train: {len(aux_df):,} questions")

    in_domain_frames = []
    for name, config in EVAL_SUBJECTS.items():
        for split in ("dev", "validation"):
            df = load_mmlu_split(config, split)
            in_domain_frames.append(df)
            print(f"  {config}/{split}: {len(df)} questions")
    in_domain_df = pd.concat(in_domain_frames, ignore_index=True)

    # ── Build corpus (every example starts with EXAMPLE_SEPARATOR to match eval) ──
    paired_examples = [
        (EXAMPLE_SEPARATOR + format_example(r.question, r.choices, int(r.answer)), int(r.answer))
        for r in aux_df.itertuples()
    ]
    in_domain_pairs = [
        (EXAMPLE_SEPARATOR + format_example(r.question, r.choices, int(r.answer)), int(r.answer))
        for r in in_domain_df.itertuples()
    ]
    paired_examples.extend(in_domain_pairs * IN_DOMAIN_REPEATS)
    rng.shuffle(paired_examples)

    if MAX_CORPUS_CHARS is not None:
        trimmed, total_c = [], 0
        for ex, ans in paired_examples:
            if total_c + len(ex) > MAX_CORPUS_CHARS and trimmed:
                break
            trimmed.append((ex, ans))
            total_c += len(ex)
        paired_examples = trimmed
    examples = [ex for ex, _ in paired_examples]
    answers = [ans for _, ans in paired_examples]
    total_chars = sum(len(ex) for ex in examples)
    print(f"Built corpus of {len(examples):,} examples / {total_chars:,} characters.")

    # ── Train BPE tokenizer ─────────────────────────────────────────────────
    print("Training BPE tokenizer...")
    special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
    tokenizer = BasicTokenizer(device=device)

    sample_examples, n_chars = [], 0
    for ex in rng.sample(examples, len(examples)):
        sample_examples.append(ex)
        n_chars += len(ex)
        if n_chars >= TOKENIZER_TRAIN_CHARS:
            break
    train_slice = "".join(sample_examples)

    t0 = time.perf_counter()
    tokenizer.train(train_slice, vocab_size=vocab_size, special_tokens=special_tokens)
    print(f"Tokenizer trained with vocab size: {len(tokenizer.vocab)} ({time.perf_counter() - t0:.1f}s)")
    tokenizer.save(str(TOKENIZER_PREFIX))
    print(f"Tokenizer saved to: {TOKENIZER_PREFIX}.model")

    # ── Encode & Boundary-Align Pack ────────────────────────────────────────
    print("Encoding and packing examples at question boundaries...")
    t0 = time.perf_counter()
    encoded_examples = encode_examples_batched(examples, tokenizer, ENCODE_CHUNK_CHARS)
    total_real_tokens = sum(len(ex) for ex in encoded_examples)
    print(
        f"Encoded {len(encoded_examples):,} examples -> {total_real_tokens:,} tokens "
        f"({total_chars / total_real_tokens:.2f} chars/token, {time.perf_counter() - t0:.1f}s)"
    )

    split_idx = int(0.9 * len(encoded_examples))
    pad_id = tokenizer.special_tokens["<PAD>"]
    row_len = CONTEXT_LENGTH + 1
    train_packed, train_ans = pack_examples(encoded_examples[:split_idx], answers[:split_idx], row_len, pad_id)
    val_packed, val_ans = pack_examples(encoded_examples[split_idx:], answers[split_idx:], row_len, pad_id)

    train_real = int((train_packed != pad_id).sum().item())
    val_real = int((val_packed != pad_id).sum().item())
    print(
        f"Train packed: {train_packed.size(0):,} rows x {row_len} "
        f"({100.0 * train_real / train_packed.numel():.1f}% real tokens)"
    )
    print(
        f"Val packed:   {val_packed.size(0):,} rows x {row_len} "
        f"({100.0 * val_real / val_packed.numel():.1f}% real tokens)"
    )

    return tokenizer, train_packed, train_ans, val_packed, val_ans


# =============================================================================
# 4. MMLU Evaluation (log-likelihood scoring)
# =============================================================================

@torch.no_grad()
def continuation_logprob(model: nn.Module, prompt_ids: list[int], cont_ids: list[int],
                         context_length: int, device: str) -> float:
    """
    Sum of log P(cont_ids | prompt_ids). If the sequence is longer than the
    context window, the prompt is truncated from the LEFT so that the end of the
    question, the options and "Answer:" are always visible to the model.
    """
    max_prompt = context_length - len(cont_ids)
    prompt_ids = prompt_ids[-max_prompt:]
    ids = prompt_ids + cont_ids
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    logits = model(x)[0].float()                      # (seq-1, vocab)
    log_probs = F.log_softmax(logits, dim=-1)
    start = len(prompt_ids) - 1                       # position that predicts cont_ids[0]
    targets = torch.tensor(cont_ids, dtype=torch.long, device=device)
    picked = log_probs[start:start + len(cont_ids)].gather(1, targets[:, None])
    return float(picked.sum().item())


def evaluate_mmlu(model: nn.Module, tokenizer: BasicTokenizer, context_length: int, device: str) -> dict:
    """Zero-shot evaluation on the test split of each subject in EVAL_SUBJECTS."""
    model.eval()
    letter_ids = [tokenizer.encode(f" {letter}") for letter in CHOICE_LETTERS]

    results = {}
    for name, config in EVAL_SUBJECTS.items():
        test_df = load_mmlu_split(config, "test")
        letter_correct = cloze_correct = 0
        letter_preds = Counter()
        truncated = 0

        for row in test_df.itertuples():
            answer = int(row.answer)
            # Same leading separator the model saw before every example during training
            prompt_ids = tokenizer.encode(EXAMPLE_SEPARATOR + format_prompt(row.question, row.choices))
            if len(prompt_ids) + 1 > context_length:
                truncated += 1

            # 1) Letter scoring: which of " A".." D" is most likely after "Answer:"
            letter_scores = [continuation_logprob(model, prompt_ids, ids, context_length, device)
                             for ids in letter_ids]
            letter_pred = max(range(4), key=lambda i: letter_scores[i])
            letter_preds[CHOICE_LETTERS[letter_pred]] += 1
            letter_correct += int(letter_pred == answer)

            # 2) Cloze scoring: length-normalised log-likelihood of each choice's text
            cloze_scores = []
            for choice in row.choices:
                cont = tokenizer.encode(f" {str(choice).strip()}") or [tokenizer.encode(" ")[0]]
                cont = cont[: context_length // 2]
                lp = continuation_logprob(model, prompt_ids, cont, context_length, device)
                cloze_scores.append(lp / len(cont))
            cloze_pred = max(range(4), key=lambda i: cloze_scores[i])
            cloze_correct += int(cloze_pred == answer)

        n = len(test_df)
        results[name] = {
            "mmlu_config": config,
            "num_questions": n,
            "letter_accuracy": letter_correct / n,
            "cloze_accuracy": cloze_correct / n,
            "letter_prediction_distribution": {k: letter_preds.get(k, 0) for k in CHOICE_LETTERS},
            "gold_answer_distribution": {CHOICE_LETTERS[k]: int(v) for k, v in
                                         sorted(Counter(test_df.answer.astype(int)).items())},
            "prompts_truncated": truncated,
        }

    # Micro-average over all questions
    total = sum(r["num_questions"] for r in results.values())
    results["Overall (micro-avg)"] = {
        "num_questions": total,
        "letter_accuracy": sum(r["letter_accuracy"] * r["num_questions"] for r in results.values()) / total,
        "cloze_accuracy": sum(r["cloze_accuracy"] * r["num_questions"] for r in results.values()) / total,
    }
    return results


def print_mmlu_results(results: dict, setting: str = "zero-shot"):
    print("\n" + "=" * 75)
    print(f"  MMLU EVALUATION ({setting}, test split) -- random baseline = 25.0%")
    print("=" * 75)
    print(f"{'Subject':<22} | {'N':>5} | {'Letter Acc':>10} | {'Cloze Acc':>10} | {'Letter preds (A/B/C/D)':<22}")
    print("-" * 75)
    for name, r in results.items():
        dist = r.get("letter_prediction_distribution")
        dist_str = "/".join(str(dist[k]) for k in CHOICE_LETTERS) if dist else ""
        print(f"{name:<22} | {r['num_questions']:>5} | {100 * r['letter_accuracy']:>9.1f}% | "
              f"{100 * r['cloze_accuracy']:>9.1f}% | {dist_str:<22}")
    print("=" * 75 + "\n")


# =============================================================================
# 5. Training
# =============================================================================

def train():
    torch.manual_seed(SEED)

    # ── 1. Device Selection ──────────────────────────────────────────────────
    if torch.cuda.is_available():
        device = "cuda"
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        use_scaler = (amp_dtype == torch.float16)  # FP16 needs GradScaler to prevent underflow
    else:
        device = "cpu"
        amp_dtype = torch.bfloat16
        use_scaler = False

    print(f"Using device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"Autocast Dtype: {amp_dtype}")

    # ── 2. Data Preparation ──────────────────────────────────────────────────
    tokenizer, train_packed, train_ans, val_packed, val_ans = prepare_data(vocab_size=VOCAB_SIZE, device=device)
    pad_id = tokenizer.special_tokens["<PAD>"]
    choice_token_ids = torch.tensor(
        [tokenizer.encode(f" {letter}")[-1] for letter in CHOICE_LETTERS],
        dtype=torch.long,
        device=device,
    )
    if device == "cuda":
        torch.cuda.empty_cache()  # release tokenizer-encoding scratch memory before training

    # ── 3. Model Instantiation ───────────────────────────────────────────────
    print("\nInstantiating MiniLlama model...")
    model = MiniLlama(
        vocab_size=VOCAB_SIZE,
        context_length=CONTEXT_LENGTH,
        d_model=D_MODEL,
        num_layers=NUM_LAYERS,
        num_heads=NUM_HEADS,
        num_kv_heads=NUM_KV_HEADS,
        d_ff=D_FF,
        rope_theta=ROPE_THETA,
        tie_weights=True,  # Weight tying between embedding and output head
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total model parameters: {total_params:,}")

    # ── 4. Mixed-Precision Speed Benchmark ────────────────────────────────────
    if BENCHMARK_SPEED:
        compare_training_speed(
            model=model,
            data=train_packed.reshape(-1),
            context_length=CONTEXT_LENGTH,
            batch_size=BATCH_SIZE,
            device=device,
            num_steps=15,
        )

    # ── 5. Optimizer, Scaler, and W&B Logging ─────────────────────────────────
    optimizer = MyAdam(
        model.parameters(),
        lr=MIN_LR,
        betas=(0.9, 0.95),
        eps=1e-8,
        weight_decay=WEIGHT_DECAY,
    )
    scaler = torch.amp.GradScaler(device, enabled=use_scaler)

    if USE_WANDB and HAS_WANDB:
        wandb.init(
            project="mini-llama-mmlu",
            config={
                "vocab_size": VOCAB_SIZE,
                "context_length": CONTEXT_LENGTH,
                "d_model": D_MODEL,
                "num_layers": NUM_LAYERS,
                "num_heads": NUM_HEADS,
                "num_kv_heads": NUM_KV_HEADS,
                "d_ff": D_FF,
                "batch_size": BATCH_SIZE,
                "grad_accum_steps": GRAD_ACCUM_STEPS,
                "total_steps": TOTAL_STEPS,
                "max_lr": MAX_LR,
                "min_lr": MIN_LR,
                "max_norm": MAX_NORM,
            },
        )
        print("Logged in to Weights & Biases (W&B).")

    # ── 6. Optimization Loop ─────────────────────────────────────────────────
    print("\nStarting Training Loop...")
    print(f"{'Step':<7} | {'Train Loss':<12} | {'Val Loss':<10} | {'Perplexity':<12} | {'Grad Norm':<10} | {'LR':<10}")
    print("-" * 75)

    model.train()
    start_time = time.perf_counter()

    for step in range(1, TOTAL_STEPS + 1):
        # 1. Update Learning Rate according to Warmup + Cosine schedule
        current_lr = get_learning_rate(step=step, max_steps=TOTAL_STEPS, max_lr=MAX_LR,
                                       min_lr=MIN_LR, warmup_frac=WARMUP_FRAC)
        for param_group in optimizer.param_groups:
            param_group["lr"] = current_lr

        # 2. Reset gradients
        optimizer.zero_grad()

        # 3-5. Gradient accumulation over GRAD_ACCUM_STEPS micro-batches:
        #      sample batch -> autocast forward -> scaled backward (loss / GRAD_ACCUM_STEPS)
        accum_loss = 0.0
        for _ in range(GRAD_ACCUM_STEPS):
            x_batch, y_batch, ans_batch = get_packed_batch(train_packed, train_ans, BATCH_SIZE, device)
            with torch.autocast(device_type=device, dtype=amp_dtype):
                logits = model(x_batch)
                micro_loss = compute_mmlu_loss(logits, y_batch, ans_batch, choice_token_ids, pad_id)
            scaler.scale(micro_loss / GRAD_ACCUM_STEPS).backward()
            accum_loss += micro_loss.item() / GRAD_ACCUM_STEPS
        loss = torch.tensor(accum_loss)

        # 6. Unscale gradients before clipping
        scaler.unscale_(optimizer)

        # 7. Gradient Clipping
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=MAX_NORM).item())

        # 8. Optimizer step & update scaler
        scaler.step(optimizer)
        scaler.update()

        # ── Periodic Validation Evaluation ───────────────────────────────────
        if step % EVAL_INTERVAL == 0 or step == TOTAL_STEPS:
            model.eval()
            val_losses = []
            with torch.no_grad():
                for _ in range(EVAL_STEPS):
                    x_val, y_val, ans_val = get_packed_batch(val_packed, val_ans, BATCH_SIZE, device)
                    with torch.autocast(device_type=device, dtype=amp_dtype):
                        v_logits = model(x_val)
                        v_loss = compute_mmlu_loss(v_logits, y_val, ans_val, choice_token_ids, pad_id)
                    val_losses.append(v_loss.item())

            avg_val_loss = sum(val_losses) / len(val_losses)
            perplexity = math.exp(avg_val_loss)
            print(
                f"{step:<7} | {loss.item():<12.4f} | {avg_val_loss:<10.4f} | "
                f"{perplexity:<12.2f} | {grad_norm:<10.4f} | {current_lr:<10.2e}"
            )
            if USE_WANDB and HAS_WANDB:
                wandb.log({"step": step, "train_loss": loss.item(), "val_loss": avg_val_loss,
                           "perplexity": perplexity, "grad_norm": grad_norm, "learning_rate": current_lr})
            model.train()

        # ── Periodic Text Generation Sample ──────────────────────────────────
        if step % SAMPLE_INTERVAL == 0 or step == TOTAL_STEPS:
            sample_prompt = "Question: What is the capital of France?\nA."
            generated_text = generate_sample(
                model=model,
                tokenizer=tokenizer,
                prompt=sample_prompt,
                max_new_tokens=40,
                temperture=0.8,
                context_length=CONTEXT_LENGTH,
                device=device,
            )
            print(f"\n[Step {step} Generated Sample]:\n{generated_text}\n")
            if USE_WANDB and HAS_WANDB:
                wandb.log({"step": step, "sample_text": generated_text})
            model.train()

    elapsed_total = time.perf_counter() - start_time
    print("-" * 75)
    print(f"Training completed in {elapsed_total:.2f} seconds ({TOTAL_STEPS / elapsed_total:.1f} steps/sec).")

    # Save trained checkpoint
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Model checkpoint saved to: {CHECKPOINT_PATH}")

    # ── 7. MMLU Evaluation (3 subjects) ──────────────────────────────────────
    print("\nRunning MMLU evaluation on:", ", ".join(f"{k} ({v})" for k, v in EVAL_SUBJECTS.items()))
    t0 = time.perf_counter()
    results = evaluate_mmlu(model, tokenizer, CONTEXT_LENGTH, device)
    print(f"Evaluation took {time.perf_counter() - t0:.1f}s")
    print_mmlu_results(results)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump({
            "model": {"params": total_params, "vocab_size": VOCAB_SIZE, "context_length": CONTEXT_LENGTH,
                      "d_model": D_MODEL, "num_layers": NUM_LAYERS, "num_heads": NUM_HEADS,
                      "num_kv_heads": NUM_KV_HEADS, "d_ff": D_FF},
            "training": {"steps": TOTAL_STEPS, "batch_size": BATCH_SIZE, "grad_accum_steps": GRAD_ACCUM_STEPS,
                         "train_tokens": int((train_packed != pad_id).sum().item()),
                         "val_tokens": int((val_packed != pad_id).sum().item()),
                         "final_val_loss": avg_val_loss},
            "mmlu": results,
        }, f, indent=2)
    print(f"MMLU results saved to: {RESULTS_PATH}")

    if USE_WANDB and HAS_WANDB:
        wandb.log({f"mmlu/{k}/letter_acc": v["letter_accuracy"] for k, v in results.items()})
        wandb.finish()


if __name__ == "__main__":
    train()
