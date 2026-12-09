"""
Post-Training INT8 Quantization Analysis for Mini-Llama
======================================================

Measures on a trained Mini-Llama checkpoint (TinyShakespeare):
  1. Model size reduction (bytes in state_dict, counting tied weights once).
  2. Validation-set perplexity change (FP32 vs. INT8).
  3. Inference speed change (forward-pass latency/throughput and KV-cached decoding).
"""

import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from therapml.phase_3.decode_strategies import decode
from therapml.phase_2.part_2.miniLLaMa import MiniLlama
from therapml.phase_3.quantization import quantize_model_int8
from therapml.phase_2.part_1.tokenizer import BasicTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "tests" / "fixtures" / "tinyshakespeare.txt"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "mini_llama_new_trained.pt"
FALLBACK_CHECKPOINT = PROJECT_ROOT / "mini_llama_trained.pt"
DEFAULT_TOKENIZER = PROJECT_ROOT / "bpe_1000.model"


def state_dict_bytes(model: torch.nn.Module) -> int:
    """Total bytes of all unique tensors in model.state_dict() (counts tied weights once)."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for tensor in model.state_dict().values():
        key = (tensor.data_ptr(), tensor.numel())
        if key not in seen:
            seen.add(key)
            total += tensor.numel() * tensor.element_size()
    return total


def infer_config_from_state_dict(state_dict: dict[str, torch.Tensor]) -> dict:
    """Infer MiniLlama constructor config from a raw checkpoint state_dict."""
    vocab_size, d_model = state_dict["token_embeddings.weight"].shape
    layer_indices = {
        int(k.split(".")[1])
        for k in state_dict
        if k.startswith("layers.") and k.split(".")[1].isdigit()
    }
    num_layers = len(layer_indices)
    num_heads = 8
    head_dim = d_model // num_heads
    kv_dim = state_dict["layers.0.attn.k_proj.weight"].shape[0]
    num_kv_heads = kv_dim // head_dim
    d_ff = state_dict["layers.0.ffn.w1.weight"].shape[0]
    return {
        "vocab_size": vocab_size,
        "context_length": 128,
        "d_model": d_model,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "d_ff": d_ff,
        "rope_theta": 10000.0,
        "tie_weights": True,
        "use_MHA_GELU": False,
    }


def load_trained_model(checkpoint_path: Path, device: str) -> MiniLlama:
    """Load a trained MiniLlama checkpoint onto `device` in eval mode."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        config = ckpt["config"]
        state_dict = ckpt["model_state_dict"]
    else:
        config = infer_config_from_state_dict(ckpt)
        state_dict = ckpt

    model = MiniLlama(**config).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_validation_tokens(data_path: Path, tokenizer_path: Path, device: str) -> torch.Tensor:
    """Encode TinyShakespeare and return the 10% validation split as a 1-D tensor."""
    raw_text = data_path.read_text(encoding="utf-8")
    tokenizer = BasicTokenizer(device=device)
    tokenizer.load(str(tokenizer_path))
    all_tokens = tokenizer.encode(raw_text)
    split_idx = int(0.9 * len(all_tokens))
    return torch.tensor(all_tokens[split_idx:], dtype=torch.long, device=device)


@torch.no_grad()
def evaluate_perplexity(
    model: torch.nn.Module,
    val_tokens: torch.Tensor,
    context_length: int,
    batch_size: int = 16,
) -> float:
    """Compute validation perplexity over non-overlapping context_length chunks."""
    num_chunks = (len(val_tokens) - 1) // context_length
    usable = num_chunks * context_length
    x_all = val_tokens[:usable].view(num_chunks, context_length)
    y_all = val_tokens[1 : usable + 1].view(num_chunks, context_length)

    total_loss = 0.0
    total_tokens = 0
    for start in range(0, num_chunks, batch_size):
        xb = x_all[start : start + batch_size]
        yb = y_all[start : start + batch_size]
        logits = model(xb)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="sum")
        total_loss += float(loss.item())
        total_tokens += yb.numel()

    return math.exp(total_loss / total_tokens)


@torch.no_grad()
def benchmark_forward(
    model: torch.nn.Module,
    vocab_size: int,
    context_length: int,
    device: str,
    batch_size: int = 8,
    n_warmup: int = 5,
    n_iter: int = 30,
) -> tuple[float, float]:
    """Return (avg_latency_ms, tokens_per_sec) for batched forward passes."""
    x = torch.randint(0, vocab_size, (batch_size, context_length), device=device)
    for _ in range(n_warmup):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iter):
        model(x)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    avg_ms = (elapsed / n_iter) * 1e3
    tok_per_sec = (n_iter * batch_size * context_length) / elapsed
    return avg_ms, tok_per_sec


@torch.no_grad()
def benchmark_decode(
    model: torch.nn.Module,
    context_length: int,
    device: str,
    n_new: int = 64,
    n_iter: int = 5,
) -> float:
    """Return KV-cached greedy decoding throughput (tokens/sec)."""
    prompt = [1, 2, 3, 4, 5]
    # Warmup
    decode(model, prompt, 8, temperature=0.0, context_length=context_length, use_kv_cache=True)
    if device == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(n_iter):
        decode(model, prompt, n_new, temperature=0.0, context_length=context_length, use_kv_cache=True)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return (n_iter * n_new) / elapsed


def run_analysis():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.exists() else FALLBACK_CHECKPOINT
    print(f"Device     : {device}")
    print(f"Checkpoint : {ckpt_path.name}")
    print(f"Tokenizer  : {DEFAULT_TOKENIZER.name}")

    fp32_model = load_trained_model(ckpt_path, device)
    int8_model = quantize_model_int8(fp32_model).to(device).eval()

    val_tokens = load_validation_tokens(DATA_PATH, DEFAULT_TOKENIZER, device)
    ctx_len = fp32_model.context_length
    vocab_size = fp32_model.token_embeddings.weight.shape[0]

    # 1. Model size reduction
    fp32_bytes = state_dict_bytes(fp32_model)
    int8_bytes = state_dict_bytes(int8_model)
    saved_bytes = fp32_bytes - int8_bytes
    size_ratio = fp32_bytes / int8_bytes

    # 2. Validation perplexity
    fp32_ppl = evaluate_perplexity(fp32_model, val_tokens, ctx_len)
    int8_ppl = evaluate_perplexity(int8_model, val_tokens, ctx_len)
    ppl_diff = int8_ppl - fp32_ppl
    ppl_pct = (ppl_diff / fp32_ppl) * 100.0

    # 3. Inference speed
    fp32_ms, fp32_tok_s = benchmark_forward(fp32_model, vocab_size, ctx_len, device)
    int8_ms, int8_tok_s = benchmark_forward(int8_model, vocab_size, ctx_len, device)
    fp32_dec_s = benchmark_decode(fp32_model, ctx_len, device)
    int8_dec_s = benchmark_decode(int8_model, ctx_len, device)

    print("\n" + "=" * 68)
    print("  MINI-LLAMA INT8 QUANTIZATION ANALYSIS")
    print("=" * 68)
    print(f"  1. Model Size:")
    print(f"     FP32 : {fp32_bytes:>12,} B ({fp32_bytes / 1e6:.2f} MB)")
    print(f"     INT8 : {int8_bytes:>12,} B ({int8_bytes / 1e6:.2f} MB)")
    print(f"     Saved: {saved_bytes:>12,} B ({size_ratio:.2f}x smaller)")
    print("-" * 68)
    print(f"  2. Validation Perplexity ({len(val_tokens):,} tokens):")
    print(f"     FP32 : {fp32_ppl:>10.4f}")
    print(f"     INT8 : {int8_ppl:>10.4f}  (delta = {ppl_diff:+.4f}, {ppl_pct:+.2f}%)")
    print("-" * 68)
    print(f"  3. Inference Speed:")
    print(f"     Forward (8x{ctx_len}) FP32 : {fp32_ms:>6.2f} ms/iter ({fp32_tok_s:>10,.0f} tok/s)")
    print(f"     Forward (8x{ctx_len}) INT8 : {int8_ms:>6.2f} ms/iter ({int8_tok_s:>10,.0f} tok/s, {int8_ms / fp32_ms:.2f}x latency)")
    print(f"     KV-Decode (64 tok) FP32: {fp32_dec_s:>10,.1f} tok/s")
    print(f"     KV-Decode (64 tok) INT8: {int8_dec_s:>10,.1f} tok/s ({int8_dec_s / fp32_dec_s:.2f}x)")
    print("=" * 68)


if __name__ == "__main__":
    run_analysis()
