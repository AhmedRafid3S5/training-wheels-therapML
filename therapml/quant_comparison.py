import gc
import json
import math
import os
import time
from dataclasses import dataclass

# Set allocator and Triton flags BEFORE importing torch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ["TRITON_DEFAULT_FP_FUSION"] = "1"

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

MODEL_ID = "Qwen/Qwen3-8B"
GPTQ_DIR = "./Qwen3-8B-autogptq-4bit"
AWQ_DIR = "./Qwen3-8B-autoawq-4bit"
DEVICE = "cuda:0"


@dataclass
class BenchResult:
    name: str
    perplexity: float
    decode_tok_per_sec: float
    ttft_ms: float
    peak_vram_gb: float
    quant_time_s: float = 0.0


def cleanup_gpu():
    """Free cached GPU memory. Callers must `del` their own model references first:
    deleting a function argument only drops the local name, not the caller's object."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.reset_peak_memory_stats()


def cast_bf16_to_fp16(module: torch.nn.Module):
    """Convert any bfloat16 params/buffers from Qwen3 config to float16 for INT4 kernels,
    leaving int32 packed weights and float32 RoPE inv_freq untouched."""
    for param in module.parameters():
        if param.dtype == torch.bfloat16:
            param.data = param.data.to(torch.float16)
    for buf in module.buffers():
        if buf.dtype == torch.bfloat16:
            buf.data = buf.data.to(torch.float16)
    if hasattr(module, "config") and module.config is not None:
        module.config.torch_dtype = torch.float16


def silence_sampling_warnings(model):
    """Clear default sampling flags in Qwen3 generation_config for greedy benchmarking."""
    for obj in (model, getattr(model, "model", None)):
        gen_cfg = getattr(obj, "generation_config", None)
        if gen_cfg is not None:
            gen_cfg.temperature = None
            gen_cfg.top_p = None
            gen_cfg.top_k = None


def patch_autogptq_triton_autotune():
    """AutoGPTQ's Triton autotuner stores `do_bench` results in a dict and picks the
    fastest config with min(). Newer Triton returns a *list* from do_bench(quantiles=...),
    while AutoGPTQ returns a *tuple* of infs for configs that hit OutOfResources.
    As soon as both appear in one tuning round (e.g. M=2048), min() raises
    "TypeError: '<' not supported between instances of 'list' and 'tuple'".
    Normalise every timing to a tuple so they compare cleanly."""
    from auto_gptq.nn_modules.triton_utils import custom_autotune

    autotuner = getattr(custom_autotune, "CustomizedTritonAutoTuner", None) or getattr(
        custom_autotune, "Autotuner"
    )
    if getattr(autotuner, "_bench_patched", False):
        return
    orig_bench = autotuner._bench

    def _bench(self, *args, **kwargs):
        r = orig_bench(self, *args, **kwargs)
        return tuple(r) if isinstance(r, (list, tuple)) else (float(r),)

    autotuner._bench = _bench
    autotuner._bench_patched = True


def _load_quant_time(out_dir: str) -> float:
    path = os.path.join(out_dir, "quant_time.json")
    if os.path.exists(path):
        with open(path) as f:
            return float(json.load(f).get("quant_time_s", 0.0))
    return 0.0


def _save_quant_time(out_dir: str, seconds: float):
    with open(os.path.join(out_dir, "quant_time.json"), "w") as f:
        json.dump({"quant_time_s": seconds}, f)


def register_qwen3_in_autogptq():
    """Register Qwen3's decoder layout into auto_gptq's model registry."""
    from auto_gptq.modeling._base import BaseGPTQForCausalLM
    from auto_gptq.modeling._const import SUPPORTED_MODELS
    from auto_gptq.modeling.auto import GPTQ_CAUSAL_LM_MODEL_MAP

    if "qwen3" not in SUPPORTED_MODELS:
        SUPPORTED_MODELS.append("qwen3")

    if "qwen3" not in GPTQ_CAUSAL_LM_MODEL_MAP:
        class Qwen3GPTQForCausalLM(BaseGPTQForCausalLM):
            layer_type = "Qwen3DecoderLayer"
            layers_block_name = "model.layers"
            outside_layer_modules = ["model.embed_tokens", "model.norm"]
            inside_layer_modules = [
                ["self_attn.k_proj", "self_attn.v_proj", "self_attn.q_proj"],
                ["self_attn.o_proj"],
                ["mlp.up_proj", "mlp.gate_proj"],
                ["mlp.down_proj"],
            ]

        GPTQ_CAUSAL_LM_MODEL_MAP["qwen3"] = Qwen3GPTQForCausalLM


@torch.inference_mode()
def evaluate_perplexity(model, encodings, max_length=2048, stride=512) -> float:
    """Sliding-window perplexity on WikiText-2 test split."""
    seq_len = encodings.input_ids.size(1)
    nll_sum = 0.0
    n_tokens = 0
    prev_end_loc = 0

    for begin_loc in range(0, seq_len, stride):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(DEVICE, non_blocking=True)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100

        outputs = model(input_ids, labels=target_ids, use_cache=False)
        valid_tokens = trg_len - (1 if begin_loc == 0 else 0)
        nll_sum += outputs.loss.float().item() * valid_tokens
        n_tokens += valid_tokens

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    return math.exp(nll_sum / n_tokens)


@torch.inference_mode()
def benchmark_inference(model, tokenizer, prompt: str, max_new_tokens: int = 128, runs: int = 3):
    """Measures time-to-first-token (TTFT) and steady-state KV-cached decode tok/s."""
    silence_sampling_warnings(model)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    input_len = inputs.input_ids.shape[1]

    # Warmup pass (triggers CUDA / Triton JIT compilation)
    _ = model.generate(
        **inputs,
        max_new_tokens=16,
        do_sample=False,
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
    )
    torch.cuda.synchronize()

    # Measure TTFT (prefill + 1 token), median over several runs to reduce noise
    ttfts = []
    for _ in range(max(runs, 5)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = model.generate(
            **inputs,
            max_new_tokens=1,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        ttfts.append(time.perf_counter() - t0)
    ttft_s = sorted(ttfts)[len(ttfts) // 2]
    ttft_ms = ttft_s * 1000.0

    # Measure steady-state decode throughput (prefill/first token subtracted out)
    total_tokens = 0
    total_time = 0.0
    for _ in range(runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            min_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        total_tokens += (out.shape[1] - input_len) - 1
        total_time += max(elapsed - ttft_s, 1e-9)

    return total_tokens / total_time, ttft_ms


def run_fp16_stage(tokenizer, encodings, prompt: str) -> BenchResult:
    print("\n" + "=" * 65)
    print("STAGE 1: Loading & Benchmarking Raw FP16 Model")
    print("=" * 65)
    cleanup_gpu()

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
    )
    model.eval()

    ppl = evaluate_perplexity(model, encodings)
    tok_s, ttft_ms = benchmark_inference(model, tokenizer, prompt)
    peak_vram = torch.cuda.max_memory_allocated(DEVICE) / (1024**3)

    res = BenchResult("FP16 (Baseline)", ppl, tok_s, ttft_ms, peak_vram)
    print(f"FP16 Done | PPL: {ppl:.2f} | Decode: {tok_s:.1f} tok/s | Peak VRAM: {peak_vram:.2f} GB")

    del model
    cleanup_gpu()
    return res


def run_gptq_stage(tokenizer, encodings, calib_texts: list[str], prompt: str) -> BenchResult:
    print("\n" + "=" * 65)
    print("STAGE 2: Quantizing & Benchmarking 4-bit GPTQ (via AutoGPTQ)")
    print("=" * 65)
    cleanup_gpu()

    from auto_gptq import AutoGPTQForCausalLM
    from optimum.gptq import GPTQQuantizer

    register_qwen3_in_autogptq()
    patch_autogptq_triton_autotune()

    quant_time = _load_quant_time(GPTQ_DIR)
    if not os.path.exists(os.path.join(GPTQ_DIR, "config.json")):
        print(f"Quantizing {MODEL_ID} to 4-bit GPTQ...")
        t0 = time.perf_counter()

        base_model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map="cpu",
        )
        cast_bf16_to_fp16(base_model)
        # Keep Qwen3's top-level rotary_emb on GPU while layer-0 calibration inputs are captured
        if hasattr(base_model, "model") and hasattr(base_model.model, "rotary_emb"):
            base_model.model.rotary_emb = base_model.model.rotary_emb.to(DEVICE)

        quantizer = GPTQQuantizer(
            bits=4,
            dataset=calib_texts,
            block_name_to_quantize="model.layers",
            model_seqlen=2048,
            group_size=128,
            desc_act=False,
        )
        quantized_model = quantizer.quantize_model(base_model, tokenizer)
        quantized_model.to("cpu")
        cast_bf16_to_fp16(quantized_model)

        os.makedirs(GPTQ_DIR, exist_ok=True)
        # Save unsharded so AutoGPTQForCausalLM.from_quantized finds model.safetensors directly
        quantized_model.save_pretrained(GPTQ_DIR, max_shard_size="15GB", safe_serialization=True)
        tokenizer.save_pretrained(GPTQ_DIR)

        qcfg_path = os.path.join(GPTQ_DIR, "quantize_config.json")
        qcfg_dict = {
            "bits": 4,
            "group_size": 128,
            "desc_act": False,
            "sym": True,
            "true_sequential": True,
            "model_file_base_name": "model",
        }
        if hasattr(quantized_model.config, "quantization_config"):
            qc = quantized_model.config.quantization_config
            qcfg_dict.update(qc.to_dict() if hasattr(qc, "to_dict") else dict(qc))
        with open(qcfg_path, "w") as f:
            json.dump(qcfg_dict, f, indent=2)

        quant_time = time.perf_counter() - t0
        _save_quant_time(GPTQ_DIR, quant_time)
        del quantized_model, base_model, quantizer
        cleanup_gpu()

    model = None
    try:
        print("Loading quantized AutoGPTQ model onto CUDA (Triton backend)...")
        model = AutoGPTQForCausalLM.from_quantized(
            GPTQ_DIR,
            device=DEVICE,
            use_safetensors=True,
            use_triton=True,
            disable_exllama=True,
            disable_exllamav2=True,
            torch_dtype=torch.float16,
        )
        model.to(DEVICE)
        cast_bf16_to_fp16(model)
        model.eval()
        # Smoke-test at the real shapes used later (M=1 decode and M=2048 perplexity windows)
        # so kernel/autotune failures happen inside this try and trigger the fallback.
        with torch.inference_mode():
            _ = model(torch.tensor([[1]], device=DEVICE))
            _ = model(torch.randint(0, 1000, (1, 2048), device=DEVICE), use_cache=False)
        torch.cuda.synchronize()
    except Exception as err:
        print(f"AutoGPTQ Triton kernel fallback ({err!r}); loading via Transformers GPTQ...")
        model = None
        cleanup_gpu()
        model = AutoModelForCausalLM.from_pretrained(
            GPTQ_DIR,
            torch_dtype=torch.float16,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )
        cast_bf16_to_fp16(model)
        model.eval()

    ppl = evaluate_perplexity(model, encodings)
    tok_s, ttft_ms = benchmark_inference(model, tokenizer, prompt)
    peak_vram = torch.cuda.max_memory_allocated(DEVICE) / (1024**3)

    res = BenchResult("AutoGPTQ (4-bit)", ppl, tok_s, ttft_ms, peak_vram, quant_time)
    print(f"GPTQ Done | PPL: {ppl:.2f} | Decode: {tok_s:.1f} tok/s | Peak VRAM: {peak_vram:.2f} GB")

    del model
    cleanup_gpu()
    return res


def run_awq_stage(tokenizer, encodings, calib_texts: list[str], prompt: str) -> BenchResult:
    print("\n" + "=" * 65)
    print("STAGE 3: Quantizing & Benchmarking 4-bit AWQ (via AutoAWQ)")
    print("=" * 65)
    cleanup_gpu()

    from awq import AutoAWQForCausalLM

    quant_time = _load_quant_time(AWQ_DIR)
    if not os.path.exists(os.path.join(AWQ_DIR, "config.json")):
        print(f"Quantizing {MODEL_ID} to 4-bit AWQ...")
        t0 = time.perf_counter()
        quant_config = {
            "zero_point": True,
            "q_group_size": 128,
            "w_bit": 4,
            "version": "GEMM",
        }
        model = AutoAWQForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )
        cast_bf16_to_fp16(model)
        model.quantize(tokenizer, quant_config=quant_config, calib_data=calib_texts)
        cast_bf16_to_fp16(model)
        model.save_quantized(AWQ_DIR)
        tokenizer.save_pretrained(AWQ_DIR)
        quant_time = time.perf_counter() - t0
        _save_quant_time(AWQ_DIR, quant_time)
        # AutoAWQ leaves quantized layers on the GPU; drop them before reloading,
        # otherwise two copies coexist and inflate the AWQ peak-VRAM number.
        del model
        cleanup_gpu()

    print("Loading quantized AutoAWQ model onto CUDA...")
    model = AutoAWQForCausalLM.from_quantized(
        AWQ_DIR,
        fuse_layers=False,
        torch_dtype=torch.float16,
        device_map={"": 0},
    )
    cast_bf16_to_fp16(model)
    model.eval()

    ppl = evaluate_perplexity(model, encodings)
    tok_s, ttft_ms = benchmark_inference(model, tokenizer, prompt)
    peak_vram = torch.cuda.max_memory_allocated(DEVICE) / (1024**3)

    res = BenchResult("AutoAWQ (4-bit)", ppl, tok_s, ttft_ms, peak_vram, quant_time)
    print(f"AWQ Done  | PPL: {ppl:.2f} | Decode: {tok_s:.1f} tok/s | Peak VRAM: {peak_vram:.2f} GB")

    del model
    cleanup_gpu()
    return res


def print_summary(results: list[BenchResult]):
    base = results[0]
    print("\n" + "=" * 92)
    print(f"  4-BIT QUANTIZATION COMPARISON — {MODEL_ID} on {torch.cuda.get_device_name(0)}")
    print("=" * 92)
    header = (
        f"{'Model':<18} | {'PPL':>8} | {'Δ PPL':>8} | "
        f"{'Decode (tok/s)':>14} | {'Speedup':>7} | {'TTFT (ms)':>9} | {'Peak VRAM':>9}"
    )
    print(header)
    print("-" * 92)
    for r in results:
        delta_ppl = r.perplexity - base.perplexity
        speedup = r.decode_tok_per_sec / base.decode_tok_per_sec
        print(
            f"{r.name:<18} | {r.perplexity:>8.2f} | {delta_ppl:>+8.2f} | "
            f"{r.decode_tok_per_sec:>14.1f} | {speedup:>6.2f}x | {r.ttft_ms:>8.1f} | {r.peak_vram_gb:>7.2f} GB"
        )
    print("=" * 92)


def main():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # WikiText-2 test split for perplexity (kept on CPU)
    test_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    encodings = tokenizer("\n\n".join(test_ds["text"]), return_tensors="pt")

    # Calibration samples (~1,500 chars each, non-empty) for GPTQ & AWQ
    train_ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    joined_train = "\n\n".join(t for t in train_ds["text"] if len(t.strip()) > 100)
    calib_texts = [joined_train[i : i + 1500] for i in range(0, 128 * 1500, 1500)]

    prompt = "Explain why 4-bit weight quantization accelerates autoregressive LLM decoding on modern GPUs:"

    results = []
    results.append(run_fp16_stage(tokenizer, encodings, prompt))
    results.append(run_gptq_stage(tokenizer, encodings, calib_texts, prompt))
    results.append(run_awq_stage(tokenizer, encodings, calib_texts, prompt))

    print_summary(results)


if __name__ == "__main__":
    main()

"""
________________________________________OUTPUT______________________________________________
============================================================================================
  4-BIT QUANTIZATION COMPARISON — Qwen/Qwen3-8B on NVIDIA GeForce RTX 5090
============================================================================================
Model              |      PPL |    Δ PPL | Decode (tok/s) | Speedup | TTFT (ms) | Peak VRAM
--------------------------------------------------------------------------------------------
FP16 (Baseline)    |     8.57 |    +0.00 |           66.8 |   1.00x |     17.1 |   18.75 GB
AutoGPTQ (4-bit)   |     8.81 |    +0.24 |           26.5 |   0.40x |     39.9 |    9.82 GB
AutoAWQ (4-bit)    |     8.89 |    +0.32 |           60.2 |   0.90x |     16.9 |    9.78 GB
============================================================================================

Speedup is reduced due to deprecated kernels and some cuda requirements not being installed
"""