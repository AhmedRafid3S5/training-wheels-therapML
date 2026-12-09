import argparse
import asyncio
import glob
import json
import os
import time
from dataclasses import asdict, dataclass

MODEL_ID = "Qwen/Qwen3-8B"
RESULTS_DIR = "bench_results"

QUESTIONS = [
    "Explain what a KV cache is in a transformer.",
    "Write a short Python function that checks whether a string is a palindrome, and explain it.",
    "Summarize the main causes of the French Revolution.",
    "What are the trade-offs between tensor parallelism and pipeline parallelism?",
    "Give three tips for writing a clear research abstract.",
    "Explain gradient descent to a high-school student.",
    "Describe how a hash map handles collisions.",
    "What is the difference between precision and recall? Give an example.",
    "Explain why GPUs are faster than CPUs for matrix multiplication.",
    "Compare PagedAttention with contiguous KV cache allocation.",
]
# Output tokens per request, fixed and identical for every backend.
OUTPUT_LENS = [64, 128, 256, 96, 192, 128, 256, 64, 160, 224]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
@dataclass
class RequestResult:
    idx: int
    prompt_tokens: int
    output_tokens: int
    ttft_s: float  # arrival -> first token
    latency_s: float  # arrival -> last token

    @property
    def decode_tps(self) -> float:
        decode_time = self.latency_s - self.ttft_s
        if self.output_tokens <= 1 or decode_time <= 0:
            return float("nan")
        return (self.output_tokens - 1) / decode_time


def build_workload(tokenizer, n: int):
    """Same templated prompts and output lengths for every backend."""
    prompts, prompt_lens, out_lens = [], [], []
    for i in range(n):
        msgs = [{"role": "user", "content": QUESTIONS[i % len(QUESTIONS)]}]
        text = tokenizer.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        prompts.append(text)
        prompt_lens.append(len(tokenizer(text, add_special_tokens=False).input_ids))
        out_lens.append(OUTPUT_LENS[i % len(OUTPUT_LENS)])
    return prompts, prompt_lens, out_lens


def percentile(values, q):
    v = sorted(values)
    if not v:
        return float("nan")
    k = (len(v) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def summarize(results: list[RequestResult], wall_s: float) -> dict:
    ttft = [r.ttft_s for r in results]
    lat = [r.latency_s for r in results]
    dtps = [r.decode_tps for r in results if r.decode_tps == r.decode_tps]
    total_out = sum(r.output_tokens for r in results)
    return {
        "requests": len(results),
        "total_output_tokens": total_out,
        "wall_s": wall_s,
        "throughput_tok_s": total_out / wall_s,
        "ttft_mean_s": sum(ttft) / len(ttft),
        "ttft_p50_s": percentile(ttft, 50),
        "ttft_p90_s": percentile(ttft, 90),
        "latency_mean_s": sum(lat) / len(lat),
        "latency_p90_s": percentile(lat, 90),
        "decode_tps_per_user_mean": sum(dtps) / len(dtps) if dtps else float("nan"),
    }


def save(name: str, results: list[RequestResult], wall_s: float, config: dict) -> dict:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary = summarize(results, wall_s)
    payload = {
        "backend": name,
        "config": config,
        "summary": summary,
        "requests": [asdict(r) | {"decode_tps": r.decode_tps} for r in results],
    }
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)
    print_requests(name, results)
    print_table([payload])
    print(f"Saved {path}")
    return payload


def print_requests(name: str, results: list[RequestResult]):
    print(f"\nPer-request results: {name}")
    print(f"{'req':>3} | {'prompt':>6} | {'output':>6} | {'TTFT (s)':>8} | {'latency (s)':>11} | {'decode tok/s':>12}")
    print("-" * 62)
    for r in sorted(results, key=lambda r: r.idx):
        print(
            f"{r.idx:>3} | {r.prompt_tokens:>6} | {r.output_tokens:>6} | {r.ttft_s:>8.3f} | "
            f"{r.latency_s:>11.3f} | {r.decode_tps:>12.1f}"
        )


def print_table(payloads: list[dict]):
    base = next((p for p in payloads if p["backend"] == "naive-sequential"), None)
    print(
        f"\n{'Backend':<18} | {'Throughput':>10} | {'Speedup':>7} | {'TTFT mean':>9} | {'TTFT p90':>8} | "
        f"{'Lat. mean':>9} | {'Lat. p90':>8} | {'Per-user':>8} | {'Wall':>6}"
    )
    print(
        f"{'':<18} | {'(tok/s)':>10} | {'':>7} | {'(s)':>9} | {'(s)':>8} | "
        f"{'(s)':>9} | {'(s)':>8} | {'(tok/s)':>8} | {'(s)':>6}"
    )
    print("-" * 106)
    for p in payloads:
        s = p["summary"]
        speedup = f"{s['throughput_tok_s'] / base['summary']['throughput_tok_s']:.2f}x" if base else "-"
        print(
            f"{p['backend']:<18} | {s['throughput_tok_s']:>10.1f} | {speedup:>7} | {s['ttft_mean_s']:>9.3f} | "
            f"{s['ttft_p90_s']:>8.3f} | {s['latency_mean_s']:>9.2f} | {s['latency_p90_s']:>8.2f} | "
            f"{s['decode_tps_per_user_mean']:>8.1f} | {s['wall_s']:>6.2f}"
        )


# --------------------------------------------------------------------------- #
# Server backends (vLLM, TGI): OpenAI-compatible /v1/completions, streaming
# --------------------------------------------------------------------------- #
async def stream_one(client, url, model, prompt, max_tokens, vllm_extras, t_arrival):
    """Send one streaming request; return (t_first, t_last, text, usage_tokens)."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    if vllm_extras:
        payload["ignore_eos"] = True  # force exactly max_tokens, like the naive loop
        payload["stream_options"] = {"include_usage": True}

    t_first = t_last = None
    pieces, usage_tokens = [], None
    async with client.stream("POST", f"{url}/v1/completions", json=payload) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            for choice in chunk.get("choices") or []:
                text = choice.get("text") or ""
                if text:
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    pieces.append(text)
            if chunk.get("usage"):
                usage_tokens = chunk["usage"].get("completion_tokens")
    if t_first is None:
        raise RuntimeError("Server returned no tokens")
    return t_first - t_arrival, t_last - t_arrival, "".join(pieces), usage_tokens


async def run_server_benchmark(url, model, prompts, prompt_lens, out_lens, tokenizer, vllm_extras):
    import httpx

    limits = httpx.Limits(max_connections=len(prompts) + 4)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        print("Warmup request...")
        await stream_one(client, url, model, prompts[0], 8, vllm_extras, time.perf_counter())

        print(f"Sending {len(prompts)} concurrent requests...")
        t0 = time.perf_counter()  # every request "arrives" now
        tasks = [
            stream_one(client, url, model, p, n, vllm_extras, t0)
            for p, n in zip(prompts, out_lens)
        ]
        outs = await asyncio.gather(*tasks)
        wall = time.perf_counter() - t0

    results = []
    for i, (ttft, last, text, usage_tokens) in enumerate(outs):
        n_out = usage_tokens or len(tokenizer(text, add_special_tokens=False).input_ids)
        results.append(RequestResult(i, prompt_lens[i], n_out, ttft, last))
    return results, wall


# --------------------------------------------------------------------------- #
# Naive PyTorch backends: hand-written greedy loop with a KV cache
# --------------------------------------------------------------------------- #
def load_naive_model(dtype_name):
    import torch
    from transformers import AutoModelForCausalLM

    dtype = getattr(torch, dtype_name)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=dtype, device_map={"": 0}, low_cpu_mem_usage=True
    )
    model.eval()
    return model


def naive_sequential(model, tokenizer, prompts, prompt_lens, out_lens):
    """A naive server: requests wait in a FIFO queue and are served one at a time."""
    import torch

    dev = model.device

    @torch.inference_mode()
    def generate(ids, n_new):
        out = model(input_ids=ids, use_cache=True, logits_to_keep=1)  # prefill
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        nxt.item()  # sync: the first token now exists on the host
        t_first = time.perf_counter()
        for _ in range(n_new - 1):  # decode, one token per step
            out = model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            nxt.item()
        return t_first, time.perf_counter()

    encoded = [tokenizer(p, return_tensors="pt", add_special_tokens=False).input_ids.to(dev) for p in prompts]
    generate(encoded[0], 8)  # warmup
    torch.cuda.synchronize()

    t0 = time.perf_counter()  # all requests arrive now
    results = []
    for i, ids in enumerate(encoded):
        t_first, t_last = generate(ids, out_lens[i])
        results.append(RequestResult(i, prompt_lens[i], out_lens[i], t_first - t0, t_last - t0))
    return results, time.perf_counter() - t0


def naive_static(model, tokenizer, prompts, prompt_lens, out_lens):
    """Static batching: pad all prompts into one batch and decode until the longest finishes.

    Finished requests keep occupying a batch row (the GPU still computes them),
    and nothing new could join until the whole batch is done.
    """
    import torch

    dev = model.device
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    @torch.inference_mode()
    def generate_batch(batch_prompts, lens):
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
        attn = enc.attention_mask
        pos = (attn.long().cumsum(-1) - 1).clamp(min=0)
        b = attn.shape[0]

        out = model(
            input_ids=enc.input_ids, attention_mask=attn, position_ids=pos,
            use_cache=True, logits_to_keep=1,
        )
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        nxt.cpu()
        now = time.perf_counter()
        t_first = [now] * b
        t_last = [now if n == 1 else None for n in lens]

        last_pos = pos[:, -1:]
        for step in range(1, max(lens)):  # after this step, each row has step + 1 tokens
            attn = torch.cat([attn, attn.new_ones((b, 1))], dim=1)
            last_pos = last_pos + 1
            out = model(
                input_ids=nxt, attention_mask=attn, position_ids=last_pos,
                past_key_values=out.past_key_values, use_cache=True,
            )
            nxt = out.logits[:, -1].argmax(-1, keepdim=True)
            nxt.cpu()
            now = time.perf_counter()
            for i, n in enumerate(lens):
                if n == step + 1:
                    t_last[i] = now
        return t_first, t_last

    generate_batch(prompts[:2], [4, 4])  # warmup
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    t_first, t_last = generate_batch(prompts, out_lens)
    wall = time.perf_counter() - t0
    results = [
        RequestResult(i, prompt_lens[i], out_lens[i], t_first[i] - t0, t_last[i] - t0)
        for i in range(len(prompts))
    ]
    return results, wall


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_naive = sub.add_parser("naive", help="naive PyTorch loop")
    p_naive.add_argument("--mode", choices=["sequential", "static"], default="sequential")
    p_naive.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    p_naive.add_argument("--num-requests", type=int, default=10)

    p_srv = sub.add_parser("server", help="OpenAI-compatible server (vLLM, TGI)")
    p_srv.add_argument("--name", required=True, help="label for the results, e.g. vllm or tgi")
    p_srv.add_argument("--url", required=True)
    p_srv.add_argument("--model", default=MODEL_ID, help="model name the server expects")
    p_srv.add_argument("--num-requests", type=int, default=10)
    p_srv.add_argument(
        "--vllm-extras", action=argparse.BooleanOptionalAction, default=None,
        help="send ignore_eos and stream usage (vLLM-only fields; default: on when --name starts with vllm)",
    )

    sub.add_parser("compare", help="print a table of all saved results")
    args = parser.parse_args()

    if args.cmd == "compare":
        payloads = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RESULTS_DIR, "*.json")))]
        if not payloads:
            raise SystemExit(f"No results in {RESULTS_DIR}/ yet")
        payloads.sort(key=lambda p: p["summary"]["throughput_tok_s"])
        print_table(payloads)
        return

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    prompts, prompt_lens, out_lens = build_workload(tokenizer, args.num_requests)
    config = {"model": MODEL_ID, "num_requests": args.num_requests, "output_lens": out_lens}

    if args.cmd == "naive":
        model = load_naive_model(args.dtype)
        fn = naive_sequential if args.mode == "sequential" else naive_static
        results, wall = fn(model, tokenizer, prompts, prompt_lens, out_lens)
        save(f"naive-{args.mode}", results, wall, config | {"dtype": args.dtype})
    else:
        extras = args.vllm_extras if args.vllm_extras is not None else args.name.lower().startswith("vllm")
        if not extras:
            print("Note: EOS is not ignored, so output lengths may be shorter than requested.")
        results, wall = asyncio.run(
            run_server_benchmark(args.url, args.model, prompts, prompt_lens, out_lens, tokenizer, extras)
        )
        save(args.name, results, wall, config | {"url": args.url, "ignore_eos": extras})


if __name__ == "__main__":
    main()
