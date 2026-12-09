import json
import os
import subprocess
import sys 
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from typing import Any
import requests # required to make HTTP requests

MODEL = "Qwen/Qwen3-8B"
PORT  = 8000
URL   = f"http://localhost:{PORT}"
START_SERVER = False

"""
______________DEFAULT vLLM Routes_____________________________________________
Route	                : What it's for
/health	                :Quick check: is the server up and able to respond?
/v1/chat/completions	:Send a chat message, get a reply
/v1/completions	        :Send raw text, get a continuation
/v1/models	            :List which model(s) are loaded
/metrics	            :Numbers for monitoring (throughput, queue size, etc.)
______________________________________________________________________________
"""
# MODEL HOSTING
def start_server():
    """Start the vLLM server in the background
       Returns a Popen object
    """
    vllm_cmd = os.path.join(os.path.dirname(sys.executable),"vllm")
    #cmd is a list of commands
    cmd = [
        vllm_cmd, "serve", MODEL,
        "--port", str(PORT),
        "--dtype", "bfloat16",
        "--max-model-len", "4096",
        "--gpu-memory-utilization", "0.90"
    ]
    print("Starting:", " ".join(cmd))
    return subprocess.Popen(cmd)


def wait_until_ready(server, timeout_s= 600):
    """Ask the server's /health page every 5 s until it answers 'OK'."""
    print("Waiting for the server (loading weights, reserving KV cache)...")
    start = time.time()
    while time.time() - start <= timeout_s:
        if server is not None and server.poll() is not None:
            raise RuntimeError("vLLM exited during startup; read its log above")
        try:
            if requests.get(f"{URL}/health", timeout=2).status_code == 200:
                print(f"Server ready after {time.time() - start:.0f} s\n")
                return
        except requests.ConnectionError:
            pass
        time.sleep(5)
    raise TimeoutError("vLLM server did not start in time")

# --------------------------------------------------------------------------
# Part 2: send traffic
# --------------------------------------------------------------------------
def make_request_body(question, max_tokens, stream: bool):
    """The JSON we send. It follows the OpenAI chat format, which vLLM understands."""
    return {
        "model": MODEL,
        "messages": [{"role": "user", "content": question}],
        "max_tokens": max_tokens,
        "temperature": 0,  # always pick the most likely token
        "stream": stream,
        "chat_template_kwargs": {"enable_thinking": False},  # Qwen3: answer without a thinking block
    }

def ask(question, max_tokens=128):
    """Send one request and wait for the whole answer."""
    body = make_request_body(question,max_tokens,stream=False)
    start = time.time()
    #make a json payload, send using HTTP post request
    response = requests.post(f"{URL}/v1/chat/completions", json=body)
    seconds = time.time() - start

    data = response.json() # response from the vLLM server
    answer = data["choices"][0]["message"]["content"] # following openAI format
    tokens = data["usage"]["completion_tokens"]
    return answer, tokens, seconds

def ask_streaming(question, max_tokens=128):
    """Send one request and print each piece of the answer the moment it arrives."""
    body = make_request_body(question, max_tokens, stream=True)
    start = time.time()
    first_token_seconds = None

    with requests.post(f"{URL}/v1/chat/completions", json=body, stream=True) as response:
        response.raise_for_status()
        # The server sends one line per chunk, like:
        #   data: {"choices": [{"delta": {"content": " cache"}}]}
        # and ends with:
        #   data: [DONE]
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if not chunk["choices"]:
                continue
            piece = chunk["choices"][0]["delta"].get("content") or ""
            if piece and first_token_seconds is None:
                first_token_seconds = time.time() - start
            print(piece, end="", flush=True)

    total_seconds = time.time() - start
    print(f"\n-> first token after {first_token_seconds:.3f} s, full answer after {total_seconds:.2f} s\n")


def stream_completion(base_url: str, model: str, prompt: str, max_tokens: int) -> Iterator[str]:
    """Stream completion text chunks from an OpenAI-compatible /v1/completions endpoint."""
    endpoint = f"{base_url.rstrip('/')}/v1/completions"
    body = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    with requests.post(endpoint, json=body, stream=True) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            payload = line[len("data: "):]
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            piece = choice.get("text")
            if piece is None:
                piece = choice.get("delta", {}).get("content")
            if piece:
                yield piece


def make_server_client(base_url: str, model: str, max_tokens: int) -> Callable[[str], Iterator[str]]:
    """Return a thread-safe send_request(prompt) callable for load-testing a vLLM/TGI server."""
    def send_request(prompt: str) -> Iterator[str]:
        return stream_completion(base_url, model, prompt, max_tokens)

    return send_request


def load_test(
    send_request: Callable[[str], Iterable[Any]],
    prompts: list[str],
    concurrency: int,
) -> dict:
    """Run streaming requests with bounded concurrency and collect TTFT/latency/throughput metrics."""
    if not prompts:
        return {"requests": [], "total_time": 0.0, "throughput": 0.0}

    def run_one(prompt: str) -> tuple[dict, float, float]:
        req_start = time.perf_counter()
        ttft: float | None = None
        num_tokens = 0
        for _ in send_request(prompt):
            if ttft is None:
                ttft = time.perf_counter() - req_start
            num_tokens += 1
        req_end = time.perf_counter()
        latency = req_end - req_start
        if ttft is None:
            ttft = latency
        metrics = {
            "ttft": ttft,
            "latency": latency,
            "num_tokens": num_tokens,
            "tokens_per_sec": num_tokens / latency if latency > 0 else 0.0,
        }
        return metrics, req_start, req_end

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        outcomes = list(pool.map(run_one, prompts))

    requests_metrics = [m for m, _, _ in outcomes]
    total_time = max(end for _, _, end in outcomes) - min(start for _, start, _ in outcomes)
    total_tokens = sum(m["num_tokens"] for m in requests_metrics)
    throughput = total_tokens / total_time if total_time > 0 else 0.0
    return {
        "requests": requests_metrics,
        "total_time": total_time,
        "throughput": throughput,
    }


QUESTIONS = [
    "Explain what a KV cache is in a transformer.",
    "Write a Python function that checks for palindromes.",
    "Summarize the causes of the French Revolution.",
    "What is the difference between precision and recall?",
    "Explain gradient descent to a high-school student.",
    "Describe how a hash map handles collisions.",
    "Give three tips for writing a research abstract.",
    "Why are GPUs fast at matrix multiplication?",
    "What is tensor parallelism?",
    "Explain PagedAttention in simple terms.",
]


def main():
    server = start_server() if START_SERVER else None
    try:
        #wait for vLLM to load the model into the GPU
        wait_until_ready(server)

        print("=== a) One request ===")
        answer, tokens, single_seconds = ask("Explain what a KV cache is in two sentences")
        print(answer)
        print(f"-> {tokens} tokens in {single_seconds:.2f} s ({tokens / single_seconds:.1f} tokens/s)\n")

        print("=== b) One streaming request ===")
        ask_streaming("Give three tips for writing a clear research abstract.")

        print("=== c) Ten users at the same time ===")
        start = time.time()
        with ThreadPoolExecutor(max_workers=10) as pool:  # 10 threads = 10 users sending at once
            results = list(pool.map(ask, QUESTIONS))
        wall_seconds = time.time() - start

        total_tokens = 0
        for user, (answer, tokens, seconds) in enumerate(results):
            print(f"user {user}: {tokens} tokens in {seconds:.2f} s")
            total_tokens += tokens
        print(f"\nAll 10 answered in {wall_seconds:.2f} s -> {total_tokens / wall_seconds:.1f} tokens/s in total")
        print(f"One request alone took {single_seconds:.2f} s. Ten took only a little longer,")
        print("because vLLM runs all ten through the GPU together, one token each per step.")
    finally:
        if server is not None:
            print("\nStopping the server...")
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
