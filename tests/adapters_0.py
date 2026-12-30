"""
Adapter module for Phases 3–6 — glue layer between learner implementations (in
therapml/) and the Phase 3, 4, 5 and 6 test suites.

Same rules as ``tests/adapters.py``: implement all logic inside ``therapml/`` and
only fill in these thin wrapper functions. Phases 3 and 4 build on your Phase 1–2
code, so their tests also import from ``tests/adapters.py`` (``get_mini_llama``,
``run_perplexity``, the BPE adapters, ``get_adam_cls``, ``run_lr_schedule`` and
``run_gradient_clipping``). Those must already be wired up. The Phase 4
integration test also uses ``run_decode`` from Phase 3.
"""

from collections.abc import Callable, Iterable, Iterator
from typing import Any

from jaxtyping import Float, Int
from numpy.typing import NDArray
from torch import Tensor, nn

from therapml.phase_3.decode_strategies import *
from therapml.phase_3.quantization import naiveINT8_quantization, naiveINT8_dequantization, quantize_model_int8
from therapml.phase_3.simpleVLLM_server import load_test, make_server_client
from therapml.phase_3.quantization import *
from therapml.phase_4.mmlu_eval import *
from therapml.phase_4.nlg_metrics import *
from therapml.phase_5.part_1.rag import *
from therapml.phase_5.part_1.vector_db import *
from therapml.phase_5.part_1.chunking import fixed_size_chunks, recursive_split
from therapml.phase_5.part_2.context_strategies import context_budget, context_precision, context_recall, answer_relevancy
from therapml.phase_5.part_1.embedding_benchmarks import benchmark_embedder,make_embedding_model
from therapml.phase_5.part_2.rag_pipeline import RagPipeline
from therapml.phase_6.part_1._tokenize import *
from therapml.phase_6.part_2._normalize import *      
from therapml.phase_6.part_1 import lora, dpo
from therapml.phase_6.part_2 import lora_module
import therapml.phase_4.judge as judge_mod



# ============================================================================
# Phase 3: The LLM Lifecycle & Inference  (Week 5)
# ============================================================================
#
# Task 1 (Pipeline Mapping) is a diagram deliverable and has no adapters.

# --- Task 2: Decoding Strategies --------------------------------------------
#
# Sampling pipeline used by every sampling adapter, in this order:
#
#   1. temperature : logits / T          (T == 0 means greedy: return argmax and skip 2–4)
#   2. top-k       : keep the k largest logits, set the rest to −∞
#   3. top-p       : on softmax of the logits from step 2, keep the smallest set
#                    of most-probable tokens whose cumulative probability ≥ p,
#                    set the rest to −∞
#   4. sample      : one draw from softmax of the result, using the *global*
#                    torch RNG (so ``torch.manual_seed`` makes it reproducible)
#
# ``top_k=None`` and ``top_p=None`` disable the corresponding filter.


def run_top_k_filter(logits: Float[Tensor, "... vocab"], k: int) -> Float[Tensor, "... vocab"]:
    """Keep the *k* largest logits along the last dimension and set every other
    entry to ``-inf``. Kept logits are returned unchanged. ``k >= vocab`` keeps
    everything. Each row is filtered independently. Do not modify *logits* in
    place."""
    return top_k(logits,k)


def run_top_p_filter(logits: Float[Tensor, "... vocab"], p: float) -> Float[Tensor, "... vocab"]:
    """Nucleus filter along the last dimension.

    Sort tokens by probability (``softmax(logits)``), most probable first. Keep
    a token if the total probability of the tokens ranked *above* it is ``< p``.
    The most probable token is therefore always kept, and the kept set is the
    smallest one whose probability mass reaches *p*. Everything else becomes
    ``-inf``. Kept logits are returned unchanged. ``p >= 1.0`` keeps everything.
    Each row is filtered independently. Do not modify *logits* in place.
    """
    return top_p(logits,p)

def run_sample_next_token(
    logits: Float[Tensor, "... vocab"],
    temperature: float,
    top_k: int | None = None,
    top_p: float | None = None,
) -> Int[Tensor, "..."]:
    """Pick one token id per row of *logits* with the pipeline described above.

    Returns a ``torch.long`` tensor of shape ``logits.shape[:-1]``. The tests
    call this with many identical rows at once to check the sampling
    distribution, so it must be vectorised over the leading dimensions.
    """
    return sample_next_token(logits,
                             temperature,
                             top_k,
                             top_p)


def run_decode(
    model: nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    temperature: float,
    top_k: int | None = None,
    top_p: float | None = None,
    context_length: int,
    use_kv_cache: bool,
) -> list[int]:
    """Your ``generate()``: autoregressive decoding that supports temperature,
    top-k and top-p at the same time. Return only the *max_new_tokens* new ids.

    * Each step samples one token from the logits at the last position, using
      the same pipeline as ``run_sample_next_token`` (one RNG draw per step).
    * ``use_kv_cache=False``: call ``model(ids)`` with ``ids`` of shape
      ``(1, seq)`` every step, keeping only the last *context_length* tokens.
      This path must work for *any* module that maps ``(batch, seq)`` ids to
      ``(batch, seq, vocab)`` logits. The tests use tiny toy models here.
    * ``use_kv_cache=True``: *model* is a Mini-Llama from ``get_mini_llama``
      (or ``run_quantize_model_int8``). Run the prompt through the model once
      (prefill), then feed one new token per step, reusing your KV-cache from
      Phase 2. The tests guarantee ``len(prompt_ids) + max_new_tokens <=
      context_length`` on this path. The model's cache must be empty again
      (or reset) at the start of every call.

    Both paths must produce the same tokens for the same seed.
    """
    return decode(
        model,
        prompt_ids,
        max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        context_length=context_length,
        use_kv_cache=use_kv_cache,
    )


# --- Task 3: Post-Training Quantization -------------------------------------
#
# Naive symmetric per-tensor INT8 (absmax) quantization:
#
#   s   = max(|W|) / 127                      stored as float32 (0-dim tensor)
#   W_q = round(W / s)                        stored as torch.int8, in [-127, 127]
#   W  ≈ W_q · s                              dequantization
#
# Use ``torch.round`` (round half to even). For an all-zero tensor, pick any
# non-zero scale, so that the tensor dequantizes to zeros without NaNs.


def run_quantize_int8(weight: Float[Tensor, "..."]) -> tuple[Tensor, Tensor]:
    """Quantize *weight* and return ``(W_q, s)``. ``W_q`` has the same shape as
    *weight* and dtype ``torch.int8``. ``s`` is a 0-dim ``torch.float32``
    tensor."""
    return naiveINT8_quantization(weight)


def run_dequantize_int8(w_q: Tensor, scale: Tensor) -> Float[Tensor, "..."]:
    """Return the ``torch.float32`` approximation ``W_q · s``."""
    return naiveINT8_dequantization(w_q, scale)


def run_quantize_model_int8(model: nn.Module) -> nn.Module:
    """Return an INT8-quantized copy of a Mini-Llama from ``get_mini_llama``.

    * Every 2-D weight matrix (token embedding / output head, attention and
      FFN projections) is stored as an int8 tensor plus one float32 scale.
      Both must be registered as buffers or parameters, so they show up in
      ``state_dict()``. Do not keep the float copy around.
    * 1-D tensors (RMSNorm gains) stay float32.
    * The tied embedding / output head is quantized once and stays shared.
    * Weights are dequantized on the fly in ``forward``. The returned model
      has the same interface as the original, including the KV-cache path
      used by ``run_decode(..., use_kv_cache=True)``.
    * *model* itself must not be modified.
    """
    return quantize_model_int8(model)


# --- Task 4: Model Serving — Local Deployment -------------------------------


def run_stream_decode(
    model: nn.Module,
    prompt_ids: list[int],
    max_new_tokens: int,
    *,
    temperature: float,
    top_k: int | None = None,
    top_p: float | None = None,
    context_length: int,
    use_kv_cache: bool,
) -> Iterator[int]:
    """Streaming version of ``run_decode`` (your naive PyTorch serving loop).

    Same arguments and same tokens as ``run_decode``, but a *generator* that
    yields each token id as soon as it has been sampled. No model call may
    happen before the caller asks for the first token, and only one decoding
    step may run per ``next()``. That is what makes time-to-first-token
    measurable.
    """
    return stream_decode(
        model,
        prompt_ids,
        max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        context_length=context_length,
        use_kv_cache=use_kv_cache,
    )


def run_load_test(
    send_request: Callable[[str], Iterable[Any]],
    prompts: list[str],
    concurrency: int,
) -> dict:
    """Your load-testing script.

    ``send_request(prompt)`` is a blocking, thread-safe callable that returns an
    iterator streaming the response. Each yielded item counts as **one token**.
    Send every prompt in *prompts* with at most *concurrency* requests in
    flight at a time (e.g. with a ``ThreadPoolExecutor``). Measure all times
    with ``time.perf_counter``.

    For each request, time is measured from the moment ``send_request`` is
    called, not from when the prompt was queued:

        ``ttft``           – seconds until the first item arrives
        ``latency``        – seconds until the stream is exhausted
        ``num_tokens``     – number of items received
        ``tokens_per_sec`` – ``num_tokens / latency``

    Return a dict with:

        ``requests``   – list of the per-request dicts above, in the order of *prompts*
        ``total_time`` – wall-clock seconds from the first request start to the last request end
        ``throughput`` – total tokens over all requests / ``total_time``
    """
    return load_test(send_request, prompts, concurrency)


def get_server_client(base_url: str, model: str, max_tokens: int) -> Callable[[str], Iterator[str]]:
    """*Optional* — only used when ``PHASE3_SERVER_URL`` is set.

    Return a ``send_request(prompt)`` callable for your running vLLM or TGI
    server. It should send a streaming completion request for *model* with at
    most *max_tokens* new tokens and ``temperature=0``, and yield one text
    chunk per streamed token (e.g. from the OpenAI-compatible
    ``POST {base_url}/v1/completions`` endpoint with ``"stream": true``).
    """
    return make_server_client(base_url, model, max_tokens)
    raise NotImplementedError


# ============================================================================
# Phase 4: Modern LLM Evaluation  (Week 6, Days 1–3)
# ============================================================================
#
# The written evaluation report (score tables, error bars, discussion of why
# ROUGE / BLEU fail for open-ended text) is a deliverable and has no adapters.

# --- Task 1: Benchmark Evaluation — MMLU ------------------------------------
#
# An MMLU example is a dict ``{"question": str, "choices": [4 × str], "answer": int}``
# where ``answer`` is the index (0–3) of the correct choice. The prompt format is
# the one used by the original MMLU code and ``lm-evaluation-harness``:
#
#   The following are multiple choice questions (with answers) about high school physics.
#   <blank line>
#   {few-shot question 1}
#   A. {choice}
#   B. {choice}
#   C. {choice}
#   D. {choice}
#   Answer: B
#   <blank line>
#   ... (one block per few-shot example)
#   {test question}
#   A. {choice}
#   ...
#   D. {choice}
#   Answer:
#
# A model "answers" by comparing the log-likelihood of the four continuations
# " A", " B", " C", " D" after the prompt.


def run_format_mmlu_prompt(subject: str, question: str, choices: list[str], few_shot: list[dict]) -> str:
    """Build the MMLU prompt shown above, exactly.

    * Header: ``"The following are multiple choice questions (with answers) about {subject}.\\n\\n"``,
      where underscores in *subject* become spaces (``"high_school_physics"`` →
      ``"high school physics"``).
    * One block per few-shot example, in order:
      ``"{question}\\nA. {c0}\\nB. {c1}\\nC. {c2}\\nD. {c3}\\nAnswer: {letter}\\n\\n"``.
    * The test question block, which ends with ``"Answer:"`` (no trailing space).
    """
    return format_mmlu_prompt(subject, question, choices, few_shot)


def run_continuation_logprob(
    model: nn.Module, context_ids: list[int], continuation_ids: list[int], context_length: int
) -> float:
    """Total log-probability (natural log) of *continuation_ids* given *context_ids*.

    Call ``model`` once on ``(context_ids + continuation_ids)[:-1]`` with shape
    ``(1, seq)``. If that is longer than *context_length*, drop tokens from the
    *left* so that exactly the last *context_length* tokens are fed. The last
    ``len(continuation_ids)`` positions of the output predict the continuation.
    Return ``sum(log_softmax(logits)[pos, token])`` over those positions as a
    Python float. The tests guarantee ``1 <= len(continuation_ids) <= context_length``.
    Must work for any module that maps ``(batch, seq)`` ids to ``(batch, seq, vocab)`` logits.
    """
    return continuation_logprob(model, context_ids, continuation_ids, context_length)


def run_mmlu_eval(
    model: nn.Module,
    encode: Callable[[str], list[int]],
    dev: dict[str, list[dict]],
    test: dict[str, list[dict]],
    *,
    num_shots: int,
    context_length: int,
) -> dict:
    """Your few-shot MMLU loop.

    For every subject in *test* and every question in ``test[subject]``:
    build the prompt with ``dev[subject][:num_shots]`` as few-shot examples,
    score the four continuations ``encode(" A")`` … ``encode(" D")`` with
    ``run_continuation_logprob(model, encode(prompt), ...)`` (prompt and
    continuation are encoded separately), and predict the highest-scoring
    letter (the lowest index wins a tie).

    Return a dict with:

        ``predictions`` – ``{subject: [predicted index, ...]}`` in question order
        ``per_subject`` – ``{subject: accuracy}``
        ``overall``     – accuracy over all questions of all subjects (micro average)
    """
    return mmlu_eval(
        model,
        encode,
        dev,
        test,
        num_shots=num_shots,
        context_length=context_length,
    )

# --- Task 2: Programmatic Metrics — NLG Evaluation --------------------------


def run_lcs_length(a: list[str], b: list[str]) -> int:
    """Length of the longest common subsequence of two token lists."""
    return lcs_length(a,b)


def run_rouge_l(reference: str, candidate: str) -> dict[str, float]:
    """Sentence-level ROUGE-L from scratch, matching the ``rouge_score``
    library's ``RougeScorer(["rougeL"]).score(reference, candidate)``.

    Tokenization (``rouge_score`` default, no stemming): lowercase, replace every
    run of characters outside ``[a-z0-9]`` with a space, split on whitespace.

        precision = LCS / len(candidate tokens)
        recall    = LCS / len(reference tokens)
        fmeasure  = 2 · P · R / (P + R)

    Return ``{"precision", "recall", "fmeasure"}``, all 0.0 if either side has
    no tokens (or the LCS is empty).
    """
    return ROGUE_L(reference, candidate)


def run_bleu(list_of_references: list[list[list[str]]], hypotheses: list[list[str]], max_n: int = 4) -> float:
    """Corpus BLEU with uniform weights ``1/max_n`` and no smoothing, matching
    ``nltk.translate.bleu_score.corpus_bleu``. You may wrap nltk or implement it.

    ``list_of_references[i]`` is the list of tokenized references for
    ``hypotheses[i]``. Sentence BLEU is a one-item corpus.

    * Modified n-gram precision ``p_n``: each hypothesis n-gram count is clipped
      to its maximum count in any single reference. Clipped counts and
      hypothesis n-gram totals (at least 1 per sentence) are summed over the
      corpus before dividing.
    * Brevity penalty: ``c`` = total hypothesis length, ``r`` = sum over
      sentences of the reference length closest to the hypothesis length (the
      shorter one wins a tie). ``BP = 1`` if ``c > r`` else ``exp(1 − r / c)``.
    * ``BLEU = BP · exp(Σ log(p_n) / max_n)``, and 0 if any ``p_n`` is 0.
    """
    return bleu(list_of_references, hypotheses, max_n=max_n)


# --- Task 3: LLM-as-a-Judge  (judge_suite.py) --------------------------------
#
# A *rubric* is a dict:
#
#   {
#       "scale": [1, 5],                       # inclusive min / max score
#       "dimensions": {                        # name -> what the judge should assess
#           "coherence": "Is the text logically structured and readable?",
#           ...
#       },
#   }
#
# A *judge* is any callable ``judge(prompt: str) -> str`` (a Teacher Model behind
# an API, a local model, or a fake in the tests). The judge must answer with a
# JSON object that maps every dimension name to either an integer score or an
# object ``{"score": int, "reasoning": str}``. Real models wrap the JSON in prose or
# Markdown code fences, so parsing has to be robust.
#
# An *item* to grade is a dict ``{"instruction": str, "source": str, "response": str}``.


# --- Task 3: LLM-as-a-Judge  (judge_suite.py) --------------------------------


def run_build_judge_prompt(rubric: dict, item: dict) -> str:
    return judge_mod.build_judge_prompt(rubric, item)


def run_parse_judge_output(text: str, rubric: dict) -> dict[str, int]:
    return judge_mod.parse_judge_output(text, rubric)


def run_judge_batch(
    judge: Callable[[str], str],
    rubric: dict,
    items: list[dict],
    *,
    max_workers: int = 4,
    max_retries: int = 2,
) -> list[dict[str, int] | None]:
    return judge_mod.judge_batch(
        judge, rubric, items, max_workers=max_workers, max_retries=max_retries
    )


def run_judge_summary(
    results: list[dict[str, int] | None], rubric: dict
) -> dict[str, dict[str, float]]:
    return judge_mod.judge_summary(results, rubric)


# --- Task 4: Human Evaluation Baseline & Bias Detection  (bias_probe.py) ------


def run_cohens_kappa(
    rater_a: list[int], rater_b: list[int], weights: str | None = None
) -> float:
    return judge_mod.run_cohens_kappa(rater_a, rater_b, weights)


def run_pearson_correlation(x: list[float], y: list[float]) -> float:
    return judge_mod.run_pearson_correlation(x, y)


def run_build_pairwise_prompt(question: str, first: str, second: str) -> str:
    return judge_mod.run_build_pairwise_prompt(question, first, second)


def run_parse_pairwise_verdict(text: str) -> str:
    return judge_mod.run_parse_pairwise_verdict(text)


def run_position_bias_probe(judge: Callable[[str], str], cases: list[dict]) -> dict:
    return judge_mod.run_position_bias_probe(judge, cases)


def run_verbosity_bias_probe(judge: Callable[[str], str], cases: list[dict]) -> dict:
    return judge_mod.run_verbosity_bias_probe(judge, cases)


# --- Task 5: Cost & Latency Analysis ----------------------------------------


def get_cost_tracker(
    judge: Callable[[str], str],
    count_tokens: Callable[[str], int],
    input_price_per_million: float,
    output_price_per_million: float,
) -> Any:
    return judge_mod.CostTracker(
        judge, count_tokens, input_price_per_million, output_price_per_million
    )

def get_teacher_judge(base_url: str, model: str, api_key: str | None) -> Callable[[str], str]:
    """*Optional* — only used when ``PHASE4_JUDGE_URL`` is set.

    Return a ``judge(prompt) -> str`` callable backed by a real Teacher Model
    (GPT-4o, Claude, a local Llama-3-70B behind vLLM, ...), e.g. through an
    OpenAI-compatible ``POST {base_url}/v1/chat/completions`` endpoint with
    ``temperature=0``.
    """
    raise NotImplementedError


# ============================================================================
# Phase 5: Advanced RAG & Context Engineering  (Week 6 Days 4–5 + Week 7)
# ============================================================================
#
# Retrieval components receive their models as plain callables, so the tests can
# use small deterministic fakes and you can plug in real ones:
#
#   embed_fn(texts: list[str]) -> np.ndarray of shape (len(texts), dim)
#   llm(prompt: str) -> str
#   score_fn(pairs: list[tuple[query, passage]]) -> list[float]   (cross-encoder)
#
# "Cosine similarity" below always means the cosine of the raw vectors. Do not
# assume embed_fn returns unit vectors. Ranked lists are ordered best first.

# --- Part 1 · Task 1: Embedding Model Selection & Benchmarking -----------------


def run_recall_at_k(retrieved: list[list], relevant: list[set], k: int) -> float:
    """Mean over queries of ``|retrieved[i][:k] ∩ relevant[i]| / |relevant[i]|``."""
    return recall_at_k(retrieved, relevant,k)


def run_precision_at_k(retrieved: list[list], relevant: list[set], k: int) -> float:
    """Mean over queries of ``|retrieved[i][:k] ∩ relevant[i]| / k``."""
    return precision_at_k(retrieved, relevant, k)


def run_benchmark_embedder(
    embed_fn: Callable[[list[str]], NDArray],
    documents: list[str],
    queries: list[str],
    relevant: list[set[int]],
    ks: tuple[int, ...] = (5, 10),
) -> dict:
    """Benchmark one embedding model on a retrieval set.

    Embed all *documents* in one call to ``embed_fn`` and time that call. Embed
    *queries*, rank documents by cosine similarity, and compute recall@k against
    ``relevant`` (sets of document indices). Return a dict with:

        ``dimension``          – embedding dimension
        ``latency_ms_per_doc`` – milliseconds per document for the document embedding call
        ``recall@{k}``         – one entry per k in *ks*, e.g. ``"recall@5"``
    """
    return benchmark_embedder(embed_fn, documents, queries, relevant, ks)


def get_embedding_model(name: str) -> Callable[[list[str]], NDArray]:
    """*Optional* — only used when ``PHASE5_EMBEDDING_MODELS`` is set.

    Return an ``embed_fn`` for the named model, e.g.
    ``"sentence-transformers/all-MiniLM-L6-v2"`` or ``"BAAI/bge-large-en-v1.5"``.
    """
    return make_embedding_model(name)


# --- Part 1 · Task 2: Vector Database Integration ---------------------------------
#
# Metadata filters (``where``) use this syntax. Several fields are AND-ed together:
#
#   {"source": "wiki"}                          equality
#   {"year": {"$gte": 2020, "$lt": 2023}}       range: $gt, $gte, $lt, $lte (can be combined)
#   {"source": {"$in": ["wiki", "news"]}}       membership


def get_vector_store(dim: int) -> Any:
    """Return an empty collection in your vector database (Qdrant, ChromaDB or
    Weaviate, in-memory or local) for vectors of size *dim*, using cosine
    similarity. The object must provide:

    * ``upsert(ids: list[str], vectors: np.ndarray, metadatas: list[dict] | None = None)``:
      insert, or replace the vector *and* metadata of existing ids. Must accept
      batches of any size (split them up if your database has a limit).
    * ``delete(ids: list[str])``
    * ``count() -> int``
    * ``search(vector: np.ndarray, k: int, where: dict | None = None) -> list[tuple[str, float]]``:
      the ``k`` nearest ids (fewer if fewer match) with their cosine
      similarity, best first, keeping only items whose metadata matches *where*.

    Every call to ``get_vector_store`` must return a new, independent collection.
    """
    return ChromaStore(dim)


# --- Part 1 · Task 3: Chunking Strategy Comparison --------------------------------


def run_fixed_size_chunks(tokens: list, chunk_size: int, overlap: int) -> list[list]:
    """Fixed-size chunking with overlap over any token sequence.

    Chunks start at ``0, stride, 2·stride, …`` with ``stride = chunk_size − overlap``
    and hold up to *chunk_size* tokens. Stop after the first chunk that reaches
    the end of *tokens*. An empty input gives ``[]``. ``0 <= overlap < chunk_size``.
    """
    return fixed_size_chunks(tokens, chunk_size, overlap)


def run_recursive_split(
    text: str, chunk_size: int, separators: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")
) -> list[str]:
    """Recursive character splitting (without overlap) that respects boundaries.

    * Split *text* on the first separator in *separators* that occurs in it.
      Keep each separator at the *end* of the piece before it, so that
      ``"".join(chunks) == text`` holds exactly.
    * Greedily merge consecutive pieces while the merged chunk stays within
      *chunk_size* characters.
    * A piece longer than *chunk_size* on its own is split recursively with the
      remaining separators. ``""`` means "split into characters".
    * Every chunk is non-empty and at most *chunk_size* characters long.
    """
    return recursive_split(text, chunk_size, separators)


def run_parent_document_retrieval(
    query: str,
    parents: dict[str, str],
    embed_fn: Callable[[list[str]], NDArray],
    split_fn: Callable[[str], list[str]],
    k: int,
) -> list[str]:
    """Parent-Document Retriever: search small chunks, return whole documents.

    Split every parent document into child chunks with *split_fn*, embed the
    children, and rank them by cosine similarity to the embedded *query*. Walk
    that ranking and collect the parent id of each child, skipping parents you
    have already collected, until you have *k* parent ids (or run out). Return
    those parent ids.
    """
    return parent_document_retrieval(query, parents, embed_fn, split_fn, k)


# --- Part 2 · Task 4: Hybrid Search — BM25 + Dense + Reciprocal Rank Fusion -------


def get_bm25_index(corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> Any:
    """BM25 from scratch over a tokenized corpus.

    Return an object with ``get_scores(query_tokens: list[str]) -> np.ndarray``
    giving one score per document:

        score(D, Q) = Σ_{q in Q} IDF(q) · tf(q, D) · (k1 + 1) / (tf(q, D) + k1 · (1 − b + b · |D| / avgdl))
        IDF(q)      = ln(1 + (N − n(q) + 0.5) / (n(q) + 0.5))

    ``N`` is the number of documents, ``n(q)`` the number of documents that
    contain ``q``, ``|D|`` the length of D in tokens and ``avgdl`` the mean
    document length. Repeated query terms count once per occurrence. (This is the
    Lucene IDF. ``rank_bm25.BM25Okapi`` uses a different one, so do not wrap it.)
    """
    return BM25Index(corpus, k1, b)


def run_reciprocal_rank_fusion(rankings: list[list], k: int = 60) -> list[tuple[Any, float]]:
    """Fuse ranked lists with RRF: ``score(d) = Σ_r 1 / (k + rank_r(d))`` with
    1-based ranks, summing only over the lists that contain ``d``. Return every
    document as ``(doc_id, score)``, highest score first."""
    return run_RRF(rankings, k)


# --- Part 2 · Task 5: Re-ranking ---------------------------------------------------


def run_rerank(
    query: str,
    candidates: list[tuple[Any, str]],
    score_fn: Callable[[list[tuple[str, str]]], list[float]],
    top_n: int,
) -> list:
    """Re-rank ``(doc_id, text)`` candidates with a cross-encoder.

    Call ``score_fn`` *once* with all ``(query, text)`` pairs, sort by score
    (the earlier candidate wins a tie), and return the top *top_n* doc ids.
    """
    return rerank(query, candidates, score_fn, top_n)


def get_cross_encoder(name: str) -> Callable[[list[tuple[str, str]]], list[float]]:
    """*Optional* — only used when ``PHASE5_CROSS_ENCODER`` is set.

    Return a ``score_fn`` for e.g. ``"cross-encoder/ms-marco-MiniLM-L-12-v2"``.
    """
    raise NotImplementedError


# --- Part 2 · Task 6: Query Transformation ---------------------------------------


def run_hyde_retrieve(
    query: str,
    llm: Callable[[str], str],
    embed_fn: Callable[[list[str]], NDArray],
    search_fn: Callable[[NDArray, int], list],
    k: int,
    num_hypotheses: int = 1,
) -> list:
    """HyDE (Hypothetical Document Embeddings).

    Call ``llm`` *num_hypotheses* times with a prompt that contains *query* and
    asks for a passage answering it. Embed the generated passages (not the
    query), average their embeddings, and return ``search_fn(mean_vector, k)``.
    """
    return run_HyDE_retrieval(query,llm,embed_fn,search_fn, k, num_hypotheses)


def run_decompose_query(query: str, llm: Callable[[str], str]) -> list[str]:
    """Ask the LLM to break a complex, multi-hop *query* into simpler
    sub-queries (the prompt must contain *query*), and parse the reply as one
    sub-query per line.

    Strip list markers (``"1."``, ``"2)"``, ``"-"``, ``"*"``) and surrounding
    whitespace, and drop empty lines. If nothing is left, return ``[query]``.
    """
    return decompose_query(query, llm)


def run_decomposed_retrieve(
    query: str,
    llm: Callable[[str], str],
    retrieve_fn: Callable[[str], list],
    k: int,
    rrf_k: int = 60,
) -> list:
    """Query decomposition: retrieve for every sub-query from
    ``run_decompose_query`` with *retrieve_fn*, fuse the ranked lists with RRF
    (constant *rrf_k*), and return the top *k* doc ids."""
    return decomposed_retrieval(query,llm,retrieve_fn,k,rrf_k)


# --- Part 2 · Task 7: Context Window Engineering ---------------------------------


def run_build_context(chunks: list[str], scores: list[float], strategy: str, separator: str = "\n\n") -> str:
    """Join retrieved *chunks* (in retrieval order, with relevance *scores*)
    into one context string, joined with *separator*.

    * ``"naive"``           – keep the given order (plain stuffing)
    * ``"relevance_first"`` – most relevant chunk first
    * ``"relevance_last"``  – most relevant chunk last, right next to the question

    Sorting is stable: chunks with equal scores keep their given order.
    """
    return build_context(chunks, scores, strategy, separator)


def run_context_budget(
    chunks: list[str],
    scores: list[float],
    budget: int,
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
) -> list[str]:
    """Context budget manager: pick the chunks to put in a prompt with room
    for *budget* tokens.

    Visit chunks from most to least relevant (stable for ties). Take a chunk
    whole if its ``len(encode(chunk))`` fits in the remaining budget. Otherwise
    take ``decode`` of its first *remaining* tokens (if any remain) and stop.
    Return the selected texts in the order they were taken.
    """
    return context_budget(chunks, scores, budget, encode, decode)


# --- Part 2 · Tasks 4–8: The full pipeline  (rag_pipeline.py) ---------------------


def get_rag_pipeline(
    documents: dict[str, str],
    embed_fn: Callable[[list[str]], NDArray],
    llm: Callable[[str], str],
    *,
    encode: Callable[[str], list[int]],
    decode: Callable[[list[int]], str],
    context_budget: int,
    min_relevance: float,
    score_fn: Callable[[list[tuple[str, str]]], list[float]] | None = None,
    num_candidates: int = 20,
    top_n: int = 5,
) -> Any:
    """Your complete RAG pipeline over *documents* (``{doc_id: text}``, each one
    already a chunk). Return an object with:

    * ``retrieve(query) -> list[str]``: rank the documents that have a positive
      BM25 score (your own lowercase-word tokenization), rank *all* documents by
      dense cosine similarity (embed the documents once, when the pipeline is
      built), fuse the two rankings with RRF (k=60), take the top
      *num_candidates*, re-rank them with *score_fn* if given (one call), and
      return the top *top_n* doc ids.
    * ``answer(query) -> dict`` with keys ``answer`` (str), ``doc_ids`` and
      ``contexts`` (the ids and texts placed in the prompt), and ``abstained`` (bool):

      - If no document has a positive BM25 score *and* no document reaches a
        dense cosine similarity of *min_relevance*, abstain: do not call the
        LLM, return ``abstained=True`` and empty ``doc_ids`` / ``contexts``.
        This mitigates the "no relevant document in the corpus" failure mode.
      - Otherwise retrieve, fit the retrieved texts into *context_budget* tokens
        with ``run_context_budget`` (pass scores that keep the retrieval order,
        e.g. ``[top_n - i for i in range(top_n)]``), and call ``llm`` once with a prompt that contains the question and every
        selected context. Return the LLM's reply as ``answer``.
    """
    return RagPipeline(documents, embed_fn, llm, encode, decode, context_budget,
                       min_relevance, score_fn, num_candidates, top_n)


# --- Part 2 · Task 9: RAG Evaluation (Ragas-style metrics) ------------------------


def run_context_precision(retrieved: list, relevant: set) -> float:
    """Rank-aware context precision, as in Ragas:
    ``Σ_k precision@k · v_k / (number of relevant items in retrieved)`` with
    ``v_k = 1`` if the k-th retrieved item is relevant. 0.0 if none are."""
    return context_precision(retrieved, relevant)


def run_context_recall(retrieved: list, relevant: set) -> float:
    """Fraction of the *relevant* items that appear in *retrieved*."""
    return context_recall(retrieved, relevant)


def run_faithfulness(
    answer: str,
    contexts: list[str],
    extract_claims: Callable[[str], list[str]],
    is_supported: Callable[[str, str], bool],
) -> float:
    """Ragas faithfulness: split *answer* into claims with ``extract_claims``,
    check each one with ``is_supported(claim, context)`` where *context* is all
    *contexts* joined with ``"\\n\\n"``, and return the supported fraction.
    Return ``float("nan")`` if the answer has no claims."""
    return faithfulness(answer, contexts, extract_claims, is_supported)


def run_answer_relevancy(
    question: str,
    answer: str,
    generate_questions: Callable[[str, int], list[str]],
    embed_fn: Callable[[list[str]], NDArray],
    n: int = 3,
) -> float:
    """Ragas answer relevancy: generate *n* questions that *answer* would
    answer (``generate_questions(answer, n)``), and return the mean cosine
    similarity between the embedding of *question* and each generated question."""
    return answer_relevancy(question, answer, generate_questions, embed_fn, n)


# ============================================================================
# Phase 6: Fine-Tuning Essentials  (Weeks 8–9)
# ============================================================================
#
# Part 1 is conceptual and its main deliverable is the concept note. The
# adapters below are the small formulas you should be able to derive on a
# whiteboard (LoRA parameter count, memory, the LoRA update, the DPO loss).
# Part 2 is ``finetune.py`` (Hugging Face ``Trainer`` + ``peft``). The adapters
# here are the parts of that script you write yourself: the data quality pass,
# the split, chat-template tokenization with loss masking, the collator and the
# ``TrainingArguments`` config. The tests use a small fake tokenizer that has
# the same interface as a Hugging Face tokenizer, so they run offline and
# without ``transformers``. Pass a real ``AutoTokenizer`` in ``finetune.py``.
#
# LoRA notation (Hu et al., 2021), for a frozen weight W₀ of shape (d_out, d_in):
#
#   W′ = W₀ + (α / r) · B A        B: (d_out, r) initialised to 0
#                                  A: (r, d_in)  random
#   trainable parameters per adapted matrix: r · (d_in + d_out)
#
# Hugging Face Llama module names: ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``
# (attention) and ``gate_proj``, ``up_proj``, ``down_proj`` (SwiGLU MLP).
#
# Log-probabilities and loss masking follow the Hugging Face causal-LM
# convention: ``labels`` has the same shape as ``input_ids``, the logits at
# position t predict ``labels[t + 1]``, and a label of ``-100`` is ignored.

# --- Part 1 · Topics 2–3: Full fine-tuning vs. PEFT, LoRA ------------------------


def run_lora_trainable_params(config: dict, r: int, target_modules: list[str]) -> int:
    """Number of trainable LoRA parameters for a Llama model.

    *config* uses the Hugging Face ``LlamaConfig`` names: ``hidden_size``,
    ``intermediate_size``, ``num_hidden_layers``, ``num_attention_heads``,
    ``num_key_value_heads`` and optionally ``head_dim`` (default
    ``hidden_size // num_attention_heads``). Every module in *target_modules*
    is adapted in every layer, and each adapted matrix adds ``r · (d_in + d_out)``
    parameters. With GQA, ``k_proj`` and ``v_proj`` map ``hidden_size`` to
    ``num_key_value_heads · head_dim``. Raise ``ValueError`` for an unknown
    module name.
    """
    return lora.lora_trainable_params(config, r, target_modules)


def run_finetune_memory_gb(num_params: int, num_trainable_params: int, method: str) -> float:
    """Back-of-the-envelope GPU memory for fine-tuning, in GB (1 GB = 10⁹ bytes),
    without activations.

    Every *trainable* parameter costs 16 bytes with AdamW (weights, gradients
    and two optimizer moments). Frozen base weights cost 2 bytes (bf16) or 0.5
    bytes (4-bit NF4, ignoring the quantization constants).

    * ``"full"``  – all *num_params* are trainable: ``16 · num_params``
    * ``"lora"``  – bf16 frozen base + LoRA: ``2 · num_params + 16 · num_trainable_params``
    * ``"qlora"`` – NF4 frozen base + LoRA: ``0.5 · num_params + 16 · num_trainable_params``

    Raise ``ValueError`` for any other *method*.
    """
    return lora.finetune_memory_gb(num_params, num_trainable_params, method)


def run_lora_init(d_out: int, d_in: int, r: int) -> tuple[Float[Tensor, "r d_in"], Float[Tensor, "d_out r"]]:
    """Initialise one LoRA adapter and return ``(A, B)``.

    ``A`` has shape ``(r, d_in)`` and random, non-zero entries (e.g. Kaiming
    uniform, as in ``peft``) drawn from the global torch RNG. ``B`` has shape
    ``(d_out, r)`` and is all zeros, so ``ΔW = B A = 0`` and training starts
    exactly at the base model.
    """
    return lora.lora_init(d_out, d_in, r)


def run_lora_forward(
    x: Float[Tensor, "... d_in"],
    weight: Float[Tensor, "d_out d_in"],
    lora_A: Float[Tensor, "r d_in"],
    lora_B: Float[Tensor, "d_out r"],
    alpha: float,
    r: int,
) -> Float[Tensor, "... d_out"]:
    """Forward pass of a LoRA-adapted linear layer without a bias:
    ``x W₀ᵀ + (α / r) · (x Aᵀ) Bᵀ``. Do not build the ``(d_out, d_in)`` update
    ``B A``. Must support autograd and any leading dimensions."""
    return lora.lora_forward(x, weight, lora_A, lora_B, alpha, r)


def run_lora_merge(
    weight: Float[Tensor, "d_out d_in"],
    lora_A: Float[Tensor, "r d_in"],
    lora_B: Float[Tensor, "d_out r"],
    alpha: float,
    r: int,
) -> Float[Tensor, "d_out d_in"]:
    """Fold the adapter into the base weight: return ``W₀ + (α / r) · B A``.
    Do not modify *weight* in place."""
    return lora.lora_merge(weight, lora_A, lora_B, alpha, r)


# --- Part 1 · Topic 8: Preference alignment — DPO --------------------------------


def run_dpo_loss(
    policy_chosen_logps: Float[Tensor, " batch"],
    policy_rejected_logps: Float[Tensor, " batch"],
    reference_chosen_logps: Float[Tensor, " batch"],
    reference_rejected_logps: Float[Tensor, " batch"],
    beta: float,
) -> tuple[Float[Tensor, ""], Float[Tensor, " batch"], Float[Tensor, " batch"]]:
    """The DPO loss (Rafailov et al., 2023). The inputs are summed response
    log-probabilities ``log π(y | x)`` (see ``run_sequence_logprobs``).

        chosen_rewards   = β · (log π_θ(y_w | x) − log π_ref(y_w | x))
        rejected_rewards = β · (log π_θ(y_l | x) − log π_ref(y_l | x))
        loss             = mean(−log σ(chosen_rewards − rejected_rewards))

    Return ``(loss, chosen_rewards, rejected_rewards)``. The loss must stay
    finite for very large margins (use ``logsigmoid``).
    """
    return dpo.dpo_loss(policy_chosen_logps, policy_rejected_logps,
                        reference_chosen_logps, reference_rejected_logps, beta)


# --- Part 2 · Step 1: Dataset quality pass and split  (finetune.py) --------------
#
# Examples are dicts with (at least) ``"instruction"`` and ``"response"`` strings.


def run_quality_filter(examples: list[dict], min_response_words: int = 3) -> tuple[list[dict], dict[str, int]]:
    """Deduplicate and filter instruction data.

    Visit the examples in order and assign each one the first reason that applies:

    1. ``"empty"``     – ``instruction`` or ``response`` is empty or only whitespace
    2. ``"too_short"`` – ``response`` has fewer than *min_response_words*
       whitespace-separated words
    3. ``"duplicate"`` – an earlier *kept* example has the same normalised
       ``(instruction, response)`` pair, where normalising means lowercasing
       and collapsing all whitespace runs to one space (``" ".join(s.split()).lower()``)

    Return ``(kept, removed)``: the kept examples (the original dicts, in
    order) and the number removed for each reason. ``removed`` always has all
    three keys. Do not modify *examples*.
    """
    return quality_filter(examples, min_response_words)


def run_train_val_split(examples: list, val_fraction: float = 0.1, seed: int = 0) -> tuple[list, list]:
    """Shuffle with a generator seeded by *seed* (do not touch the global RNG)
    and split into ``(train, val)`` with ``round(len(examples) · val_fraction)``
    validation examples. Every example ends up in exactly one split. The same
    seed always gives the same split. Do not modify *examples*."""
    return train_val_split(examples,val_fraction,seed)


# --- Part 2 · Step 2: Preprocessing  (finetune.py) -------------------------------


def run_tokenize_with_loss_mask(
    tokenizer: Any, example: dict, max_length: int, system_prompt: str | None = None
) -> dict[str, list[int]]:
    """Format one example with the tokenizer's chat template, tokenize it and
    mask the prompt.

    * Messages: an optional ``{"role": "system", "content": system_prompt}``,
      then ``{"role": "user", "content": example["instruction"]}`` and
      ``{"role": "assistant", "content": example["response"]}``.
    * ``input_ids`` is ``tokenizer.apply_chat_template(messages, tokenize=True,
      return_dict=False)``. The template already adds the BOS token, so do not
      add it a second time (e.g. by calling ``tokenizer(text)`` on the
      rendered string).
    * The prompt is the same messages without the assistant turn, rendered
      with ``add_generation_prompt=True``. Its tokens are a prefix of
      ``input_ids``. Their labels are ``-100``. Every later position (the
      response and the end-of-turn tokens after it) has ``label = input_id``.
    * Truncate all three lists on the right to *max_length*. Do not pad.

    Return ``{"input_ids", "attention_mask", "labels"}`` as lists of ints of
    equal length, with ``attention_mask`` all ones.
    """
    return toknize_with_masking(tokenizer,example,max_length,system_prompt)


def run_collate(
    features: list[dict[str, list[int]]],
    pad_token_id: int,
    label_pad_token_id: int = -100,
    pad_to_multiple_of: int | None = None,
) -> dict[str, Int[Tensor, "batch seq"]]:
    """Pad a batch from ``run_tokenize_with_loss_mask`` on the right to the
    longest sequence (rounded up to *pad_to_multiple_of* if given), like
    ``DataCollatorForSeq2Seq``: ``input_ids`` with *pad_token_id*,
    ``attention_mask`` with 0 and ``labels`` with *label_pad_token_id*. Return
    ``torch.long`` tensors of shape ``(batch, seq)``. Do not modify *features*."""
    return collate(features,pad_token_id,label_pad_token_id,pad_to_multiple_of)


def run_masked_lm_loss(logits: Float[Tensor, "batch seq vocab"], labels: Int[Tensor, "batch seq"]) -> Float[Tensor, ""]:
    """Causal-LM loss with loss masking, as computed by Hugging Face models:
    the logits at position t predict ``labels[:, t + 1]``, positions with label
    ``-100`` are ignored, and the result is the mean cross-entropy over every
    remaining token in the batch."""
    return lora_module.masked_lm_loss(logits, labels)


def run_sequence_logprobs(logits: Float[Tensor, "batch seq vocab"], labels: Int[Tensor, "batch seq"]) -> Float[Tensor, " batch"]:
    """Sum of ``log p(labels[:, t + 1] | ids[:, ≤ t])`` over all positions whose
    label is not ``-100``, one value per sequence: the ``log π(y | x)`` that
    DPO compares between the policy and the reference model."""
    return dpo.sequence_logprobs(logits, labels)


# --- Part 2 · Steps 3–4: LoRA setup and training config  (finetune.py) -----------


def get_training_arguments_kwargs(
    output_dir: str,
    per_device_train_batch_size: int,
    num_devices: int = 1,
    effective_batch_size: int = 32,
    num_train_epochs: int = 1,
    seed: int = 42,
) -> dict:
    """The keyword arguments you pass to ``transformers.TrainingArguments``.
    Return a plain dict (the tests do not need ``transformers``) with at least:

        output_dir, seed, num_train_epochs, per_device_train_batch_size  – as given
        gradient_accumulation_steps – the smallest value with
                                      per_device · num_devices · accumulation ≥ effective_batch_size
        learning_rate      = 2e-4
        lr_scheduler_type  = "cosine"
        3% warmup          – ``warmup_steps=0.03`` (transformers ≥ 5, a float < 1 is a ratio)
                             or ``warmup_ratio=0.03`` (transformers 4.x)
        bf16               = True
        gradient_checkpointing = True
        logging_steps      = 1                 (per-step logging)
        eval_strategy      = "steps", with a positive integer eval_steps
        report_to          = "wandb"           (or a list containing it)
    """
    return lora_module.training_arguments_kwargs(
        output_dir, per_device_train_batch_size, num_devices,
        effective_batch_size, num_train_epochs, seed)


def get_lora_model(model: nn.Module, r: int, lora_alpha: int, lora_dropout: float, target_modules: list[str]) -> nn.Module:
    """*Optional* — only tested when ``transformers`` and ``peft`` are installed.

    Wrap a Hugging Face causal LM with ``peft.get_peft_model`` and
    ``LoraConfig(r, lora_alpha, lora_dropout, target_modules,
    task_type="CAUSAL_LM")``. Only the LoRA matrices may be trainable."""
    return lora_module.lora_model(model, r, lora_alpha, lora_dropout, target_modules)


def run_merge_lora_model(peft_model: nn.Module) -> nn.Module:
    """*Optional* — only tested when ``transformers`` and ``peft`` are installed.

    Return a plain model with every adapter folded into its base weight
    (``merge_and_unload``). It must give the same logits as *peft_model*."""
    return lora_module.merge_lora_model(peft_model)
