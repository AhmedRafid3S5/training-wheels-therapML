# Training Modules - TherapML

A structured training program for the TherapML team, covering foundational ML mathematics through hands-on PyTorch implementation. Fork this repo, implement each task inside `therapml/`, wire your code through `tests/adapters.py` (and `tests/adapters_0.py` for Phases 3–6), and run the automated test suite to validate both **correctness** and **performance**.

---

## Project Structure

```
therapml/                            # Your implementation goes here
├── __init__.py
tests/
├── adapters.py                      # Glue layer — connect your code to the tests (Phases 1–2)
├── adapters_0.py                    # Glue layer for Phases 3–6
├── conftest.py                      # Shared pytest fixtures & snapshot utilities
├── common.py                        # Shared constants (FIXTURES_PATH)
├── test_basic_tensor.py             # Pre-phase: tensor multiply & dot product
├── fixtures/                        # Pre-generated .npy data, reference checkpoint, tinyshakespeare.txt
├── _snapshots/                      # Reference outputs for RoPE / attention / transformer snapshot tests
│
├── phase_1/
│   ├── part_1/                      # Week 1 — Mathematical Foundations (NumPy)
│   │   ├── test_pca.py              # Task 1: PCA from scratch
│   │   ├── test_svd.py              # Task 2: SVD & low-rank approximation
│   │   ├── test_mle.py              # Task 4: Maximum likelihood estimation
│   │   ├── test_info_theory.py      # Task 6: Entropy, KL, cross-entropy, MI
│   │   ├── test_numerical_stability.py  # Task 7: Log-sum-exp stability
│   │   └── test_optimizers.py       # Task 8: SGD, Momentum, Adam (NumPy)
│   │
│   └── part_2/                      # Week 2 — PyTorch Toolbox
│       ├── test_autograd.py         # Task 1: Scalar autograd engine (Value class)
│       ├── test_linear.py           # Task 2: MyLinear + Kaiming/Xavier init
│       ├── test_activations.py      # Task 3: Sigmoid, ReLU, GELU, Softmax, SwiGLU
│       ├── test_loss.py             # Task 4: CrossEntropy, KL divergence
│       ├── test_optimizers.py       # Task 5: MySGD (momentum) + MyAdamW
│       ├── test_dropout.py          # Task 6: Inverted dropout
│       ├── test_normalization.py    # Task 7: LayerNorm, RMSNorm
│       └── test_mnist_integration.py  # Task 8: MNIST ≥97% with custom components
│
├── phase_2/
│   ├── conftest.py                  # Shared fixtures (TinyShakespeare slices, cached BPE training)
│   ├── common.py                    # Shared helpers (random attention weights, GQA→MHA expansion, benchmark)
│   │
│   ├── part_1/                      # Week 3 — Tokenization & Attention
│   │   ├── test_bpe.py              # Task 1: BPE train / encode / decode, round-trip
│   │   ├── test_vocab_size.py       # Task 2: Vocabulary-size experiment
│   │   ├── test_special_tokens.py   # Task 3: <PAD>/<BOS>/<EOS>/<UNK> + Unicode/emoji edge cases
│   │   ├── test_scaled_dot_product_attention.py  # Task 4: softmax(QKᵀ/√d_k)V
│   │   ├── test_causal_attention.py # Task 5: Causal self-attention with Q/K/V projections
│   │   ├── test_multihead_attention.py  # Task 6: MHA vs torch.nn.MultiheadAttention
│   │   ├── test_gqa.py              # Task 7: Grouped Query Attention
│   │   ├── test_rope.py             # Task 8: Rotary Positional Embeddings
│   │   └── test_kv_cache.py         # Task 9: KV-cache correctness, memory, speed-up
│   │
│   └── part_2/                      # Week 4 — Mini-Llama from Scratch
│       ├── test_transformer_block.py  # Tasks 1–2: Pre-norm RMSNorm + GQA/RoPE + SwiGLU block
│       ├── test_mini_llama.py       # Tasks 1–2: Full LM, weight tying, parameter count & audit
│       ├── test_training_loop.py    # Task 3: LR schedule, gradient clipping, mixed precision
│       ├── test_evaluation.py       # Task 5: Perplexity, temperature sampling / generation
│       └── test_tinyshakespeare_integration.py  # Tasks 3–5: End-to-end training on TinyShakespeare
│
├── phase_3/                         # Week 5 — LLM Lifecycle & Inference (adapters in adapters_0.py)
│   ├── conftest.py                  # Shared fixtures (small untrained Mini-Llama)
│   ├── common.py                    # Toy models, reference sampling distribution, state_dict size, distinct-n
│   ├── test_decoding.py             # Task 2: Greedy / temperature / top-k / top-p / combined + KV-cache
│   ├── test_quantization.py         # Task 3: INT8 absmax quantization of tensors and the Mini-Llama
│   ├── test_serving.py              # Task 4: Streaming loop, load-testing script (TTFT, throughput, latency)
│   └── test_inference_integration.py  # Tasks 2–3: Decoding + INT8 on a TinyShakespeare-trained Mini-Llama
│
├── phase_4/                         # Week 6 (Days 1–3) — Modern LLM Evaluation (adapters in adapters_0.py)
│   ├── conftest.py                  # Shared fixtures (small untrained Mini-Llama)
│   ├── common.py                    # Toy byte-level models, 3-subject MMLU-format set, rubric, summaries, fake judges
│   ├── test_mmlu.py                 # Task 1: MMLU prompt format, continuation log-likelihood, few-shot eval loop
│   ├── test_nlg_metrics.py          # Task 2: LCS, ROUGE-L from scratch, corpus BLEU-4, metric limitations
│   ├── test_llm_judge.py            # Tasks 3 & 5: Judge prompt, robust JSON parsing, batch judging, mean ± std, cost tracker
│   ├── test_bias_and_agreement.py   # Task 4: Cohen's kappa, Pearson, pairwise verdicts, position & verbosity bias probes
│   └── test_evaluation_integration.py  # Tasks 1–5: Evaluation toolkit on a TinyShakespeare-trained Mini-Llama
│
├── phase_5/                         # Weeks 6–7 — Advanced RAG & Context Engineering (adapters in adapters_0.py)
│   ├── common.py                    # Fake embedders (hashing / concept), hybrid corpus, encyclopedia, fake LLM
│   ├── part_1/                      # Week 6 (Days 4–5) — Embeddings & Storage
│   │   ├── test_embeddings.py       # Task 1: Recall@k / Precision@k, embedding model benchmark (dim, latency, recall)
│   │   ├── test_vector_store.py     # Task 2: Vector DB CRUD, metadata filters, recall vs. exact search, latency at 1K/10K/100K
│   │   └── test_chunking.py         # Task 3: Fixed-size, recursive splitting, parent-document retriever, comparison table
│   └── part_2/                      # Week 7 — Advanced Retrieval & Context Engineering
│       ├── test_hybrid_search.py    # Tasks 4–5: BM25, RRF, BM25 vs. dense vs. hybrid, cross-encoder re-ranking
│       ├── test_query_transformation.py  # Task 6: HyDE, query decomposition, multi-hop comparison
│       ├── test_context_engineering.py   # Task 7: Naive vs. relevance-ordered context, budget manager, lost in the middle
│       ├── test_rag_evaluation.py   # Task 9: Context precision / recall, faithfulness, answer relevancy (Ragas-style)
│       └── test_rag_pipeline.py     # Tasks 4–9: Full pipeline, abstention, failure modes, evaluation report
│
└── phase_6/                         # Weeks 8–9 — Fine-Tuning Essentials (adapters in adapters_0.py)
    ├── common.py                    # Llama-3 configs, fake HF-style chat tokenizer (Llama-3 / ChatML), reference losses
    ├── part_1/                      # Week 8 (Days 1–2) — Concepts: the whiteboard derivations
    │   ├── test_lora.py             # Topics 2–3: LoRA parameter count (GQA), full vs. LoRA vs. QLoRA memory, init, forward, merge
    │   └── test_dpo.py              # Topic 8: DPO loss, implicit rewards, β, summed response log-probs, toy optimisation
    └── part_2/                      # Weeks 8–9 — Hands-on: finetune.py (Trainer + peft)
        ├── test_data_quality.py     # Step 1: Dedup / filter with a removal log, seeded 90/10 split
        ├── test_preprocessing.py    # Step 2: Chat template, loss masking (-100), collator, masked causal-LM loss
        └── test_training_setup.py   # Steps 3–5: TrainingArguments config; optional peft LoRA count, merge_and_unload
```

---

## How It Works

Every test imports thin adapter functions from `tests/adapters.py` (Phases 1–2) or `tests/adapters_0.py` (Phases 3–6). Each adapter starts as `raise NotImplementedError`. Your job:

1. **Implement** the logic inside `therapml/` (create whatever modules and classes you need).
2. **Wire** your code into the adapter files — replace `raise NotImplementedError` with imports and calls to your implementation.
3. **Run** the tests to check both accuracy and latency.

> **Rule:** Never put implementation logic in `tests/adapters.py` or `tests/adapters_0.py`. It should contain only imports and one-liner wrappers.

---

## Getting Started

### 1. Fork & clone

```bash
git clone <your-fork-url>
cd training-wheels
```

### 2. Set up the environment

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies
uv sync
```

### 3. Run the tests

```bash
# Run everything
pytest -v

# Run a specific phase/part
pytest tests/phase_1/part_1/ -v        # Week 1 — Math foundations
pytest tests/phase_1/part_2/ -v        # Week 2 — PyTorch toolbox
pytest tests/phase_2/part_1/ -v        # Week 3 — Tokenization & attention
pytest tests/phase_2/part_2/ -v        # Week 4 — Mini-Llama
pytest tests/phase_3/ -v               # Week 5 — Decoding, quantization, serving
pytest tests/phase_4/ -v               # Week 6 — LLM evaluation
pytest tests/phase_5/part_1/ -v        # Week 6 — Embeddings, vector DB, chunking
pytest tests/phase_5/part_2/ -v        # Week 7 — Hybrid search, re-ranking, query transformation, context, RAG eval
pytest tests/phase_6/ -v               # Weeks 8–9 — LoRA / DPO derivations, fine-tuning data pipeline

# Run a single task
pytest tests/phase_1/part_1/test_pca.py -v

# Skip performance benchmarks during development
pytest tests/phase_1/part_1/ -v -k "not Performance"

# Skip the slow end-to-end training tests too
pytest tests/phase_2/ tests/phase_3/ tests/phase_4/ -v -k "not Performance and not Integration"
```

> Run `pytest` from the repository root. Snapshot tests load reference outputs from `tests/_snapshots/` using a relative path.

---

## Phase 1 — Task Reference

### Part 1: Mathematical Foundations (Week 1)

All implementations in this part use **NumPy only** (no PyTorch).

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_pca.py` | PCA from Scratch | `run_pca(data, k)` | Correct centering, eigenvalue ordering, reconstruction error ↓ with k, ≤50× latency |
| `test_svd.py` | SVD & Low-Rank | `run_truncated_svd(matrix, rank)` | U·S·Vᵀ = reconstruction, error ↓ with rank, ≤50× latency |
| `test_mle.py` | MLE Gaussian | `run_mle_gaussian(data)` | μ, σ² match closed-form within tolerance |
| `test_info_theory.py` | Info Theory Toolkit | `run_entropy`, `run_kl_divergence`, `run_cross_entropy_info`, `run_mutual_information` | H(fair coin)=1 bit, KL≥0, H(P,Q)=H(P)+KL(P‖Q) |
| `test_numerical_stability.py` | Log-Sum-Exp | `run_log_sum_exp(x)` | No overflow/underflow on extreme inputs, ≤20× latency |
| `test_optimizers.py` | Optimizer Comparison | `run_numpy_sgd_fit`, `run_numpy_sgd_momentum_fit`, `run_numpy_adam_fit` | Convergence on linear regression, momentum beats vanilla SGD |

### Part 2: The PyTorch Toolbox (Week 2)

All implementations use **PyTorch** and must be compatible with `torch.autograd`.

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_autograd.py` | Autograd Engine | `get_value_class()` → `Value` with +, \*, tanh, backward | Gradients match numerical check |
| `test_linear.py` | Linear + Init | `run_linear`, `run_kaiming_init`, `run_xavier_init` | Matches `F.linear`; Kaiming variance ≈ 2/fan\_in; 50-layer variance stable |
| `test_activations.py` | Activations | `run_sigmoid`, `run_relu`, `run_gelu`, `run_softmax`, `run_swiglu` | Match PyTorch equivalents; softmax numerically stable |
| `test_loss.py` | Loss Functions | `run_cross_entropy_loss`, `run_kl_divergence_loss` | Within 10⁻⁶ of `nn.CrossEntropyLoss`; shift-invariant; KL≥0 |
| `test_optimizers.py` | SGD + AdamW | `get_sgd_cls()`, `get_adam_cls()` | Match `torch.optim` weights after 100 & 1000 steps |
| `test_dropout.py` | Inverted Dropout | `run_dropout(input, prob)` | Correct drop ratio, 1/(1−p) scaling, E[out]=E[in] |
| `test_normalization.py` | LayerNorm + RMSNorm | `run_layernorm`, `run_rmsnorm` | Match PyTorch; zero-mean & unit-var for LayerNorm |
| `test_mnist_integration.py` | MNIST Classifier | `get_custom_mnist_model`, `get_custom_loss_fn`, `get_custom_optimizer` | **≥97% test accuracy** using only your custom components |

---

## Phase 2 — Task Reference

### Part 1: Tokenization & Attention Mechanisms (Week 3)

All attention adapters take plain weight tensors (no biases) and must support autograd and arbitrary leading batch dimensions.

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_bpe.py` | BPE from Scratch | `run_train_bpe`, `run_bpe_encode`, `run_bpe_decode`, `get_bpe_vocab` | Exact vocab size; ids 0–255 = raw bytes; merges follow pair frequency; `decode(encode(s)) == s` for every test string; ≥1.8 bytes/token on held-out text (V=1000); training ≤30 s, encoding ≥10 KB/s |
| `test_vocab_size.py` | Vocabulary Size Experiment | *(reuses the BPE adapters)* | Compression ratio ↑ and tokens/sentence ↓ as V ∈ {256, 512, 1000, 2000} grows; rare words still round-trip |
| `test_special_tokens.py` | Special Tokens & Edge Cases | `special_tokens=["<PAD>","<BOS>","<EOS>","<UNK>"]` | Each special token is one atomic id after the merges and is never learned as a merge; Unicode/emoji/whitespace round-trip losslessly; `<UNK>` never emitted; invalid UTF-8 decodes to U+FFFD |
| `test_scaled_dot_product_attention.py` | Scaled Dot-Product Attention | `run_scaled_dot_product_attention(Q, K, V, mask)` | Matches `F.scaled_dot_product_attention` + snapshots (values & gradients); stable for large scores; ≤20× latency |
| `test_causal_attention.py` | Causal Self-Attention | `run_causal_self_attention` | Matches PyTorch; no information flows from future tokens; ≤20× latency |
| `test_multihead_attention.py` | Multi-Head Attention | `run_multihead_self_attention` | Matches `torch.nn.MultiheadAttention` + snapshot; heads split in order and independent; ≤20× latency |
| `test_gqa.py` | Grouped Query Attention | `run_grouped_query_attention` | Matches `F.scaled_dot_product_attention(enable_gqa=True)`; equals MHA when `num_kv_heads == num_heads`; with RoPE equals MHA with repeated K/V weights; ≤20× latency |
| `test_rope.py` | RoPE | `run_rope`, `run_multihead_self_attention_with_rope` | Snapshots; θᵢ = θ^(−2i/d) with (2i, 2i+1) pairs; norm-preserving; q·k score depends only on relative position |
| `test_kv_cache.py` | KV-Cache | `get_kv_cached_attention`, `run_kv_cached_attention`, `get_kv_cache` | Prefill / token-by-token output = uncached output; K cached post-RoPE, V raw; GQA cache is `num_heads/num_kv_heads`× smaller; ≥3× faster decoding at seq_len 512 |

**Conventions the Part 1 tests rely on** (also documented in `tests/adapters.py`):

- **BPE:** byte-level. Token id `i < 256` is `bytes([i])`. Merges take ids 256, 257, … in the order they are learned, and special tokens come last. `vocab_size` counts all of them. Pre-tokenization and tie-breaking are up to you. Encoding must be lossless, so do not normalize whitespace.
- **Masks:** boolean, `True` = "may attend" (same as `F.scaled_dot_product_attention`).
- **Head layout:** projection rows are ordered head by head. In GQA, query head `i` uses KV head `i // (num_heads // num_kv_heads)`.
- **RoPE:** RoFormer-style interleaved pairs `(x[2i], x[2i+1])`. Positions broadcast against the leading dimensions.

### Part 2: The Assembly — Mini-Llama from Scratch (Week 4)

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_transformer_block.py` | TransformerBlock | `run_transformer_block` | Snapshot; GQA block = MHA block with repeated K/V; pre-norm residual structure; causal; ≤20× latency vs. a PyTorch-built-ins block |
| `test_mini_llama.py` | MiniLlama + Parameter Audit | `run_transformer_lm`, `get_mini_llama`, `run_parameter_audit` | Snapshots (full & truncated input); **exact parameter count** (tied embedding, GQA, SwiGLU, RMSNorm, no biases); single shared embedding/output matrix; initial loss within 1 nat of ln V; audit rows/percentages correct |
| `test_training_loop.py` | Training Loop | `run_lr_schedule`, `run_gradient_clipping` | Linear warmup (10%) → cosine decay to `min_lr`; clipping matches `clip_grad_norm_` and returns the pre-clip norm; model works under bf16 autocast (CPU). *GPU only:* fp16 + `GradScaler` training and fp32 vs. bf16 speed |
| `test_evaluation.py` | Evaluation | `run_perplexity`, `run_generate` | Perplexity = exp(CE), shift-invariant; `temperature=0` is greedy; samples follow softmax(logits/T); seeded generation is reproducible; context window cropping |
| `test_tinyshakespeare_integration.py` | End-to-End Training | *(reuses everything)* | Your BPE (V=512) + your `MiniLlama` + your `MyAdamW` (Phase 1) + schedule + clipping, 600 steps on TinyShakespeare: loss starts ≈ ln V and drops by >1.5 nats, gradient norms stay healthy, **validation perplexity < 0.5× the unigram baseline**, and samples at T ∈ {0.1, 0.7, 1.0} decode to text |

**Weight-dict layout for `run_transformer_block` / `run_transformer_lm`** (block keys are prefixed with `layers.{i}.` in the LM):

| Key | Shape | Meaning |
|---|---|---|
| `attn.q_proj.weight` | `(d_model, d_model)` | Query projection |
| `attn.k_proj.weight`, `attn.v_proj.weight` | `(num_kv_heads · d_head, d_model)` | Key / value projections (GQA) |
| `attn.output_proj.weight` | `(d_model, d_model)` | Output projection |
| `ln1.weight`, `ln2.weight` | `(d_model,)` | RMSNorm gains (eps = 1e-5) before attention / FFN |
| `ffn.w1.weight`, `ffn.w3.weight` | `(d_ff, d_model)` | SwiGLU gate / up projections |
| `ffn.w2.weight` | `(d_model, d_ff)` | SwiGLU down projection: `w2(SiLU(w1·x) ⊙ w3·x)` |
| `token_embeddings.weight`, `lm_head.weight` | `(vocab_size, d_model)` | LM only |
| `ln_final.weight` | `(d_model,)` | LM only — final RMSNorm |

> The reference checkpoint in `tests/fixtures/ts_tests/` is **untied**, so `run_transformer_lm` must be able to load a separate `lm_head`. The model returned by `get_mini_llama` must be **tied**.

> The ablation study (Task 6) is a written deliverable and has no automated tests.

---

## Phase 3 — Task Reference

### The LLM Lifecycle & Inference (Week 5)

Phase 3 adapters live in **`tests/adapters_0.py`**. The tests also reuse your Phase 1–2 adapters from `tests/adapters.py` (`get_mini_llama`, `run_perplexity`, the BPE adapters, `get_adam_cls`, `run_lr_schedule`, `run_gradient_clipping`), so those must already work.

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_decoding.py` | Decoding Strategies | `run_top_k_filter`, `run_top_p_filter`, `run_sample_next_token`, `run_decode` | Filters match hand-worked examples and a reference, and the top-p set is minimal; T=0 is argmax; sampled frequencies match temperature → top-k → top-p for 7 settings; `top_k=1` / tiny `top_p` equal greedy; diversity (distinct-2 over 10 completions) grows with T ∈ {0.1, 0.5, 1.0, 1.5}; **KV-cached decoding gives the same tokens as uncached** (greedy and seeded sampling) and is ≥2× faster for 400 tokens |
| `test_quantization.py` | Post-Training INT8 Quantization | `run_quantize_int8`, `run_dequantize_int8`, `run_quantize_model_int8` | `s = max\|W\|/127`, `W_q = round(W/s)` as int8, error ≤ s/2; an outlier visibly hurts precision; quantized Mini-Llama stores every weight matrix as int8 (tied matrix once, ≥3× smaller), leaves the original untouched, **equals an fp32 model with dequantized weights**, and still decodes with the KV-cache; forward ≤4× slower than fp32 |
| `test_serving.py` | Serving & Load Testing | `run_stream_decode`, `run_load_test`, *(optional)* `get_server_client` | Streaming is lazy (one model call per `next()`) and yields the same tokens as `run_decode`; against a fake server with known timings, TTFT / latency / tokens/sec / throughput are measured correctly, `concurrency` requests really run at once, and queueing time is not counted in TTFT; prints a serving benchmark table for 10 concurrent requests (naive PyTorch loop, plus your vLLM/TGI server if `PHASE3_SERVER_URL` is set) |
| `test_inference_integration.py` | Decoding + Quantization, End-to-End | *(reuses everything)* | Mini-Llama trained 600 steps on TinyShakespeare. 10 KV-cached completions per strategy: greedy identical, distinct-2 grows with T, low-T samples read as text. INT8 model: ≥3.5× smaller, **validation perplexity within 3% of fp32**, ≥95% top-1 agreement. Prints a size / perplexity / speed table |

**Conventions the Phase 3 tests rely on** (also documented in `tests/adapters_0.py`):

- **Sampling order:** temperature → top-k → top-p → sample with the global torch RNG. `temperature=0` is greedy and ignores the filters. `None` disables a filter. Filtered logits become `-inf`.
- **Top-p:** keep a token if the probability mass ranked *above* it is `< p`, so the most likely token is always kept.
- **KV-cache decoding:** `run_decode(..., use_kv_cache=True)` gets a Mini-Llama from `get_mini_llama` (or `run_quantize_model_int8`), with `len(prompt) + max_new_tokens <= context_length`, and must reset the cache on every call. The `use_kv_cache=False` path must work for any `(batch, seq) → (batch, seq, vocab)` module.
- **INT8:** symmetric, per-tensor, absmax. Only 2-D weights are quantized. The int8 tensors and scales must be in `state_dict()`, which is how model size is measured (shared tensors counted once).
- **Load test:** each item yielded by `send_request(prompt)` is one token. Times are measured from when `send_request` is called. `tokens_per_sec = num_tokens / latency`, and `throughput = total tokens / total_time`.

To include your vLLM / TGI server in the serving benchmark:

```bash
PHASE3_SERVER_URL=http://localhost:8000 PHASE3_SERVER_MODEL=microsoft/Phi-3-mini-4k-instruct \
    pytest tests/phase_3/test_serving.py -v -k Server
```

> Task 1 (lifecycle diagram), the GPTQ/AWQ 4-bit comparison on a public 8B model, and the vLLM/TGI vs. naive-loop write-up are written deliverables and have no required automated tests.

---

## Phase 4 — Task Reference

### Modern LLM Evaluation (Week 6, Days 1–3)

Phase 4 adapters live in **`tests/adapters_0.py`**. The integration test reuses your Phase 1–3 adapters (`get_mini_llama`, the BPE adapters, `get_adam_cls`, `run_lr_schedule`, `run_gradient_clipping`, `run_decode`).

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_mmlu.py` | Benchmark Evaluation — MMLU | `run_format_mmlu_prompt`, `run_continuation_logprob`, `run_mmlu_eval` | Exact MMLU / `lm-evaluation-harness` prompt; continuation log-likelihood matches hand computation and the chain rule, one forward pass, context truncated from the left to exactly `context_length`; an answer-key model scores 100%, a constant model its base rate, the right number of few-shot examples, micro-averaged accuracy, ties → lowest letter; ≤3× a reference loop |
| `test_nlg_metrics.py` | Programmatic Metrics | `run_lcs_length`, `run_rouge_l`, `run_bleu` | LCS on classic examples; ROUGE-L P/R/F1 with `rouge_score` tokenization (matches the library if installed); corpus BLEU with clipped precision, closest-reference brevity penalty and zero for missing n-grams (matches `nltk` if installed); a contradiction with high overlap beats a correct paraphrase; ≤3× (LCS) / ≤10× (BLEU) a reference |
| `test_llm_judge.py` | LLM-as-a-Judge + Cost & Latency | `run_build_judge_prompt`, `run_parse_judge_output`, `run_judge_batch`, `run_judge_summary`, `get_cost_tracker`, *(optional)* `get_teacher_judge` | Prompt carries the configurable JSON rubric and the item; parsing survives code fences, prose, invalid braces, nested `{"score", "reasoning"}`, case-insensitive keys and string scores, and raises `ValueError` on missing / non-integer / out-of-range scores; batch keeps order, runs exactly `max_workers` calls at once, retries unparsable replies and returns `None` after `1 + max_retries` failures; mean ± sample std per dimension; exact, thread-safe token / cost / latency accounting |
| `test_bias_and_agreement.py` | Human Baseline & Bias Detection | `run_cohens_kappa`, `run_pearson_correlation`, `run_build_pairwise_prompt`, `run_parse_pairwise_verdict`, `run_position_bias_probe`, `run_verbosity_bias_probe` | Kappa (unweighted / linear / quadratic) matches the textbook example and scikit-learn; human vs. judge agreement report; swapping answer order exposes a first-position judge (consistency 0, first-position rate 1) and a partially biased one exactly; asking in both orders cancels position bias and exposes a length-loving judge (verbose win rate 1) |
| `test_evaluation_integration.py` | Evaluation, End-to-End | *(reuses everything)* | Mini-Llama trained 600 steps on TinyShakespeare: MMLU-format benchmark near chance (an answer-key model gets 100%); 10 greedy completions have a higher ROUGE-L against the true continuation than an untrained model; a stand-in judge grades them in a batch with cost tracking, and the trained model is more coherent |

**Conventions the Phase 4 tests rely on** (also documented in `tests/adapters_0.py`):

- **MMLU:** examples are `{"question", "choices": [4], "answer": 0–3}`. The prompt ends with `"Answer:"`, and the letters are scored as the continuations `" A"` … `" D"`, encoded separately from the prompt.
- **Judge replies:** a JSON object mapping every rubric dimension to an integer (or `{"score": int, ...}`), anywhere in the reply. Pairwise replies are `{"winner": "A" | "B" | "tie"}`, where A is the answer shown first.
- **Bias probes:** every case is asked in both orders; a tie counts as half a win.

Optional real-world runs (skipped unless the variables are set):

```bash
# Grade the 10 summaries and probe biases with a real Teacher Model (OpenAI-compatible endpoint)
PHASE4_JUDGE_URL=https://api.openai.com PHASE4_JUDGE_MODEL=gpt-4o PHASE4_JUDGE_API_KEY=sk-... \
PHASE4_JUDGE_INPUT_PRICE=2.5 PHASE4_JUDGE_OUTPUT_PRICE=10 \
    pytest tests/phase_4/ -v -k Teacher

# Real MMLU subjects (Computer Science, Elementary Math, Jurisprudence) from the original MMLU data/ directory
PHASE4_MMLU_DIR=~/data/mmlu/data pytest tests/phase_4/test_evaluation_integration.py -v -k MMLU

# Compare against the reference libraries
uv pip install rouge-score nltk scikit-learn
```

> The evaluation report (tables, error bars, discussion of why ROUGE / BLEU fail on open-ended text, the public-baseline comparison) is a written deliverable and has no automated tests.

---

## Phase 5 — Task Reference

### Advanced RAG & Context Engineering (Week 6 Days 4–5 + Week 7)

Phase 5 adapters live in **`tests/adapters_0.py`**. Models are passed in as plain callables: `embed_fn(texts) -> (n, dim) array`, `llm(prompt) -> str`, `score_fn([(query, passage), ...]) -> [float]`. The tests use small deterministic fakes, so they run offline. Plug in real models for your own experiments.

#### Part 1: Foundations — Embeddings & Storage (Week 6, Days 4–5)

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_embeddings.py` | Embedding Model Benchmarking | `run_recall_at_k`, `run_precision_at_k`, `run_benchmark_embedder`, *(optional)* `get_embedding_model` | Metrics on hand-worked examples; benchmark reports dimension, ms/document (all documents embedded in one timed call) and Recall@5/@10 matching a brute-force reference; the better model wins the comparison table |
| `test_vector_store.py` | Vector Database Integration | `get_vector_store` (Qdrant / ChromaDB / Weaviate wrapper) | Insert / search / update-by-upsert / delete / count; scores are cosine similarities; filters (`=`, `$gt/$gte/$lt/$lte`, `$in`, AND) match brute force; ≥95% recall@10 vs. exact search; at 100K documents search is ≤5× NumPy brute force |
| `test_chunking.py` | Chunking Strategy Comparison | `run_fixed_size_chunks`, `run_recursive_split`, `run_parent_document_retrieval` | Fixed-size windows with exact overlap; recursive splitting is lossless, bounded, respects paragraph → line → sentence → word boundaries and merges greedily; parent retriever returns unique parents in rank order; comparison table (Recall@5, avg chunk size, chunks/doc) where parent-document retrieval wins; splitting 1.1 MB < 3 s |

#### Part 2: Advanced Retrieval & Context Engineering (Week 7)

| Test File | Task | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_hybrid_search.py` | Hybrid Search + Re-ranking | `get_bm25_index`, `run_reciprocal_rank_fusion`, `run_rerank`, *(optional)* `get_cross_encoder` | BM25 (Lucene IDF) matches a hand example and a reference for several `k1`/`b`; TF saturation, IDF and length normalisation behave; exact RRF scores; on a corpus of product-code and synonym queries BM25 and dense each reach Recall@5 = 0.5 and **hybrid reaches 1.0**; re-ranking scores all candidates in one call and lifts Precision@5 from 0 to 0.8; BM25 ≤5× a reference |
| `test_query_transformation.py` | Query Transformation | `run_hyde_retrieve`, `run_decompose_query`, `run_decomposed_retrieve` | HyDE embeds and averages the LLM's hypothetical answers (not the query) and finds a document the raw query misses; sub-query parsing handles numbered / bulleted lists; sub-query results are fused with RRF; on multi-hop questions decomposition reaches Recall@2 = 1.0 and beats the original query |
| `test_context_engineering.py` | Context Window Engineering | `run_build_context`, `run_context_budget` | Naive / relevance-first / relevance-last ordering (stable ties); budget manager keeps the best chunks whole, truncates the first one that does not fit, fills but never exceeds the budget; **"lost in the middle"**: naive stuffing gives faithfulness 0, relevance-ordered contexts give 1.0 |
| `test_rag_evaluation.py` | RAG Evaluation | `run_context_precision`, `run_context_recall`, `run_faithfulness`, `run_answer_relevancy` | Ragas definitions with the LLM steps passed in: rank-aware context precision, context recall, supported-claim fraction (NaN without claims), mean cosine of generated questions |
| `test_rag_pipeline.py` | Full Pipeline + Failure Modes | `get_rag_pipeline` | Hybrid retrieval answers both query types with the right document first, documents embedded once, cross-encoder re-ranks the RRF candidates; the prompt holds the question and the in-budget contexts; **abstains without calling the LLM** when nothing is relevant; multi-hop and adversarial queries documented; evaluation report with context precision = recall = faithfulness = 1.0 |

**Conventions the Phase 5 tests rely on** (also documented in `tests/adapters_0.py`):

- **Cosine similarity** is always computed on the raw vectors. Fake embedders do not return unit vectors.
- **Ranked lists** are best first. RRF uses 1-based ranks: `score(d) = Σ 1 / (k + rank)`, with `k = 60` unless given.
- **Pipeline retrieval:** BM25 ranks only documents with a positive score, dense ranks all documents, both are fused with RRF, then the top `num_candidates` are re-ranked. The pipeline abstains when no document has a positive BM25 score *and* none reaches `min_relevance` cosine similarity.
- **Context budget:** tokens are counted with the given `encode`. The first chunk that does not fit is truncated to the remaining tokens, and selection stops there.

Optional real-model runs (skipped unless the variables are set; need `sentence-transformers`):

```bash
PHASE5_EMBEDDING_MODELS=sentence-transformers/all-MiniLM-L6-v2,BAAI/bge-large-en-v1.5 \
    pytest tests/phase_5/part_1/test_embeddings.py -v -k RealModels
PHASE5_CROSS_ENCODER=cross-encoder/ms-marco-MiniLM-L-12-v2 \
    pytest tests/phase_5/part_2/test_hybrid_search.py -v -k RealCrossEncoder
```

> NarrativeQA benchmarks, Ragas / DeepEval framework runs, and the failure-mode report are written deliverables. The tests use TinyShakespeare and small synthetic corpora with known answers so they run offline.

---

## Phase 6 — Task Reference

### Fine-Tuning Essentials (Weeks 8–9)

Phase 6 adapters live in **`tests/adapters_0.py`**. The phase is mostly conceptual. Part 1 tests the formulas you must be able to derive on a whiteboard. Part 2 tests the pieces of `finetune.py` that you write yourself around `transformers.Trainer` and `peft`. A small fake tokenizer with the Hugging Face interface (`apply_chat_template`, `decode`, `pad_token_id`, …) stands in for the real one, so the tests run offline and do not need `transformers`. In `finetune.py`, pass the same functions a real `AutoTokenizer`.

#### Part 1: Concepts (Week 8, Days 1–2)

| Test File | Topic | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_lora.py` | Full FT vs. PEFT, LoRA | `run_lora_trainable_params`, `run_finetune_memory_gb`, `run_lora_init`, `run_lora_forward`, `run_lora_merge` | `r·(d_in + d_out)` per matrix with GQA-sized `k_proj`/`v_proj`: **41,943,040** for Llama-3-8B at r=16 on all 7 projections (3,407,872 for q/v at r=8; 11,272,192 for Llama-3.2-1B); memory 16 B/trainable param + 2 B (bf16) or 0.5 B (NF4) per frozen param, so full FT of 8B ≈ 128 GB and QLoRA < 8 GB; `B = 0`, `A` random, so ΔW = 0 and only `B` gets the first gradient; `x W₀ᵀ + (α/r)(x Aᵀ)Bᵀ` equals the merged weight `W₀ + (α/r)BA`, ΔW has rank r, merging is reversible |
| `test_dpo.py` | Preference alignment (DPO) | `run_dpo_loss`, `run_sequence_logprobs` | Hand-worked loss and implicit rewards `β·log(π_θ/π_ref)`; `ln 2` when policy = reference; only the log-ratios matter; larger β sharpens the loss; finite for huge margins; gradients raise `y_w` and lower `y_l`; summed response log-probs ignore prompt / padding; DPO on a toy policy drives the loss from ln 2 to < 0.1 |

#### Part 2: Hands-On — LoRA Fine-Tuning with the Hugging Face Trainer (`finetune.py`)

| Test File | Step | What You Implement | Key Acceptance Criteria |
|---|---|---|---|
| `test_data_quality.py` | 1. Dataset | `run_quality_filter`, `run_train_val_split` | Empty → too short → duplicate (case/whitespace-normalised `(instruction, response)` pair, first one kept), one reason per removed example, removal log always has all three keys; seeded, shuffled, reproducible 90/10 partition that leaves the global RNG alone; 50K examples < 2 s |
| `test_preprocessing.py` | 2. Preprocessing | `run_tokenize_with_loss_mask`, `run_collate`, `run_masked_lm_loss` | `input_ids` come from the tokenizer's own chat template (Llama-3 and ChatML), **BOS exactly once**; prompt, system prompt and assistant header labelled `-100`; decoding the remaining labels gives exactly the response and its end-of-turn token; right truncation; collator pads `pad`/`0`/`-100` on the right with `pad_to_multiple_of`; shifted loss over response tokens only, prompt and padding get no gradient, padding does not change the loss |
| `test_training_setup.py` | 3–5. LoRA, training, merge | `get_training_arguments_kwargs`, *(optional)* `get_lora_model`, `run_merge_lora_model` | lr 2e-4, cosine, 3% warmup (`warmup_steps=0.03` on transformers ≥ 5, `warmup_ratio` on 4.x), smallest gradient accumulation reaching an effective batch of 32, bf16, gradient checkpointing, per-step logging, step-based eval, W&B; accepted by `TrainingArguments` if `transformers` is installed. With `transformers` + `peft` (tiny random Llama, offline): only `lora_` params trainable and **their count equals your derivation**, adapter model starts at the base model, `merge_and_unload` gives the same logits with no extra parameters, `run_masked_lm_loss` equals the HF model's loss |

**Conventions the Phase 6 tests rely on** (also documented in `tests/adapters_0.py`):

- **LoRA:** `W′ = W₀ + (α / r)·BA` with `W₀: (d_out, d_in)`, `B: (d_out, r)` zero-initialised and `A: (r, d_in)` random. Llama module names follow Hugging Face (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), and configs use `LlamaConfig` keys.
- **Labels:** Hugging Face causal-LM convention. The logits at position t predict `labels[t + 1]`, and `-100` is ignored. The prompt is the conversation without the assistant turn, rendered with `add_generation_prompt=True`.
- **Tokenization:** `apply_chat_template(messages, tokenize=True, return_dict=False)`. The template already adds BOS, so do not tokenize the rendered string again.

Optional runs (skipped unless available):

```bash
# peft / transformers checks on a tiny random Llama (no download)
uv pip install transformers peft
pytest tests/phase_6/part_2/test_training_setup.py -v

# Loss masking with a real chat template (downloads the tokenizer)
PHASE6_TOKENIZER=meta-llama/Llama-3.2-1B-Instruct pytest tests/phase_6/part_2/test_preprocessing.py -v -k RealTokenizer
```

> The concept note, the full `finetune.py` run on Llama-3-8B-Instruct, the W&B loss curves, the Hub adapter with its model card, and the base vs. fine-tuned evaluation table (judge suite + MMLU forgetting, reusing Phase 4) are written deliverables and have no automated tests.

---

## Test Philosophy

Every test file validates two dimensions:

- **Accuracy** — Correctness against PyTorch references, analytical closed-forms, or known values.
- **Latency** — Performance benchmarks comparing your implementation to a reference. Tests assert your code runs within a reasonable multiple (typically 20–100×) of the optimized baseline.

Where no PyTorch reference exists (BPE tokenizer, KV-cache), the latency tests use generous absolute budgets or relative speed-ups instead. Tests that need a CUDA GPU are skipped automatically on CPU-only machines.

During development, skip latency tests with `-k "not Performance"` and focus on getting the math right first.

---

## Dependencies

Managed via [uv](https://docs.astral.sh/uv/). Key packages:

| Package | Purpose |
|---|---|
| `torch ≥2.10` | PyTorch framework |
| `numpy ≥2.4` | Numerical computing |
| `pytest ≥9.0` | Test runner |
| `jaxtyping ≥0.3` | Tensor shape annotations |
| `einops ≥0.8` | Tensor reshaping utilities |
| `tqdm ≥4.67` | Progress bars in benchmarks |