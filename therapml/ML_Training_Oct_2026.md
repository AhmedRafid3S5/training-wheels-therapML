#  🧠 ML Engineer Training

---

## Overview

## Module 1: Foundations (Weeks 1–4)

The foundation. We strip away the "magic" of high-level APIs to understand the math and mechanics underneath.

* **Phase 1: Mathematical Foundations & PyTorch Internals** — Master the mathematical pillars (Linear Algebra, Calculus & Optimization, Probability & Information Theory) through neural network implementation. Build every PyTorch building block from scratch.  
* **Phase 2: Tokenization & Transformer Architecture** — Build a BPE tokenizer from scratch, implement the full attention stack (MHA, GQA, RoPE, KV-Cache), and assemble a complete Llama-style LLM trained end-to-end.

### Module 2: The LLM Engineering Stack (Weeks 5–8)

The specialization. A raw model is just a text predictor; here you learn the full lifecycle from inference to customization.

* **Phase 3: The LLM Lifecycle & Inference** — Map the end-to-end pipeline from pre-training to serving. Implement decoding strategies, post-training quantization, and local model serving.  
* **Phase 4: Modern LLM Evaluation** — Build a multi-layered evaluation framework using benchmarks, programmatic metrics, LLM-as-a-Judge, and human baselines.  
* **Phase 5: Advanced RAG & Context Engineering** — Master retrieval pipelines with embedding model selection, vector databases, hybrid search, re-ranking, and context window optimization.  
* **Phase 6: Fine-Tuning Deep Dive** — Implement LoRA from first principles, perform QLoRA fine-tuning, and align models with Direct Preference Optimization (DPO).

### Module 3: Capstone (Weeks 9–10)

The integration. Everything built in Modules 1 & 2 is assembled into a deployed, production-grade system.

* **Phase 7: Capstone Project — Domain-Expert AI System** — Build, evaluate, serve, containerize, and deliver a full-stack domain-specific AI assistant with a fine-tuned model, RAG pipeline, FastAPI backend, Docker deployment, and web UI.

## Phase 1: Mathematical Foundations & PyTorch Internals

* **Timeline:** Weeks 1–2  
* **Objective:** Build deep fluency in the mathematical pillars that underpin machine learning — **Linear Algebra**, **Calculus & Optimization**, **Probability & Information Theory** — and immediately apply that knowledge by building every neural network building block from scratch. By the end, you should be able to derive backpropagation by hand, explain why cross-entropy is the natural loss function for classification, and have a complete library of custom PyTorch components ready for the Llama build.

### Part 1: Math Through Implementation (Week 1\)

#### **Resources**

* **\[MML Book\]** *Mathematics for Machine Learning* by Deisenroth, Faisal & Ong: Chapters 2, 3, 4, 5, 6  
* **\[Deep Learning Book\]** *Deep Learning* by Goodfellow, Bengio & Courville: Chapter 2 (Linear Algebra), Chapter 3 (Probability & Information Theory), Chapter 4 (Numerical Computation)  
* **\[Info Theory\]** *Elements of Information Theory* by Cover & Thomas: Chapters 1–2 (Entropy, KL Divergence, Mutual Information)  
* **\[Convex Opt\]** *Convex Optimization* by Boyd & Vandenberghe: Chapter 9.3–9.4 (Gradient Descent convergence)  
* **3Blue1Brown:** *Essence of Linear Algebra* & *Calculus* series (YouTube)  
* **StatQuest (Josh Starmer):** *Probability*, *Maximum Likelihood*, *Cross-Entropy* videos (YouTube)  
* **Template Repo:** [therapml/training-wheels](https://github.com/rayhansefat-therap/training-wheels) (Fork and work on your own repository)

#### **Tasks**

1. **PCA from Scratch:** Implement Principal Component Analysis without using sklearn:  
   * Center the data (subtract mean).  
   * Compute the covariance matrix.  
   * Compute eigenvalues and eigenvectors (use numpy.linalg.eig).  
   * Project data onto the top-*k* principal components.  
   * Apply PCA to the MNIST dataset: visualize 10,000 digits projected onto 2 principal components, colored by label. Measure reconstruction error at *k*\=2,10,50,100,784.  
2. **SVD & Low-Rank Approximation:** Implement Truncated SVD. Use it to compress a grayscale image at different rank values (*r*\=1,5,10,50,100). Plot the Frobenius norm of the reconstruction error vs. rank. *This directly connects to why LoRA works in Phase 6\.*  
3. **Calculus — Backpropagation by Hand:** Derive the full gradient computation for a 2-layer MLP with Sigmoid activation, step by step:  
   * Forward pass equations.  
   * Loss function (MSE).  
   * Chain rule application through every layer.  
   * Explicit partial derivatives$\frac{∂L}{∂W2}$, $\frac{∂L}{∂W1}$, $\frac{∂L}{∂b2}$, $\frac{∂L}{∂b1}$  
   * Scan or typeset the derivation.  
4. **Maximum Likelihood Estimation (MLE):** Given a dataset of samples from a Gaussian distribution:  
   * Derive the MLE estimators for *μ* and *${\sigma }^{2}$*on paper.  
   * Implement MLE in Python: fit a Gaussian to data by maximizing the log-likelihood using gradient descent.  
   * Compare your gradient-descent solution against the closed-form MLE solution.  
   * *This is exactly what language model training does — maximizing the likelihood of the training data.*  
5. **Cross-Entropy Derivation:** Starting from KL divergence ${D}_{KL}(P||Q)$derive why minimizing cross-entropy *H*(*P*,*Q*) is equivalent to minimizing KL divergence when *P* is fixed. Write this up formally. This derivation explains *why cross-entropy is the standard loss function for classification*.  
6. **Information Theory Toolkit:** Implement the following from scratch (no library functions):  
   * entropy(P) — Shannon entropy of a discrete distribution.  
   * kl\_divergence(P, Q) — KL divergence between two distributions.  
   * cross\_entropy(P, Q) — Cross-entropy between two distributions.  
   * mutual\_information(X, Y) — Mutual information from a joint distribution table.  
   * Verify all implementations with known examples (e.g., entropy of a fair coin \= 1 bit).  
7. **Numerical Stability:** Write a script demonstrating "Underflow" by multiplying small probabilities until they become zero, then fix it using Log-Sum-Exp. Demonstrate "Overflow" with large exponents. Show both failure and fix. You may use C/C++ if needed for the low-level demonstration.  
8. **Optimization Deep Dive:** Implement and compare three optimizers from scratch, all fitting a linear regression to synthetic data:  
   * **SGD** (vanilla stochastic gradient descent), **SGD with Momentum, Adam**  
   * Plot the loss landscape (if 2D) and overlay the trajectory of each optimizer. Plot convergence speed (loss vs. iteration) for all three on the same chart.

#### Week 1 Deliverables

* 📄 **PDF Report:** Hand-derived backpropagation equations \+ MLE derivation \+ cross-entropy from KL divergence derivation.  
* 🐍 **Script:** stability\_demo.py showing log(∑(exp(*x*))) vs. naive summation and overflow/underflow cases.  
* 🐍 **Script:** pca\_mnist.py with 2D MNIST visualization and reconstruction error analysis.  
* 🐍 **Script:** svd\_compression.py with image compression at varying ranks.  
* 🐍 **Script:** info\_theory.py implementing entropy, KL divergence, cross-entropy, mutual information.  
* 🐍 **Script:** optimizer\_comparison.py with convergence plots for SGD vs. Momentum vs. Adam.  
* 📊 **W\&B / MLflow:** Begin experiment tracking from this phase (log optimizer comparison runs).

### Part 2: The PyTorch Toolbox — Building Blocks (Week 2\)

* **Focus:** Implementing the mathematical primitives from Part 1 as neural network components. You are building the "bricks" that will build the house.

#### Resources

* *Building a LLM From Scratch* (Chapter 2\) by Sebastian Raschka  
* *Karpathy's micrograd* — Understanding Autograd (YouTube)  
* *Deep Learning Book* by Goodfellow: Chapter 6 (Deep Feedforward Networks), Chapter 7 (Regularization), Chapter 8 (Optimization)

#### Tasks

1. **Autograd Intuition:**  
   * Watch Karpathy's *micrograd* video. Implement a minimal scalar-valued autograd engine (Value class with \+, \*, tanh, backward). Train a tiny MLP on a toy dataset.  
   * *Purpose:* Understand computational graphs and reverse-mode automatic differentiation before using torch.autograd.  
2. **Linear Layers & Initialization**  
   * Learn how matrix multiplication (*Wx*\+*b*) transforms data and why initializing weights correctly (Xavier/Kaiming) prevents gradients from exploding or vanishing early in training.  
   * Implement MyLinear: A class that performs xWT+b. Must support torch.autograd (register as nn.Module or use torch.autograd.Function).  
   * Implement Initialization: Kaiming He Normal and Xavier Glorot initialization manually for weights. Write a test that initializes a 50-layer MLP with each scheme and measures the variance of activations at each layer (should stay \~1.0 with correct init).  
3. **Activations**  
   * Learn how specific non-linearities shape the manifold of the data.  
   * Implement MySigmoid: The classic. Demonstrate the vanishing gradient problem by training a 10-layer MLP with Sigmoid vs. ReLU.  
   * Implement MySoftmax: Use the Log-Sum-Exp trick for numerical stability.  
   * Implement MyReLU: The standard baseline.  
   * Implement MyGELU: The tanh approximation used in GPT-2.  
   * Implement MySwiGLU: The Llama 3 standard. This is a gated activation:   
   * SwiGLU(x)=(Swish(xW1)⊙xW2)W3  
4. **Loss Functions**  
   * Learn how "Logits" are converted to probabilities and how Log-Space arithmetic prevents numerical underflow.  
   * Implement MyCrossEntropyLoss (combine log-softmax and NLL loss manually). Verify numerical equivalence with torch.nn.CrossEntropyLoss to within $1{0}^{-6}$  
   * Implement MyKLDivergenceLoss.  
5. **Optimization**  
   * Learn how gradients update weights and how Momentum/Adaptive stats help navigate complex loss landscapes.  
   * Implement MySGD: Stochastic Gradient Descent with Momentum.  
   * Implement MyAdamW: Adam with Decoupled Weight Decay. Implement all three bias-correction terms. Verify against torch.optim.AdamW by running both on the same initialization for 100 steps and comparing parameter values.  
6. **Regularization**  
   * Learn how to force the model to learn robust features rather than memorizing noise.  
   * Implement MyDropout: Implement "Inverted Dropout" (scale activations by $\frac{1}{1-p}$during training so no scaling is needed during inference).  
7. **Normalization & Residuals**  
   * Learn how to stabilize deep networks by controlling the mean and variance of activations (Internal Covariate Shift).  
   * Implement MyLayerNorm: Subtract mean, divide by standard deviation, apply learned *γ*,*β*.  
   * Implement MyRMSNorm: The Llama standard. Skip mean subtraction and only normalize by Root Mean Square.  
   * Implement a MyResidualBlock: Demonstrate that a 20-layer network trains successfully with residual connections but fails without them (plot both loss curves).  
8. **Integration Test — MNIST Classifier:**  
   * Build a simple MLP using *only your custom components* (MyLinear, MyReLU, MyDropout, MyLayerNorm, MyCrossEntropyLoss, MyAdamW).  
   * Train on MNIST. Achieve ≥97% test accuracy.  
   * *This validates that all your building blocks work together before moving to more complex architectures.*

#### Week 2 Deliverables

* 🐍 **Library:** library/ — Custom autograd engine, activations, optimizers, layers, normalization.  
* 🐍 **Tests:** tests/ — Unit comparison scripts verifying each custom component against PyTorch equivalents.  
* 📊 **Plots:** Vanishing gradient demo (Sigmoid vs. ReLU), 50-layer initialization variance, residual vs. non-residual training, MNIST training curves.  
* ✅ **MNIST:** ≥97% test accuracy using only custom components.

---

## Phase 2: Tokenization & Transformer Architecture

* **Timeline:** Weeks 3–4  
* **Objective:** Build the full text-processing and model architecture stack: a BPE tokenizer from scratch, every attention mechanism used in modern LLMs, and a complete Llama-style LLM trained end-to-end on TinyShakespeare.

### Part 1: Tokenization & Attention Mechanisms (Week 3\)

#### Resources

* **\[Video\]** *Let's build the GPT Tokenizer* by Andrej Karpathy (YouTube) — 2h deep dive  
* **\[Book\]** *Building a LLM From Scratch* (Chapters 2, 3, 4\) by Sebastian Raschka  
* *The Illustrated Transformer* by Jay Alammar  
* *Visual Intro to Transformers* by 3Blue1Brown  
* *Understanding Large Language Models* by Sebastian Raschka  
* *Understanding and Coding Self-Attention* by Sebastian Raschka  
* *Understanding and Coding KV Cache* by Sebastian Raschka  
* *The Annotated Transformer* (Harvard NLP)

#### Tokenization Tasks

1. **Byte Pair Encoding (BPE) from Scratch:**  
   * Implement a complete BPE tokenizer from scratch in Python (no `tiktoken`, no `sentencepiece`):  
     * `train(corpus,vocab_size)` — Learn merge rules from a training corpus.  
     * `encode(text) → list[int]` — Encode text into token IDs.  
     * `decode(token_ids) → str` — Decode token IDs back into text.  
   * Train on a subset of TinyShakespeare.  
   * Verify that `decode(encode(text)) == text` for all test strings (roundtrip invariant).  
2. **Vocabulary Size Experiment:**  
   * Train BPE tokenizers with vocab sizes $V\in \{256,1000,5000,10000,32000\}$.  
   * For each, measure: average tokens per sentence, compression ratio (bytes/token), and the ability to represent rare words.  
   * Plot compression ratio vs. vocab size. Discuss the trade-off between vocabulary size and sequence length.  
3. **Special Tokens & Edge Cases:**  
   * Add special tokens: `<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`.  
   * Handle edge cases: Unicode characters, emoji, whitespace normalization, mixed-language text.  
   * Document how your tokenizer handles each case.

#### Attention Tasks

4. **Scaled Dot-Product Attention:**  
   * Implement from scratch: $Attention(Q,\ K,\ V)\ =softmax(\frac{Q{K}^{T}}{\sqrt{{d}_{k}}})V{\ }$  
   * Explain on paper *why* we scale by $\sqrt{{d}_{k}}$ (hint: variance of dot products grows with dimension).  
5. **Causal Self-Attention:**  
   * Implement the full causal self-attention mechanism including the Q, K, V projections.  
   * Implement the "Causal Mask" (upper triangular mask set to $-\infty$) to prevent attending to future tokens.  
   * Visualize the attention weights as a heatmap for a sample input sequence.  
6. **Multi-Head Attention (MHA):**  
   * Implement splitting${d}_{model}$ into $h$ heads.  
   * Use transpose and view operations to compute attention for all heads in parallel (Batch Matrix Multiplication).  
   * Verify that your MHA output matches `torch.nn.MultiheadAttention` to within numerical tolerance.  
7. **Grouped Query Attention (GQA):**  
   * Implement GQA: use fewer Key-Value heads than Query heads (e.g., 8 Query heads, 2 KV heads).  
   * Compare memory footprint of MHA vs. GQA for a given ${d}_{model}$ and sequence length.  
   * *This is the default in Llama 3, Mistral, and Gemma. Not optional.*  
8. **Positional Embedding — Rotary Positional Embeddings (RoPE):**  
   * Implement RoPE from scratch. Generate the frequency matrix using ${\theta }_{i}=1000{0}^{-2i/d}$  
   * Apply rotation to Query and Key vectors.  
   * Demonstrate that attention scores between tokens at fixed relative distance remain constant regardless of absolute position.  
9. **KV-Cache for Efficient Inference:**  
   * Implement a KV-Cache that stores previously computed Key and Value tensors during autoregressive generation.  
   * Benchmark generation speed: with cache vs. without cache for sequences of length 128, 256, 512\. Plot tokens-per-second vs. sequence length.

#### Week 3 Deliverables

* 🐍 `tokenizer/` — BPE implementation, vocabulary experiments.  
* 🐍 `attention/` — All attention implementations (scaled dot-product, causal, MHA, GQA, RoPE, KV-Cache).  
* 📊 **Plots:** Compression ratio vs. vocab size, attention heatmaps, MHA vs. GQA memory comparison, KV-Cache speed benchmark.

### Part 2: The Assembly — Mini-Llama from Scratch (Week 4\)

* **Focus:** Assembling all components into a working LLM and training it end-to-end.

#### Resources

* **\[Paper\]** *LLaMA: Open and Efficient Foundation Language Models* by Touvron et al. (2023)  
* *Let's reproduce GPT-2 (124M)* by Andrej Karpathy (YouTube)  
* *Building a LLM From Scratch* (Chapters 4, 5\) by Sebastian Raschka

#### Tasks

1. **Architecture — Build "Mini-Llama 3":**  
   * Pre-normalization with `RMSNorm`.  
   * `SwiGLU` activation in the Feed-Forward Network.  
   * `RoPE` for positional embeddings.  
   * `GQA` (Grouped Query Attention) — **required**.  
   * Weight Tying: Tie the weights of the embedding layer and the final output projection layer.  
2. **The Assembly:**  
   * Create class `TransformerBlock(nn.Module)` — contains attention \+ FFN \+ residual connections \+ RMSNorm.  
   * Create class `MiniLlama(nn.Module)` that stacks $N$ blocks.  
   * **Model Parameter Audit:** Write a utility function that prints a table of every parameter tensor (name, shape, \# parameters, % of total). Know exactly how many parameters your model has and where they are.  
3. **The Training Loop:**  
   * Use your `MyAdamW` optimizer.  
   * Implement Gradient Clipping (`torch.nn.utils.clip_grad_norm_`, max\_norm=1.0).  
   * Implement a Learning Rate schedule: **Linear Warmup** (first 10% of steps) \+ **Cosine Decay** (remaining 90%).  
   * Implement **Mixed-Precision Training** using `torch.cuda.amp.autocast` and `GradScaler`. Compare training speed (steps/sec) in fp32 vs. bf16/fp16.  
   * Log everything to **W\&B / MLflow**: loss curves, learning rate schedule, gradient norms, generation samples.  
4. **Tokenization:** Use *your BPE tokenizer* from Part 1 (or `tiktoken` as a fallback). Do NOT use character-level tokenization — the model must learn subword representations.

5. **Evaluation Strategy:**  
   * **Dataset:** TinyShakespeare tokenized with your BPE tokenizer.  
   * **Metric 1 — Perplexity:** Compute perplexity \= ${e}^{cross-entropyloss}$ on a held-out validation set. Report perplexity, not just raw loss.  
   * **Metric 2 — Qualitative Generation:** Every 500 steps, generate 100 tokens with temperature $T\in \{0.1,0.7,1.0\}$:  
     * *Step 0:* `"aghjs djk"` (Random noise)  
     * *Step 500:* `"The and the of..."` (Learning common tokens)  
     * *Step 2000:* `"KING HENRY: What say you..."` (Learning grammar and structure)  
   * **Metric 3 — Gradient Health:** Plot gradient norms per layer over training. They should remain stable (no explosions, no vanishing).  
6. **Ablation Study:** Train at least two model variants to study the effect of a design choice:  
   * Example: RMSNorm vs. LayerNorm, SwiGLU vs. GELU, GQA vs. MHA, different model depths/widths.  
   * Compare perplexity and training speed. Write a short analysis.

#### Week 4 Deliverables

A GitHub repository structured as follows:

* `library/` — Custom autograd engine, activations, optimizers, layers, normalization.  
* `tokenizer/` — BPE implementation, vocabulary experiments.  
* `attention/` — All attention implementations.  
* `model.py` — The Mini-Llama architecture.  
* `train.py` — The training script with W\&B logging.  
* `tests/` — Unit comparison scripts verifying each custom component against PyTorch equivalents.  
* `logs/` — Loss curves, perplexity plots, gradient norms, and generated text samples.  
* `ablation/` — Ablation study results and analysis.  
* 📄 **PDF Report:** All hand-derived equations (backpropagation, MLE, cross-entropy, scaling factor for attention) \+ ablation analysis.

---

## Phase 3: The LLM Lifecycle & Inference

* **Timeline:** Week 5  
* **Objective:** Zoom out. Map the complete end-to-end pipeline from pre-training to production inference. Then zoom back in on three critical components: **decoding strategies** (how text is generated), **quantization** (how models are compressed), and **serving** (how models are deployed). By the end, you should be able to explain every stage of the LLM lifecycle and have hands-on experience with each.

### Resources

* *LLM Visualization* by Brendan Bycroft  
* *The LLM Course* by Maxim Labonne  
* *Developing an LLM from Scratch* by Sebastian Raschka  
* *Deep Dive into LLMs* by Andrej Karpathy (YouTube)  
* *Generation Configurations* by Chip Huyen  
* *Decoding Strategies in LLMs* by Maxim Labonne  
* *A Visual Guide to Quantization* by Maarten Grootendorst  
* *Introduction to Weight Quantization* by Maxim Labonne  
* *4-bit LLM Quantization with GPTQ* by Maxim Labonne  
* *Building LLM Apps for Production* by Chip Huyen  
* **\[Paper\]** *Efficient Memory Management for Large Language Model Serving with PagedAttention* (vLLM)  
* **\[Paper\]** *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT / RLHF)  
* **\[Paper\]** *Direct Preference Optimization: Your Language Model is Secretly a Reward Model* (DPO)

### Tasks

1. **Pipeline Mapping:** Draw a detailed, annotated diagram of the modern LLM lifecycle:

   * **Pre-training** → **Supervised Fine-Tuning (SFT)** → **Preference Alignment (RLHF / DPO)** → **Quantization** → **Serving & Inference**  
   * For each stage, annotate: input data format, computational cost, what changes in the model, and key papers.  
   * Include the DPO branch as the modern alternative to PPO-based RLHF. Explain the key difference (DPO eliminates the need for a separate reward model).  
2. **Decoding Strategies — Implementation:**

   * Using your Mini-Llama from Phase 2, implement the following decoding strategies from scratch:  
     * **Greedy Decoding:** Always pick the highest-probability token.  
     * **Temperature Sampling:** Scale logits by $T$ before softmax. Demonstrate output diversity at $T\in \{0.1,0.5,1.0,1.5\}$.  
     * **Top-k Sampling:** Zero out all logits except the top\-$k$.  
     * **Top-p (Nucleus) Sampling:** Zero out logits below the cumulative probability threshold $p$.  
     * **Combined:** Implement a `generate()` function that supports all strategies simultaneously (temperature \+ top-k \+ top-p).  
   * For each strategy, generate 10 completions from the same prompt and qualitatively compare diversity vs. coherence.  
   * Use your **KV-Cache** from Phase 2 Part 1 for all generations.  
3. **Post-Training Quantization — Hands On:**

   * Implement **naive INT8 quantization** from scratch:  
     * For each weight tensor $W$, compute scale $s=\frac{\max\limits_{}(|W|)}{127}$ and quantized weights `$W_q = \text{round}(W / s)$`.  
     * Store ${W}_{q}$ as `int8` and $s$ as `float32`.  
     * Implement dequantization: $W\approx {W}_{q}\cdot s$.  
   * Apply to your Mini-Llama. Measure:  
     * Model size reduction (bytes).  
     * Perplexity change on the validation set.  
     * Inference speed change.  
   * **GPTQ / AWQ exploration:** Use the `auto-gptq` or `autoawq` library to quantize a public model (e.g., Llama-3-8B) to 4-bit. Compare perplexity of the 4-bit model vs. the original fp16 model.  
4. **Model Serving — Local Deployment:**

   * Serve your Mini-Llama locally using **vLLM** or **Hugging Face TGI** (pick one).  
   * If your model is too small for vLLM, use a public model (e.g., Phi-3-mini or Llama-3-8B-Instruct).  
   * Write a load-testing script: send 10 concurrent requests and measure:  
     * Time to First Token (TTFT)  
     * Tokens per second (throughput)  
     * Total latency per request  
   * Compare serving performance: vLLM/TGI vs. naive PyTorch inference loop.

### Deliverables

* 🖼️ **Diagram:** An annotated visual map of the LLM lifecycle (Pre-training → SFT → DPO/RLHF → Quantization → Serving).  
* 🐍 **Script:** `decoding.py` implementing all decoding strategies with KV-cache.  
* 🐍 **Script:** `quantize.py` implementing INT8 quantization from scratch \+ perplexity comparison.  
* 📊 **Report:** Serving benchmark table (TTFT, throughput, latency) comparing serving frameworks.

---

## Phase 4: Modern LLM Evaluation

* **Timeline:** Week 6 (Days 1–3)  
* **Objective:** Build a comprehensive, multi-layered evaluation framework that combines **standard benchmarks**, **programmatic metrics**, **LLM-as-a-Judge**, and **human evaluation**. Learn to identify and mitigate evaluation biases. By the end, you should have a reusable evaluation toolkit.

### Resources

* *4 Main Approaches to LLM Evaluation* by Sebastian Raschka  
* *Hugging Face Evaluation Guidebook*  
* *Evaluating Large Language Model (LLM) Systems: Metrics, Challenges, and Best Practices*  
* *LLM Evaluation Metrics: The Ultimate LLM Evaluation Guide*  
* **\[Paper\]** *MMLU: Measuring Massive Multitask Language Understanding* by Hendrycks et al. (2021)  
* **\[Tool\]** `lm-evaluation-harness` by EleutherAI

### Tasks

1. **Benchmark Evaluation — MMLU:**

   * Run a subset of MMLU (3 subjects: Computer Science, Elementary Math, Jurisprudence) on your Mini-Llama from Phase 2\.  
   * **Implementation:** Use `lm-evaluation-harness` or write a simple few-shot loop.  
   * Compare your model's accuracy against a public baseline (GPT-2 small or Phi-1.5).  
>    * **Note:** Your Mini-Llama will likely score near 25% (random chance for 4-way MCQ). This is expected and correct — the point is to learn the evaluation framework, not to achieve SOTA. Document *why* your model scores randomly (insufficient training data, model scale, no instruction tuning).  
2. **Programmatic Metrics — NLG Evaluation:**

   * Generate 10 summaries (or completions) using your model (or a public model if quality is insufficient).  
   * Implement **ROUGE-L** from scratch (Longest Common Subsequence based scoring). Verify against the `rouge_score` library.  
   * Compute **BLEU-4** using `nltk.translate.bleu_score`. Understand the formula: n-gram precision with brevity penalty.  
   * Discuss limitations: why do ROUGE/BLEU fail for open-ended generation?  
3. **LLM-as-a-Judge:**

   * Write a structured evaluation prompt for a Teacher Model (GPT-4o, Claude, or a local Llama-3-70B) to grade Student Model outputs.  
   * Evaluation dimensions (scored 1–5 each):  
     * **Coherence** — Is the text logically structured and readable?  
     * **Informativeness** — Does it contain relevant, accurate information?  
     * **Faithfulness** — Is it grounded in the source material (no hallucination)?  
     * **Instruction Following** — Does it address the actual instruction/question?  
   * Use a JSON rubric format for structured output.  
   * Run the judge on your 10 summaries. Report mean and standard deviation per dimension.  
4. **Human Evaluation Baseline & Bias Detection:**

   * Manually grade 5 of the outputs yourself using the same rubric (1–5 on each dimension).  
   * Compute **inter-rater agreement** between human scores and LLM-judge scores (use Cohen's Kappa or Pearson correlation).  
   * **Bias probing:** Test for known LLM-judge biases:  
     * *Verbosity bias:* Generate two answers (one concise, one verbose but equivalent). Does the judge prefer the verbose one?  
     * *Position bias:* In a pairwise comparison, swap the order of two answers. Does the judge's preference change?  
   * Document findings.  
5. **Cost & Latency Analysis:**

   * Track the API cost (or local compute time) of running your entire evaluation suite.  
   * Report: cost per evaluation and total evaluation time.

### Deliverables

* 📊 **Evaluation Report:** MMLU scores table, ROUGE/BLEU results, LLM-judge scores with error bars, human vs. LLM-judge agreement analysis, bias probing results.  
* 🐍 `metrics.py`: ROUGE-L implemented from scratch \+ BLEU-4 usage.  
* 🐍 `judge_suite.py`: A reusable Python module that uses a Teacher Model to grade Student Model outputs using a configurable JSON rubric. Must support batch evaluation and structured JSON output parsing.  
* 🐍 `bias_probe.py`: Script testing for verbosity and position bias in LLM-as-a-Judge.

---

## Phase 5: Advanced RAG & Context Engineering

* **Timeline:** Week 6 (Days 4–5) \+ Week 7  
* **Objective:** Build a production-quality Retrieval-Augmented Generation system from the ground up. Master the full retrieval stack: **embedding model selection**, **vector database operations**, **chunking strategies**, **hybrid search**, **re-ranking**, **query transformation**, and **context window engineering**. Evaluate rigorously using automated frameworks.

### Resources

* *Everything You Need to Know About Production Ready RAG Systems* (Parts 1–3)  
* *Introducing Contextual Retrieval* by Anthropic  
* *Learn RAG From Scratch* by freeCodeCamp  
* *Unlocking LLM's Potential with RAG: A Complete Guide from Basics to Advanced Techniques*  
* **\[Paper\]** *Lost in the Middle: How Language Models Use Long Contexts* by Liu et al. (2023)  
* **\[Paper\]** *Precise Zero-Shot Dense Retrieval without Relevance Labels (HyDE)* by Gao et al. (2022)  
* **\[Paper\]** *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* by Lewis et al. (2020) — the original RAG paper  
* **\[Leaderboard\]** MTEB (Massive Text Embedding Benchmark) — for embedding model selection  
* **\[Tool\]** Ragas or DeepEval framework for RAG evaluation

### Part 1: Foundations — Embeddings & Storage (Week 6, Days 4–5)

#### Tasks

1. **Embedding Model Selection & Benchmarking:**

   * Select 2 embedding models of different size/quality from the MTEB leaderboard:  
     * Small: `all-MiniLM-L6-v2` (22M params)  
     * Large: `text-embedding-3-large` (API) or `bge-large-en-v1.5` (335M params)  
   * For each model, measure:  
     * Embedding latency (ms per document)  
     * Embedding dimension  
     * Retrieval quality on a held-out subset of NarrativeQA (Recall@5, Recall@10)  
   * Produce a comparison table. Select the best model for your pipeline and justify.  
2. **Vector Database Integration:**

   * Set up a vector database (choose one: **Qdrant**, **ChromaDB**, or **Weaviate**).  
   * Implement CRUD operations: insert, search (nearest neighbor), delete, update.  
   * Implement **metadata filtering** (e.g., filter by document source, date range).  
   * Benchmark search latency vs. brute-force cosine similarity at different collection sizes (1K, 10K, 100K documents).  
3. **Chunking Strategy Comparison:**

   * Filter the **NarrativeQA** dataset and select the top 10 documents based on the number of questions.  
   * Implement and compare three chunking strategies on these documents:  
     * **Fixed-Size Chunking** (e.g., 512 tokens with 50-token overlap)  
     * **Recursive Character Splitting** (respects paragraph/sentence boundaries)  
     * **Parent-Document Retriever** (retrieve small chunks, return the parent document)  
   * For each, measure: Retrieval Recall@5, average chunk size, number of chunks per document.  
   * Produce a comparison table.

### Part 2: Advanced Retrieval & Context Engineering (Week 7\)

#### Tasks

4. **Hybrid Search — BM25 \+ Dense \+ Reciprocal Rank Fusion (RRF):**

   * Implement **BM25** scoring from scratch (or use `rank_bm25`).  
   * Implement **Dense Retrieval** using your chosen embedding model \+ vector DB.  
   * Implement **Reciprocal Rank Fusion (RRF):** combine rankings from BM25 and dense retrieval using RRF(d) \= sum\_r (1 / (k \+ rank\_r(d))) where $k=60$.  
   * Compare retrieval quality: BM25 only vs. Dense only vs. Hybrid (RRF).  
5. **Re-ranking:**

   * Implement a re-ranking stage using a cross-encoder model (e.g., `cross-encoder/ms-marco-MiniLM-L-12-v2`).  
   * Pipeline: Retrieve top-20 via hybrid search → Re-rank → Return top-5.  
   * Measure improvement in Retrieval Precision@5 after re-ranking.  
6. **Query Transformation:**

   * Implement **HyDE (Hypothetical Document Embeddings):** Use an LLM to generate a hypothetical answer to the query, then embed the hypothetical answer and search for similar real documents.  
   * Implement **Query Decomposition:** For complex multi-hop questions, break the query into sub-queries using an LLM, retrieve for each sub-query, and merge results.  
   * Compare retrieval quality: original query vs. HyDE vs. decomposed queries.  
7. **Context Window Engineering:**

   * Implement and test different context construction strategies:  
     * **Naive stuffing:** Concatenate all retrieved chunks into the prompt.  
     * **Relevance-ordered:** Place most relevant chunks first (or last — test both, referencing the "Lost in the Middle" paper).  
   * Measure Answer Faithfulness for each strategy.  
   * Implement a **context budget manager:** Given a model's context window size, automatically select and truncate chunks to fit within the budget while maximizing relevance.  
8. **Failure Mode Analysis:**

   * Deliberately construct queries designed to break your RAG pipeline:  
     * Queries requiring multi-hop reasoning across documents.  
     * Queries with no relevant documents in the corpus.  
     * Adversarial queries (questions that resemble corpus content but ask something different).  
   * Document each failure mode and, where possible, implement a mitigation.  
9. **RAG Evaluation:**

   * Use the **Ragas** or **DeepEval** framework to evaluate your full pipeline on:  
     * **Context Precision** — Are the retrieved documents relevant?  
     * **Context Recall** — Did we retrieve all relevant documents?  
     * **Answer Faithfulness** — Is the answer grounded in the retrieved context?  
     * **Answer Relevancy** — Does the answer address the question?  
   * Report scores for your best pipeline configuration.

### Deliverables

* 📊 **Embedding Benchmark:** Table comparing embedding models on latency, dimension, and retrieval quality.  
* 📊 **Chunking Benchmark:** Table showing Retrieval Recall for each chunking strategy.  
* 📊 **Retrieval Benchmark:** Table comparing BM25 vs. Dense vs. Hybrid vs. Hybrid+Rerank.  
* 📊 **RAG Evaluation Report:** Ragas/DeepEval scores for the full pipeline.  
* 🐍 `rag_pipeline.py`: Complete pipeline with hybrid search, re-ranking, query transformation, and context budget management.  
* 📝 **Failure Mode Report:** Documented failure cases with analysis and mitigations.

---

