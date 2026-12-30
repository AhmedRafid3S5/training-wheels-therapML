"""LoRA from first principles (Phase 6, Part 1).

A frozen weight W0 of shape (d_out, d_in) gets a small trainable update:

    W = W0 + (alpha / r) * B @ A      A: (r, d_in), B: (d_out, r)
"""
import math

import torch


def lora_trainable_params(config, r, target_modules):
    """Count the trainable LoRA parameters of a Llama model.

    Each adapted matrix adds A (r x d_in) and B (d_out x r), so r * (d_in + d_out)
    parameters. Every layer has one copy of each target module.

    The key/value projections are smaller than the query projection because of
    grouped-query attention: there are fewer KV heads than query heads.
    """
    hidden = config["hidden_size"]
    inter = config["intermediate_size"]
    heads = config["num_attention_heads"]
    head_dim = config.get("head_dim", hidden // heads)
    q_dim = heads * head_dim
    kv_dim = config["num_key_value_heads"] * head_dim

    shapes = {  # module: (d_in, d_out)
        "q_proj": (hidden, q_dim),
        "k_proj": (hidden, kv_dim),
        "v_proj": (hidden, kv_dim),
        "o_proj": (q_dim, hidden),
        "gate_proj": (hidden, inter),
        "up_proj": (hidden, inter),
        "down_proj": (inter, hidden),
    }
    unknown = set(target_modules) - set(shapes)
    if unknown:
        raise ValueError(f"unknown module names: {sorted(unknown)}")

    per_layer = sum(r * sum(shapes[name]) for name in target_modules)
    return config["num_hidden_layers"] * per_layer


def finetune_memory_gb(num_params, num_trainable_params, method):
    """Estimate GPU memory for fine-tuning in GB (1e9 bytes), without activations.

    A trainable parameter costs 16 bytes with AdamW: 4 each for the weight, the
    gradient and the two moment estimates (all float32). A frozen weight is only
    stored: 2 bytes in bf16, 0.5 bytes in 4-bit NF4.
    """
    if method == "full":
        total = 16 * num_params
    elif method == "lora":
        total = 2 * num_params + 16 * num_trainable_params
    elif method == "qlora":
        total = 0.5 * num_params + 16 * num_trainable_params
    else:
        raise ValueError(f"unknown method: {method!r}")
    return total / 1e9


def lora_init(d_out, d_in, r):
    """Create one adapter: A random, B all zeros.

    B = 0 makes the update B @ A zero, so training starts exactly at the base
    model. A must not also be zero: then both gradients would be zero and the
    adapter could never learn. On the first step only B receives a gradient.
    """
    A = torch.empty(r, d_in)
    torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))  # same as peft; uses the global RNG
    B = torch.zeros(d_out, r)
    return A, B


def lora_forward(x, weight, lora_A, lora_B, alpha, r):
    """Apply the adapted layer: x W0^T + (alpha / r) * (x A^T) B^T.

    x goes down to r dimensions through A and back up through B. This never
    builds the large (d_out, d_in) matrix B @ A. Dividing by r keeps the size of
    the update similar when the rank changes.
    """
    return x @ weight.T + (alpha / r) * ((x @ lora_A.T) @ lora_B.T)


def lora_merge(weight, lora_A, lora_B, alpha, r):
    """Fold the adapter into the base weight: W0 + (alpha / r) * B @ A.

    After merging, inference is a single matrix multiply, with no extra latency.
    A new tensor is returned and the base weight is left unchanged.
    """
    return weight + (alpha / r) * (lora_B @ lora_A)
