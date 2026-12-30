"""Phase 6 · Part 1 · Topics 2–3 — Full fine-tuning vs. PEFT, and LoRA

Tests validate the whiteboard derivations behind the concept note:

* ``run_lora_trainable_params``: ``r · (d_in + d_out)`` per adapted matrix,
  across any subset of the 7 Llama projections, with GQA making ``k_proj`` /
  ``v_proj`` smaller. Checked against the numbers ``peft`` prints for
  Llama-3-8B and Llama-3.2-1B,
* ``run_finetune_memory_gb``: 16 bytes per trainable parameter, 2 / 0.5 bytes
  per frozen bf16 / NF4 weight (full fine-tuning of an 8B model ≈ 128 GB),
* ``run_lora_init``: ``B = 0`` and ``A`` random, so ``ΔW = 0`` at step 0 and
  only ``B`` gets a gradient on the first step,
* ``run_lora_forward`` / ``run_lora_merge``: ``W′ = W₀ + (α / r) · B A``. The
  adapter path and the merged weight give the same outputs, and merging is
  reversible.
"""

import math

import pytest
import torch

from tests.adapters_0 import (
    run_finetune_memory_gb,
    run_lora_forward,
    run_lora_init,
    run_lora_merge,
    run_lora_trainable_params,
)
from tests.phase_6.common import ALL_PROJECTIONS, LLAMA_3_2_1B, LLAMA_3_8B, LLAMA_3_8B_NUM_PARAMS

# ============================================================================
# Trainable-parameter count
# ============================================================================


class TestLoraParamCount:
    def test_llama3_8b_all_projections_r16(self):
        # What ``print_trainable_parameters()`` reports for the Phase 6 config.
        assert run_lora_trainable_params(LLAMA_3_8B, 16, ALL_PROJECTIONS) == 41_943_040

    def test_llama3_8b_q_v_only_r8(self):
        # The original LoRA paper setting (W_q and W_v only).
        assert run_lora_trainable_params(LLAMA_3_8B, 8, ["q_proj", "v_proj"]) == 3_407_872

    def test_llama3_2_1b_all_projections_r16(self):
        assert run_lora_trainable_params(LLAMA_3_2_1B, 16, ALL_PROJECTIONS) == 11_272_192

    @pytest.mark.parametrize(
        "module, per_layer_per_rank",
        [
            ("q_proj", 4096 + 4096),
            ("k_proj", 4096 + 1024),  # GQA: 8 KV heads · 128 = 1024 outputs
            ("v_proj", 4096 + 1024),
            ("o_proj", 4096 + 4096),
            ("gate_proj", 4096 + 14336),
            ("up_proj", 4096 + 14336),
            ("down_proj", 14336 + 4096),
        ],
    )
    def test_each_projection(self, module, per_layer_per_rank):
        assert run_lora_trainable_params(LLAMA_3_8B, 1, [module]) == 32 * per_layer_per_rank

    def test_linear_in_rank_and_additive_over_modules(self):
        base = run_lora_trainable_params(LLAMA_3_8B, 1, ALL_PROJECTIONS)
        for r in (4, 8, 16, 64):
            assert run_lora_trainable_params(LLAMA_3_8B, r, ALL_PROJECTIONS) == r * base
        parts = sum(run_lora_trainable_params(LLAMA_3_8B, 4, [m]) for m in ALL_PROJECTIONS)
        assert parts == run_lora_trainable_params(LLAMA_3_8B, 4, ALL_PROJECTIONS)

    def test_head_dim_defaults_to_hidden_over_heads(self):
        cfg = {**LLAMA_3_8B, "head_dim": 128}
        assert run_lora_trainable_params(cfg, 16, ALL_PROJECTIONS) == run_lora_trainable_params(
            LLAMA_3_8B, 16, ALL_PROJECTIONS
        )
        # An explicit head_dim that differs from hidden / heads changes q, k, v and o.
        odd = {**LLAMA_3_8B, "head_dim": 64}
        assert run_lora_trainable_params(odd, 1, ["q_proj"]) == 32 * (4096 + 32 * 64)
        assert run_lora_trainable_params(odd, 1, ["k_proj"]) == 32 * (4096 + 8 * 64)
        assert run_lora_trainable_params(odd, 1, ["o_proj"]) == 32 * (32 * 64 + 4096)

    def test_tiny_fraction_of_the_model(self):
        trainable = run_lora_trainable_params(LLAMA_3_8B, 16, ALL_PROJECTIONS)
        assert trainable / LLAMA_3_8B_NUM_PARAMS < 0.01

    def test_unknown_module_raises(self):
        with pytest.raises(ValueError):
            run_lora_trainable_params(LLAMA_3_8B, 16, ["q_proj", "lm_head_typo"])


# ============================================================================
# Memory estimate
# ============================================================================


class TestFinetuneMemory:
    N = LLAMA_3_8B_NUM_PARAMS
    T = 41_943_040

    def test_full_finetuning_8b_is_about_128_gb(self):
        assert run_finetune_memory_gb(self.N, self.N, "full") == pytest.approx(16 * self.N / 1e9)
        assert 125 < run_finetune_memory_gb(self.N, self.N, "full") < 131

    def test_lora_and_qlora(self):
        assert run_finetune_memory_gb(self.N, self.T, "lora") == pytest.approx((2 * self.N + 16 * self.T) / 1e9)
        assert run_finetune_memory_gb(self.N, self.T, "qlora") == pytest.approx((0.5 * self.N + 16 * self.T) / 1e9)

    def test_ordering(self):
        full = run_finetune_memory_gb(self.N, self.N, "full")
        lora = run_finetune_memory_gb(self.N, self.T, "lora")
        qlora = run_finetune_memory_gb(self.N, self.T, "qlora")
        print(f"\n  Llama-3-8B, r=16, all 7 projections: full {full:.1f} GB | LoRA {lora:.1f} GB | QLoRA {qlora:.1f} GB")
        assert qlora < lora < full
        assert full / lora > 7, "LoRA should cut the memory of full fine-tuning by roughly 8×"
        assert qlora < 8, "QLoRA should fit an 8B model on a single consumer GPU (before activations)"

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            run_finetune_memory_gb(self.N, self.T, "dora")


# ============================================================================
# LoRA initialisation, forward pass and merging
# ============================================================================


def _random_adapter(d_out, d_in, r, seed=0):
    g = torch.Generator().manual_seed(seed)
    W0 = torch.randn(d_out, d_in, generator=g, dtype=torch.float64)
    A = torch.randn(r, d_in, generator=g, dtype=torch.float64) / math.sqrt(d_in)
    B = torch.randn(d_out, r, generator=g, dtype=torch.float64) / math.sqrt(r)
    return W0, A, B


class TestLoraInit:
    def test_shapes_and_zero_update(self):
        torch.manual_seed(0)
        A, B = run_lora_init(48, 32, 4)
        assert A.shape == (4, 32) and B.shape == (48, 4)
        assert torch.count_nonzero(B) == 0, "B must start at zero"
        assert torch.count_nonzero(A) > 0 and A.std() > 0, "A must be random"
        assert torch.isfinite(A).all()
        assert torch.equal(B @ A, torch.zeros(48, 32, dtype=B.dtype))

    def test_rows_of_A_differ_and_global_rng_is_used(self):
        torch.manual_seed(1)
        A1, _ = run_lora_init(16, 16, 4)
        torch.manual_seed(1)
        A2, _ = run_lora_init(16, 16, 4)
        torch.manual_seed(2)
        A3, _ = run_lora_init(16, 16, 4)
        assert torch.equal(A1, A2), "Draw A from the global torch RNG so a seed reproduces it"
        assert not torch.equal(A1, A3)
        assert not torch.allclose(A1[0], A1[1])

    def test_training_starts_at_the_base_model(self):
        torch.manual_seed(0)
        W0 = torch.randn(24, 16)
        A, B = run_lora_init(24, 16, 4)
        A, B = A.clone().requires_grad_(), B.clone().requires_grad_()
        x = torch.randn(5, 16)
        out = run_lora_forward(x, W0, A, B, alpha=8, r=4)
        torch.testing.assert_close(out, x @ W0.T)
        # With B = 0, the first gradient only reaches B: dL/dA = (α/r)·Bᵀ(...) = 0.
        out.square().sum().backward()
        assert torch.count_nonzero(A.grad) == 0
        assert torch.count_nonzero(B.grad) > 0


class TestLoraForwardAndMerge:
    @pytest.mark.parametrize("alpha, r", [(16, 8), (32, 16), (8, 16), (1, 1)])
    def test_forward_matches_definition(self, alpha, r):
        W0, A, B = _random_adapter(40, 24, r)
        x = torch.randn(3, 7, 24, dtype=torch.float64)
        expected = x @ (W0 + (alpha / r) * B @ A).T
        torch.testing.assert_close(run_lora_forward(x, W0, A, B, alpha, r), expected)

    def test_scaling_is_alpha_over_r(self):
        W0, A, B = _random_adapter(12, 10, 4)
        x = torch.randn(6, 10, dtype=torch.float64)
        delta_8 = run_lora_forward(x, W0, A, B, 8, 4) - x @ W0.T
        delta_16 = run_lora_forward(x, W0, A, B, 16, 4) - x @ W0.T
        torch.testing.assert_close(delta_16, 2 * delta_8)
        torch.testing.assert_close(delta_8, 2.0 * (x @ A.T @ B.T))

    def test_gradients_reach_A_and_B(self):
        W0, A, B = _random_adapter(12, 10, 4)
        A, B = A.requires_grad_(), B.requires_grad_()
        x = torch.randn(6, 10, dtype=torch.float64)
        run_lora_forward(x, W0, A, B, 8, 4).sum().backward()
        assert A.grad is not None and torch.count_nonzero(A.grad) > 0
        assert B.grad is not None and torch.count_nonzero(B.grad) > 0

    def test_merge_definition_and_no_in_place_change(self):
        W0, A, B = _random_adapter(40, 24, 8)
        W0_copy = W0.clone()
        merged = run_lora_merge(W0, A, B, 16, 8)
        torch.testing.assert_close(merged, W0 + 2.0 * B @ A)
        assert torch.equal(W0, W0_copy), "Do not modify the base weight in place"

    def test_merged_weight_equals_adapter_path(self):
        """No extra inference latency: one matmul with the merged weight gives
        the same output as the base + adapter path."""
        W0, A, B = _random_adapter(64, 48, 16, seed=3)
        x = torch.randn(4, 9, 48, dtype=torch.float64)
        merged = run_lora_merge(W0, A, B, 32, 16)
        torch.testing.assert_close(x @ merged.T, run_lora_forward(x, W0, A, B, 32, 16))

    def test_merge_is_reversible_and_update_is_low_rank(self):
        W0, A, B = _random_adapter(64, 48, 4, seed=4)
        merged = run_lora_merge(W0, A, B, 8, 4)
        delta = merged - W0
        assert torch.linalg.matrix_rank(delta).item() == 4, "ΔW = (α/r)·BA has rank at most r"
        # Subtracting the same update (unmerging) recovers W₀, so one base can host many adapters.
        torch.testing.assert_close(run_lora_merge(merged, A, -B, 8, 4), W0)
