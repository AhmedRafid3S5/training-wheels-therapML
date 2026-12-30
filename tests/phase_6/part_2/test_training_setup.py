"""Phase 6 · Part 2 · Steps 3–5 — LoRA setup, training config, merging

Tests validate:

* ``get_training_arguments_kwargs``: the ``TrainingArguments`` from the PDF
  (lr 2e-4, cosine, ~3% warmup, effective batch ≈ 32 through gradient
  accumulation, bf16, gradient checkpointing, per-step logging, step-based
  evaluation, W&B), and that ``transformers`` accepts them if it is installed.

Optional (run only when ``transformers`` and ``peft`` are installed, offline,
on a tiny randomly initialised Llama):

* ``get_lora_model``: only LoRA matrices are trainable, their number matches
  your ``run_lora_trainable_params`` derivation (the ``print_trainable_parameters``
  check from the PDF), and the wrapped model starts exactly at the base model,
* ``run_merge_lora_model``: after (simulated) training, the merged model has
  no LoRA modules, the base parameter count, and the same logits as the
  adapter model,
* ``run_masked_lm_loss`` equals the loss a Hugging Face model computes from ``labels``.
"""

import math

import pytest
import torch

from tests.adapters_0 import (
    get_lora_model,
    get_training_arguments_kwargs,
    run_lora_trainable_params,
    run_masked_lm_loss,
    run_merge_lora_model,
)
from tests.phase_6.common import ALL_PROJECTIONS, TINY_LLAMA

# ============================================================================
# TrainingArguments
# ============================================================================


def _warmup_ratio(kw):
    """transformers 5 takes the ratio as ``warmup_steps=0.03``; 4.x as ``warmup_ratio=0.03``."""
    if "warmup_ratio" in kw:
        return kw["warmup_ratio"]
    assert "warmup_steps" in kw and 0 < kw["warmup_steps"] < 1, "Set a 3% warmup (warmup_steps=0.03 or warmup_ratio=0.03)"
    return kw["warmup_steps"]


class TestTrainingArguments:
    def test_pdf_hyperparameters(self):
        kw = get_training_arguments_kwargs("out/lora", per_device_train_batch_size=4, seed=1234)
        assert kw["output_dir"] == "out/lora" and kw["seed"] == 1234
        assert kw["learning_rate"] == pytest.approx(2e-4)
        assert kw["lr_scheduler_type"] == "cosine"
        assert _warmup_ratio(kw) == pytest.approx(0.03)
        assert kw["bf16"] is True
        assert kw["gradient_checkpointing"] is True
        assert kw["logging_steps"] == 1
        assert kw["eval_strategy"] == "steps"
        assert isinstance(kw["eval_steps"], int) and kw["eval_steps"] > 0
        report_to = kw["report_to"]
        assert report_to == "wandb" or (isinstance(report_to, list) and "wandb" in report_to)
        assert kw.get("fp16", False) is False, "Use bf16, not fp16"

    @pytest.mark.parametrize(
        "per_device, devices, target, accumulation",
        [(4, 1, 32, 8), (8, 1, 32, 4), (32, 1, 32, 1), (3, 1, 32, 11), (2, 4, 32, 4), (4, 2, 64, 8), (64, 1, 32, 1)],
    )
    def test_gradient_accumulation(self, per_device, devices, target, accumulation):
        kw = get_training_arguments_kwargs(
            "out", per_device_train_batch_size=per_device, num_devices=devices, effective_batch_size=target
        )
        assert kw["per_device_train_batch_size"] == per_device
        assert kw["gradient_accumulation_steps"] == accumulation
        effective = per_device * devices * kw["gradient_accumulation_steps"]
        assert effective >= target
        assert per_device * devices * (kw["gradient_accumulation_steps"] - 1) < target, "Use the smallest accumulation"

    @pytest.mark.parametrize("epochs", [1, 2])
    def test_epochs(self, epochs):
        kw = get_training_arguments_kwargs("out", per_device_train_batch_size=4, num_train_epochs=epochs)
        assert kw["num_train_epochs"] == epochs

    def test_accepted_by_transformers(self, tmp_path):
        transformers = pytest.importorskip("transformers")
        kw = get_training_arguments_kwargs(str(tmp_path), per_device_train_batch_size=4)
        # Drop what needs a GPU / a W&B login on a CI machine; everything else must be valid.
        args = transformers.TrainingArguments(**{**kw, "bf16": False, "report_to": "none", "use_cpu": True})
        assert args.learning_rate == pytest.approx(2e-4)
        assert args.gradient_accumulation_steps == kw["gradient_accumulation_steps"]
        assert str(args.lr_scheduler_type).lower().endswith("cosine")


# ============================================================================
# Optional: peft LoRA on a tiny Llama
# ============================================================================


@pytest.fixture
def tiny_llama():
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("peft")
    torch.manual_seed(0)
    config = transformers.LlamaConfig(**TINY_LLAMA)
    return transformers.LlamaForCausalLM(config).eval()


def _ids(batch=2, seq=12):
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, TINY_LLAMA["vocab_size"], (batch, seq), generator=g)


def _num_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


class TestPeftLora:
    @pytest.mark.parametrize(
        "r, modules", [(8, ALL_PROJECTIONS), (4, ["q_proj", "v_proj"]), (16, ["k_proj", "down_proj"])]
    )
    def test_trainable_params_match_derivation(self, tiny_llama, r, modules):
        model = get_lora_model(tiny_llama, r=r, lora_alpha=2 * r, lora_dropout=0.05, target_modules=modules)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]
        assert trainable and all("lora_" in n for n in trainable), "Only the LoRA matrices may be trainable"
        expected = run_lora_trainable_params(TINY_LLAMA, r, modules)
        print(f"\n  r={r} {modules}: trainable {_num_params(model, True):,} (derived {expected:,})")
        assert _num_params(model, trainable_only=True) == expected

    def test_starts_at_the_base_model(self, tiny_llama):
        ids = _ids()
        with torch.no_grad():
            base = tiny_llama(ids).logits
        model = get_lora_model(tiny_llama, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=ALL_PROJECTIONS).eval()
        with torch.no_grad():
            torch.testing.assert_close(model(input_ids=ids).logits, base)

    def test_merge_and_unload(self, tiny_llama):
        n_base = _num_params(tiny_llama)
        ids = _ids()
        with torch.no_grad():
            base = tiny_llama(ids).logits.clone()
        model = get_lora_model(tiny_llama, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=ALL_PROJECTIONS).eval()
        # Simulate training: move B away from zero so the adapter changes the output.
        g = torch.Generator().manual_seed(2)
        with torch.no_grad():
            for name, p in model.named_parameters():
                if "lora_B" in name:
                    p.copy_(torch.randn(p.shape, generator=g) * 0.05)
            adapted = model(input_ids=ids).logits.clone()
        merged = run_merge_lora_model(model).eval()
        assert not any("lora_" in n for n, _ in merged.named_parameters()), "Merged model must have no adapters"
        assert _num_params(merged) == n_base, "Merging adds no parameters (no extra inference latency)"
        with torch.no_grad():
            out = merged(input_ids=ids).logits
        assert not torch.allclose(adapted, base, atol=1e-3), "The simulated training should change the logits"
        torch.testing.assert_close(out, adapted, atol=1e-4, rtol=1e-4)

    def test_masked_loss_matches_hugging_face(self, tiny_llama):
        ids = _ids(3, 16)
        labels = ids.clone()
        labels[:, :6] = -100
        labels[1, 12:] = -100
        with torch.no_grad():
            out = tiny_llama(input_ids=ids, labels=labels)
        torch.testing.assert_close(run_masked_lm_loss(out.logits, labels), out.loss, atol=1e-5, rtol=1e-5)
        assert math.isfinite(out.loss.item())
