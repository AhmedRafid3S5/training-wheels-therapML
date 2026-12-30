"""Masked loss, training config, LoRA setup and merging (Phase 6, Part 2, Steps 3-4).

transformers and peft are imported inside the functions that need them, so this
module can be imported without them.
"""
import math

import torch.nn.functional as F

IGNORE_INDEX = -100


def masked_lm_loss(logits, labels):
    """Causal-LM cross-entropy over the labelled tokens only.

    The output at position t predicts labels[t + 1], so drop the last output and
    the first label. Positions labelled -100 (prompt and padding) are ignored.
    The mean is over all remaining tokens in the batch, not per sequence.
    """
    shifted_logits = logits[:, :-1].reshape(-1, logits.shape[-1]).float()
    shifted_labels = labels[:, 1:].reshape(-1)
    return F.cross_entropy(shifted_logits, shifted_labels, ignore_index=IGNORE_INDEX)


def training_arguments_kwargs(output_dir, per_device_train_batch_size, num_devices=1,
                              effective_batch_size=32, num_train_epochs=1, seed=42):
    """Keyword arguments for transformers.TrainingArguments (4.x names).

    Gradients are accumulated until at least effective_batch_size examples have
    been seen, which gives a large batch without the memory of one.
    """
    accumulation = math.ceil(effective_batch_size / (per_device_train_batch_size * num_devices))
    return {
        "output_dir": output_dir,
        "seed": seed,

        # optimization
        "num_train_epochs": num_train_epochs,
        "per_device_train_batch_size": per_device_train_batch_size,
        "gradient_accumulation_steps": accumulation,
        "learning_rate": 2e-4,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "max_grad_norm": 1.0,

        # precision and memory
        "bf16": True,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},

        # evaluation and checkpoints (save steps must match for best-model tracking)
        "eval_strategy": "steps",
        "eval_steps": 40,
        "save_strategy": "steps",
        "save_steps": 40,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "prediction_loss_only": True,

        # logging
        "logging_steps": 1,
        "report_to": "wandb",

        "label_names": ["labels"],
        "remove_unused_columns": False,
    }


def lora_model(model, r, lora_alpha, lora_dropout, target_modules):
    """Wrap a causal LM with LoRA adapters. Only the A and B matrices train."""
    import therapml.awq_compat  # noqa: F401  (must come before get_peft_model)
    from peft import LoraConfig, get_peft_model

    config = LoraConfig(r=r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
                        target_modules=target_modules, task_type="CAUSAL_LM")
    return get_peft_model(model, config)


def merge_lora_model(peft_model):
    """Fold every adapter into its base weight and return a plain model."""
    return peft_model.merge_and_unload()
