"""Phase 6 · Part 2 · Step 2 — Chat template, loss masking and collation

Tests validate:

* ``run_tokenize_with_loss_mask``: the example is formatted with the
  tokenizer's own chat template (Llama-3 and ChatML fakes, so nothing can be
  hard-coded), BOS appears exactly once, prompt tokens (including the system
  prompt and the assistant header) are labelled ``-100``, and decoding the
  unmasked labels gives back exactly the response and its end-of-turn marker.
  Right truncation to ``max_length``,
* ``run_collate``: right padding like ``DataCollatorForSeq2Seq`` (``pad`` /
  ``0`` / ``-100``), ``pad_to_multiple_of``, ``torch.long`` tensors,
* ``run_masked_lm_loss``: the shifted causal-LM loss over response tokens only,
  so prompt and padding positions get no gradient, and padding a batch does
  not change the loss,
* latency of preprocessing a 5,000-example dataset.

Optional (skipped unless set): ``PHASE6_TOKENIZER=meta-llama/Llama-3.2-1B-Instruct``
runs the masking checks with a real Hugging Face tokenizer (needs
``transformers`` and access to the model on the Hub).
"""

import copy
import math
import os
import time
from typing import ClassVar

import pytest
import torch

from tests.adapters_0 import run_collate, run_masked_lm_loss, run_tokenize_with_loss_mask
from tests.phase_6.common import EXAMPLES, FakeChatTokenizer, messages_for, reference_masked_lm_loss

STYLES = ["llama3", "chatml"]


def _expected(tokenizer, example, system_prompt=None):
    full = tokenizer.apply_chat_template(messages_for(example, system_prompt), tokenize=True, return_dict=False)
    prompt = tokenizer.apply_chat_template(
        messages_for(example, system_prompt, with_response=False),
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )
    assert full[: len(prompt)] == prompt
    return full, len(prompt)


def _response_text(tokenizer, example, system_prompt=None):
    """What the model is trained to produce: everything after the generation prompt."""
    full = tokenizer.apply_chat_template(messages_for(example, system_prompt), tokenize=False)
    prompt = tokenizer.apply_chat_template(
        messages_for(example, system_prompt, with_response=False), tokenize=False, add_generation_prompt=True
    )
    return full[len(prompt) :]


# ============================================================================
# Chat template + loss masking
# ============================================================================


@pytest.mark.parametrize("style", STYLES)
class TestTokenizeWithLossMask:
    def test_format(self, style):
        tok = FakeChatTokenizer(style)
        out = run_tokenize_with_loss_mask(tok, EXAMPLES[0], max_length=512)
        assert set(out) >= {"input_ids", "attention_mask", "labels"}
        n = len(out["input_ids"])
        assert len(out["attention_mask"]) == n and len(out["labels"]) == n
        assert all(isinstance(i, int) for k in ("input_ids", "attention_mask", "labels") for i in out[k])
        assert out["attention_mask"] == [1] * n

    @pytest.mark.parametrize("idx", range(len(EXAMPLES)))
    def test_input_ids_use_the_chat_template(self, style, idx):
        tok = FakeChatTokenizer(style)
        full, _ = _expected(tok, EXAMPLES[idx])
        out = run_tokenize_with_loss_mask(tok, EXAMPLES[idx], max_length=512)
        assert out["input_ids"] == full

    @pytest.mark.parametrize("idx", range(len(EXAMPLES)))
    def test_prompt_is_masked_response_is_not(self, style, idx):
        tok = FakeChatTokenizer(style)
        full, n_prompt = _expected(tok, EXAMPLES[idx])
        out = run_tokenize_with_loss_mask(tok, EXAMPLES[idx], max_length=512)
        assert out["labels"][:n_prompt] == [-100] * n_prompt, "Every prompt token (incl. the assistant header) is -100"
        assert out["labels"][n_prompt:] == full[n_prompt:], "Response tokens keep their ids as labels"

    @pytest.mark.parametrize("idx", range(len(EXAMPLES)))
    def test_decoding_the_labels_gives_the_response(self, style, idx):
        """The check the PDF asks for: decode one example's labels."""
        tok = FakeChatTokenizer(style)
        out = run_tokenize_with_loss_mask(tok, EXAMPLES[idx], max_length=512)
        decoded = tok.decode([i for i in out["labels"] if i != -100])
        assert decoded == _response_text(tok, EXAMPLES[idx])
        assert EXAMPLES[idx]["response"] in decoded
        assert tok.eos_token in decoded, "Train on the end-of-turn token too, so the model learns to stop"

    def test_system_prompt_is_included_and_masked(self, style):
        tok = FakeChatTokenizer(style)
        system = "You are a careful medical assistant."
        full, n_prompt = _expected(tok, EXAMPLES[1], system)
        out = run_tokenize_with_loss_mask(tok, EXAMPLES[1], max_length=512, system_prompt=system)
        assert out["input_ids"] == full
        assert system in tok.decode(out["input_ids"])
        assert out["labels"][:n_prompt] == [-100] * n_prompt
        assert tok.decode([i for i in out["labels"] if i != -100]) == _response_text(tok, EXAMPLES[1], system)

    def test_right_truncation(self, style):
        tok = FakeChatTokenizer(style)
        full, n_prompt = _expected(tok, EXAMPLES[2])
        max_length = n_prompt + 10
        out = run_tokenize_with_loss_mask(tok, EXAMPLES[2], max_length=max_length)
        assert out["input_ids"] == full[:max_length]
        assert out["labels"] == [-100] * n_prompt + full[n_prompt:max_length]
        assert out["attention_mask"] == [1] * max_length

    def test_prompt_longer_than_max_length(self, style):
        tok = FakeChatTokenizer(style)
        _, n_prompt = _expected(tok, EXAMPLES[0])
        out = run_tokenize_with_loss_mask(tok, EXAMPLES[0], max_length=n_prompt - 5)
        assert len(out["input_ids"]) == n_prompt - 5
        assert out["labels"] == [-100] * (n_prompt - 5)

    def test_does_not_modify_example(self, style):
        tok = FakeChatTokenizer(style)
        example = copy.deepcopy(EXAMPLES[3])
        run_tokenize_with_loss_mask(tok, example, max_length=512, system_prompt="sys")
        assert example == EXAMPLES[3]


def test_bos_appears_exactly_once():
    """``tokenizer(apply_chat_template(..., tokenize=False))`` adds a second BOS
    with Llama-3. Use the template's own tokenization."""
    tok = FakeChatTokenizer("llama3")
    out = run_tokenize_with_loss_mask(tok, EXAMPLES[0], max_length=512)
    assert out["input_ids"][0] == tok.bos_token_id
    assert out["input_ids"].count(tok.bos_token_id) == 1, "Double BOS: the chat template already adds it"


def test_templates_differ():
    """Using the wrong chat template is a classic SFT bug. The two fakes render the
    same example differently, so the adapter must ask the tokenizer."""
    a = run_tokenize_with_loss_mask(FakeChatTokenizer("llama3"), EXAMPLES[0], 512)
    b = run_tokenize_with_loss_mask(FakeChatTokenizer("chatml"), EXAMPLES[0], 512)
    assert a["input_ids"] != b["input_ids"]


@pytest.mark.skipif(not os.environ.get("PHASE6_TOKENIZER"), reason="PHASE6_TOKENIZER not set")
class TestRealTokenizer:
    def test_masking_with_a_real_chat_template(self):
        transformers = pytest.importorskip("transformers")
        tok = transformers.AutoTokenizer.from_pretrained(os.environ["PHASE6_TOKENIZER"])
        for example in EXAMPLES:
            out = run_tokenize_with_loss_mask(tok, example, max_length=1024)
            full, n_prompt = _expected(tok, example)
            assert out["input_ids"] == full
            assert out["labels"][:n_prompt] == [-100] * n_prompt
            assert out["labels"][n_prompt:] == full[n_prompt:]
            decoded = tok.decode([i for i in out["labels"] if i != -100])
            print(f"\n  labels decode to: {decoded!r}")
            assert example["response"] in decoded
            if tok.bos_token_id is not None:
                assert out["input_ids"].count(tok.bos_token_id) <= 1, "Double BOS"


# ============================================================================
# Collator
# ============================================================================


class TestCollate:
    FEATURES: ClassVar[list[dict]] = [
        {"input_ids": [5, 6, 7], "attention_mask": [1, 1, 1], "labels": [-100, 6, 7]},
        {"input_ids": [1, 2, 3, 4, 5], "attention_mask": [1, 1, 1, 1, 1], "labels": [-100, -100, 3, 4, 5]},
    ]

    def test_hand_example(self):
        batch = run_collate(copy.deepcopy(self.FEATURES), pad_token_id=0)
        assert torch.equal(batch["input_ids"], torch.tensor([[5, 6, 7, 0, 0], [1, 2, 3, 4, 5]]))
        assert torch.equal(batch["attention_mask"], torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]))
        assert torch.equal(batch["labels"], torch.tensor([[-100, 6, 7, -100, -100], [-100, -100, 3, 4, 5]]))
        assert all(batch[k].dtype == torch.long for k in ("input_ids", "attention_mask", "labels"))

    def test_pad_token_and_label_pad(self):
        batch = run_collate(copy.deepcopy(self.FEATURES), pad_token_id=99, label_pad_token_id=-1)
        assert batch["input_ids"][0].tolist() == [5, 6, 7, 99, 99]
        assert batch["labels"][0].tolist() == [-100, 6, 7, -1, -1]

    @pytest.mark.parametrize("multiple, length", [(8, 8), (5, 5), (4, 8), (1, 5)])
    def test_pad_to_multiple_of(self, multiple, length):
        batch = run_collate(copy.deepcopy(self.FEATURES), pad_token_id=0, pad_to_multiple_of=multiple)
        assert batch["input_ids"].shape == (2, length)
        assert batch["labels"][1, 5:].eq(-100).all() and batch["attention_mask"][1, 5:].eq(0).all()

    def test_does_not_modify_features(self):
        features = copy.deepcopy(self.FEATURES)
        run_collate(features, pad_token_id=0)
        assert features == self.FEATURES

    def test_with_tokenized_examples(self):
        tok = FakeChatTokenizer("llama3")
        feats = [run_tokenize_with_loss_mask(tok, e, max_length=512) for e in EXAMPLES]
        batch = run_collate(feats, pad_token_id=tok.pad_token_id)
        longest = max(len(f["input_ids"]) for f in feats)
        assert batch["input_ids"].shape == (len(EXAMPLES), longest)
        for row, f in enumerate(feats):
            n = len(f["input_ids"])
            assert batch["input_ids"][row, :n].tolist() == f["input_ids"]
            assert batch["labels"][row, :n].tolist() == f["labels"]
            assert batch["input_ids"][row, n:].eq(tok.pad_token_id).all()
            assert batch["attention_mask"][row].sum().item() == n


# ============================================================================
# Masked causal-LM loss
# ============================================================================


class TestMaskedLmLoss:
    def test_matches_reference(self):
        torch.manual_seed(0)
        logits = torch.randn(3, 12, 30)
        labels = torch.randint(0, 30, (3, 12))
        labels[:, :5] = -100
        labels[2, 9:] = -100
        torch.testing.assert_close(run_masked_lm_loss(logits, labels), reference_masked_lm_loss(logits, labels))

    def test_uniform_model_gives_ln_vocab(self):
        labels = torch.tensor([[-100, -100, 3, 4, 5, 6]])
        assert run_masked_lm_loss(torch.zeros(1, 6, 50), labels).item() == pytest.approx(math.log(50))

    def test_prompt_positions_get_no_gradient(self):
        """Loss masking: the model is trained on response tokens only."""
        torch.manual_seed(1)
        logits = torch.randn(2, 8, 20, requires_grad=True)
        labels = torch.randint(0, 20, (2, 8))
        labels[:, :4] = -100  # logits at positions 0–2 predict prompt tokens
        labels[1, 6:] = -100  # padding
        run_masked_lm_loss(logits, labels).backward()
        grad_norm = logits.grad.norm(dim=-1)
        assert grad_norm[:, :3].eq(0).all(), "Positions that predict prompt tokens must not be trained"
        assert grad_norm[1, 5:].eq(0).all() and grad_norm[:, -1].eq(0).all()
        assert grad_norm[0, 3:7].gt(0).all() and grad_norm[1, 3:5].gt(0).all()

    def test_padding_does_not_change_the_loss(self):
        """Token-level mean over the batch: the same as averaging over the unpadded sequences."""
        torch.manual_seed(2)
        lengths = [5, 9, 7]
        seqs = [(torch.randn(1, n, 16), torch.randint(0, 16, (1, n))) for n in lengths]
        for _, lab in seqs:
            lab[0, :2] = -100
        T = max(lengths)
        logits = torch.cat([torch.cat([lg, torch.randn(1, T - lg.shape[1], 16)], 1) for lg, _ in seqs])
        labels = torch.cat([torch.cat([lab, torch.full((1, T - lab.shape[1]), -100)], 1) for _, lab in seqs])
        total = sum(reference_masked_lm_loss(lg, lab) * (lab[:, 1:] != -100).sum() for lg, lab in seqs)
        count = sum((lab[:, 1:] != -100).sum() for _, lab in seqs)
        torch.testing.assert_close(run_masked_lm_loss(logits, labels), total / count)


# ============================================================================
# Latency
# ============================================================================


class TestPreprocessingPerformance:
    def test_5000_examples(self):
        tok = FakeChatTokenizer("llama3")
        data = [
            {"instruction": f"{EXAMPLES[i % 4]['instruction']} (variant {i})", "response": EXAMPLES[i % 4]["response"] * 3}
            for i in range(5000)
        ]
        t0 = time.perf_counter()
        feats = [run_tokenize_with_loss_mask(tok, e, max_length=256) for e in data]
        batches = [run_collate(feats[i : i + 32], pad_token_id=tok.pad_token_id) for i in range(0, len(feats), 32)]
        elapsed = time.perf_counter() - t0
        print(f"\ntokenize + mask + collate 5000 examples: {elapsed:.2f} s")
        assert len(batches) == 157
        assert tok.num_template_calls <= 2 * len(data), "Render the chat template at most twice per example"
        assert elapsed < 10.0
