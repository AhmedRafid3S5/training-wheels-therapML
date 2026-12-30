"""Helpers shared by the Phase 6 tests: real Llama configs for the LoRA
derivations, and a small fake chat tokenizer with the same interface as a
Hugging Face tokenizer, so the preprocessing tests run offline."""

import re

import torch

# Hugging Face ``config.json`` values of the models used in Phase 6.
LLAMA_3_8B = {
    "vocab_size": 128256,
    "hidden_size": 4096,
    "intermediate_size": 14336,
    "num_hidden_layers": 32,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
}
LLAMA_3_8B_NUM_PARAMS = 8_030_261_248

LLAMA_3_2_1B = {
    "vocab_size": 128256,
    "hidden_size": 2048,
    "intermediate_size": 8192,
    "num_hidden_layers": 16,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 64,
}

ALL_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# A tiny Llama for the optional ``transformers`` / ``peft`` tests.
TINY_LLAMA = {
    "vocab_size": 96,
    "hidden_size": 64,
    "intermediate_size": 160,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 64,
}


# ============================================================================
# Fake chat tokenizer
# ============================================================================

_STYLES = {
    # Llama-3 Instruct template. The template itself starts with BOS.
    "llama3": {
        "special": ["<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>", "<|finetune_right_pad_id|>"],
        "bos": "<|begin_of_text|>",
        "eos": "<|eot_id|>",
        "pad": "<|finetune_right_pad_id|>",
    },
    # ChatML (Qwen / many others). No BOS token.
    "chatml": {
        "special": ["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        "bos": None,
        "eos": "<|im_end|>",
        "pad": "<|endoftext|>",
    },
}


class FakeChatTokenizer:
    """Byte-level tokenizer with a chat template.

    Ids 0–255 are raw UTF-8 bytes and the special tokens come after them. It
    mimics the parts of the Hugging Face tokenizer API that ``finetune.py``
    needs: ``apply_chat_template``, ``__call__`` / ``encode`` (which prepend
    BOS like the Llama-3 tokenizer does), ``decode`` and the
    ``bos/eos/pad_token_id`` attributes.
    """

    def __init__(self, style: str = "llama3"):
        spec = _STYLES[style]
        self.style = style
        self.special_tokens = list(spec["special"])
        self.special_to_id = {t: 256 + i for i, t in enumerate(self.special_tokens)}
        self.id_to_special = {i: t for t, i in self.special_to_id.items()}
        self.bos_token, self.eos_token, self.pad_token = spec["bos"], spec["eos"], spec["pad"]
        self.vocab_size = 256 + len(self.special_tokens)
        self.padding_side = "right"
        self._split = re.compile("(" + "|".join(map(re.escape, self.special_tokens)) + ")")
        self.num_template_calls = 0

    @property
    def bos_token_id(self):
        return None if self.bos_token is None else self.special_to_id[self.bos_token]

    @property
    def eos_token_id(self):
        return self.special_to_id[self.eos_token]

    @property
    def pad_token_id(self):
        return self.special_to_id[self.pad_token]

    def __len__(self):
        return self.vocab_size

    # --- rendering ---------------------------------------------------------

    def render(self, conversation: list[dict], add_generation_prompt: bool = False) -> str:
        if self.style == "llama3":
            text = "<|begin_of_text|>"
            for m in conversation:
                text += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content'].strip()}<|eot_id|>"
            if add_generation_prompt:
                text += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        else:
            text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in conversation)
            if add_generation_prompt:
                text += "<|im_start|>assistant\n"
        return text

    def _ids(self, text: str) -> list[int]:
        ids = []
        for piece in self._split.split(text):
            if piece in self.special_to_id:
                ids.append(self.special_to_id[piece])
            elif piece:
                ids.extend(piece.encode("utf-8"))
        return ids

    # --- Hugging Face–style API --------------------------------------------

    def apply_chat_template(
        self,
        conversation: list[dict],
        tokenize: bool = True,
        add_generation_prompt: bool = False,
        return_dict: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        **kwargs,
    ):
        self.num_template_calls += 1
        text = self.render(conversation, add_generation_prompt)
        if not tokenize:
            return text
        ids = self._ids(text)  # the template already contains BOS
        if truncation and max_length is not None:
            ids = ids[:max_length]
        if return_dict:
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        return ids

    def encode(self, text: str, add_special_tokens: bool = True, **kwargs) -> list[int]:
        ids = self._ids(text)
        if add_special_tokens and self.bos_token is not None:
            ids = [self.bos_token_id, *ids]
        return ids

    def __call__(self, text, add_special_tokens: bool = True, truncation: bool = False, max_length: int | None = None, **kwargs):
        if isinstance(text, (list, tuple)):
            rows = [self(t, add_special_tokens, truncation, max_length) for t in text]
            return {k: [row[k] for row in rows] for k in ("input_ids", "attention_mask")}
        ids = self.encode(text, add_special_tokens=add_special_tokens)
        if truncation and max_length is not None:
            ids = ids[:max_length]
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    def decode(self, ids, skip_special_tokens: bool = False, **kwargs) -> str:
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()
        out, buf = [], bytearray()
        for i in ids:
            if not 0 <= i < self.vocab_size:
                raise ValueError(f"token id {i} is out of range (did you decode a -100 label?)")
            if i < 256:
                buf.append(i)
                continue
            out.append(buf.decode("utf-8", errors="replace"))
            buf = bytearray()
            if not skip_special_tokens:
                out.append(self.id_to_special[i])
        out.append(buf.decode("utf-8", errors="replace"))
        return "".join(out)


def messages_for(example: dict, system_prompt: str | None = None, with_response: bool = True) -> list[dict]:
    msgs = [] if system_prompt is None else [{"role": "system", "content": system_prompt}]
    msgs.append({"role": "user", "content": example["instruction"]})
    if with_response:
        msgs.append({"role": "assistant", "content": example["response"]})
    return msgs


# Small instruction set (a medical-style domain) used by the preprocessing tests.
EXAMPLES = [
    {"instruction": "What is the normal resting heart rate for adults?", "response": "Between 60 and 100 beats per minute."},
    {"instruction": "Define hypertension.", "response": "Blood pressure persistently at or above 130/80 mmHg."},
    {"instruction": "Name a common symptom of anemia.", "response": "Fatigue caused by reduced oxygen delivery to tissues."},
    {"instruction": "Translate 'fièvre' to English. 🌡️", "response": "It means \"fever\" — an elevated body temperature."},
]


# ============================================================================
# Reference implementations used to check the adapters
# ============================================================================


def reference_masked_lm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1].reshape(-1, logits.shape[-1]).float()
    shift_labels = labels[:, 1:].reshape(-1)
    return torch.nn.functional.cross_entropy(shift_logits, shift_labels, ignore_index=-100)


def reference_sequence_logprobs(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logp = torch.log_softmax(logits[:, :-1].double(), dim=-1)
    target = labels[:, 1:]
    mask = target != -100
    picked = logp.gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (picked * mask).sum(-1)
