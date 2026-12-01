import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

def naiveINT8_quantization(w: Tensor):
    s = w.abs().max() / 127
    s = s.to(torch.float32)
    s = torch.where(s == 0, torch.ones_like(s),s)
    w_q = torch.round(w/s).clamp(-127,127).to(torch.int8)
    return (w_q, s)

def naiveINT8_dequantization(w: Tensor, scale: Tensor):
    return w.to(torch.float32)* scale


class QuantizedLinear(nn.Module):
    """Drop-in replacement for nn.Linear storing an int8 weight and float32 scale."""

    def __init__(self, weight_q: Tensor, weight_scale: Tensor, bias: Tensor | None = None):
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("weight_scale", weight_scale)
        if bias is not None:
            self.register_buffer("bias", bias)
        else:
            self.bias = None

    @property
    def weight(self) -> Tensor:
        """Dequantize on the fly so callers accessing `.weight` (e.g. GQA / CachedGQA) work seamlessly."""
        return naiveINT8_dequantization(self.weight_q, self.weight_scale)

    def forward(self, x: Tensor) -> Tensor:
        return F.linear(x, self.weight, self.bias)


class QuantizedEmbedding(nn.Module):
    """Drop-in replacement for nn.Embedding storing an int8 weight and float32 scale."""

    def __init__(self, weight_q: Tensor, weight_scale: Tensor, padding_idx: int | None = None):
        super().__init__()
        self.register_buffer("weight_q", weight_q)
        self.register_buffer("weight_scale", weight_scale)
        self.padding_idx = padding_idx

    @property
    def weight(self) -> Tensor:
        return naiveINT8_dequantization(self.weight_q, self.weight_scale)

    def forward(self, input_ids: Tensor) -> Tensor:
        return F.embedding(input_ids, self.weight, padding_idx=self.padding_idx)


def quantize_model_int8(model: nn.Module) -> nn.Module:
    """Return a deep-copied MiniLlama with all 2-D weights quantized to INT8."""
    q_model = copy.deepcopy(model)
    if hasattr(q_model, "reset_kv_cache"):
        q_model.reset_kv_cache()

    # Cache (weight_q, scale) by original tensor id so tied weights (e.g. token_embeddings & lm_head) stay shared
    quantized_cache: dict[int, tuple[Tensor, Tensor]] = {}

    def get_quantized(weight: Tensor) -> tuple[Tensor, Tensor]:
        key = id(weight)
        if key not in quantized_cache:
            quantized_cache[key] = naiveINT8_quantization(weight.detach())
        return quantized_cache[key]

    def replace_modules(module: nn.Module) -> None:
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear) and child.weight.dim() == 2:
                w_q, s = get_quantized(child.weight)
                bias = child.bias.detach().clone() if child.bias is not None else None
                setattr(module, name, QuantizedLinear(w_q, s, bias=bias))
            elif isinstance(child, nn.Embedding) and child.weight.dim() == 2:
                w_q, s = get_quantized(child.weight)
                setattr(module, name, QuantizedEmbedding(w_q, s, padding_idx=child.padding_idx))
            else:
                replace_modules(child)

    replace_modules(q_model)
    return q_model
