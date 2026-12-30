import math

import torch

IGNORE_INDEX = -100

def toknize_with_masking(tokenizer, example, max_length, system_prompt= None):
    messages = [] if system_prompt is None else [{"role": "system",
                                                  "content": system_prompt}]
    messages += [{"role": "user", "content": example["instruction"]},
                 {"role": "assistant", "content": example["response"]}]
    kwargs = {"tokenize": True, "return_dict": False}
    prompt = tokenizer.apply_chat_template(messages[:-1],add_generation_prompt=True, **kwargs)
    full = tokenizer.apply_chat_template(messages, **kwargs)
    assert full[:len(prompt)] == prompt, "prompt is not a prefix of the full chat"
    labels = [IGNORE_INDEX] * len(prompt) + full[len(prompt):]
    full, labels = full[:max_length], labels[:max_length]  # None keeps everything
    return {"input_ids": full, "attention_mask": [1] * len(full), "labels": labels}


def collate(features, pad_token_id, label_pad_token_id=IGNORE_INDEX, pad_to_multiple_of=None):
    """Pad every row on the right to the longest row in the batch."""
    longest = max(len(f["input_ids"]) for f in features)
    if pad_to_multiple_of:
        longest = math.ceil(longest / pad_to_multiple_of) * pad_to_multiple_of

    def pad(key, value):
        return torch.tensor([f[key] + [value] * (longest - len(f[key])) for f in features],
                            dtype=torch.long)

    return {"input_ids": pad("input_ids", pad_token_id),
            "attention_mask": pad("attention_mask", 0),
            "labels": pad("labels", label_pad_token_id)}
