"""Dataset quality pass and split (Phase 6, Part 2, Step 1)."""
import random


def normalize(text):
    """Lower-case and collapse every run of whitespace to one space."""
    return " ".join(text.split()).lower()


def quality_filter(examples, min_response_words=3):
    """Drop empty, too short and duplicate examples.

    Each example is checked in that order and counted under the first reason
    that applies. Only kept examples are remembered for the duplicate check, so
    the first occurrence survives. The input is not modified.

    Returns (kept, removed): the original dicts in order, and a count per reason.
    """
    kept, seen = [], set()
    removed = {"empty": 0, "too_short": 0, "duplicate": 0}

    for example in examples:
        instruction, response = example["instruction"], example["response"]
        if not instruction.strip() or not response.strip():
            removed["empty"] += 1
        elif len(response.split()) < min_response_words:
            removed["too_short"] += 1
        else:
            key = (normalize(instruction), normalize(response))
            if key in seen:  # a set lookup keeps the whole pass linear
                removed["duplicate"] += 1
            else:
                seen.add(key)
                kept.append(example)

    return kept, removed


def train_val_split(examples, val_fraction=0.1, seed=0):
    """Shuffle reproducibly and split into (train, val).

    A local generator leaves the global RNG untouched, and a copy of the list
    is shuffled so the caller's list keeps its order.
    """
    shuffled = list(examples)
    random.Random(seed).shuffle(shuffled)
    n_val = round(len(shuffled) * val_fraction)
    return shuffled[n_val:], shuffled[:n_val]
