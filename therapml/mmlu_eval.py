from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

CHOICE_LETTERS = ("A", "B", "C", "D")


def _infer_model_device(model: nn.Module) -> torch.device:
    """Return the device of the first parameter or buffer, or CPU for parameterless toy models."""
    for p in model.parameters():
        return p.device
    for b in model.buffers():
        return b.device
    return torch.device("cpu")


def format_mmlu_prompt(
    subject: str,
    question: str,
    choices: list[str],
    few_shot: list[dict],
) -> str:
    """Build the standard MMLU / lm-evaluation-harness prompt."""
    subject_str = subject.replace("_", " ")
    parts = [f"The following are multiple choice questions (with answers) about {subject_str}.\n\n"]

    for ex in few_shot:
        c0, c1, c2, c3 = ex["choices"]
        letter = CHOICE_LETTERS[int(ex["answer"])]
        parts.append(
            f"{ex['question']}\n"
            f"A. {c0}\n"
            f"B. {c1}\n"
            f"C. {c2}\n"
            f"D. {c3}\n"
            f"Answer: {letter}\n\n"
        )

    c0, c1, c2, c3 = choices
    parts.append(
        f"{question}\n"
        f"A. {c0}\n"
        f"B. {c1}\n"
        f"C. {c2}\n"
        f"D. {c3}\n"
        f"Answer:"
    )
    return "".join(parts)


@torch.no_grad()
def continuation_logprob(
    model: nn.Module,
    context_ids: list[int],
    continuation_ids: list[int],
    context_length: int,
) -> float:
    """Total natural log-probability of `continuation_ids` given `context_ids`."""
    input_seq = (list(context_ids) + list(continuation_ids))[:-1]
    if len(input_seq) > context_length:
        input_seq = input_seq[-context_length:]

    device = _infer_model_device(model)
    x = torch.tensor([input_seq], dtype=torch.long, device=device)

    logits = model(x)[0].float()  # (seq, vocab)
    log_probs = F.log_softmax(logits, dim=-1)

    cont_len = len(continuation_ids)
    pred_log_probs = log_probs[-cont_len:]  # (cont_len, vocab)
    targets = torch.tensor(continuation_ids, dtype=torch.long, device=device)

    picked = pred_log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)
    return float(picked.sum().item())


@torch.no_grad()
def mmlu_eval(
    model: nn.Module,
    encode: Callable[[str], list[int]],
    dev: dict[str, list[dict]],
    test: dict[str, list[dict]],
    *,
    num_shots: int,
    context_length: int,
) -> dict:
    """Few-shot MMLU evaluation loop over `test` subjects."""
    was_training = model.training
    model.eval()
    try:
        choice_cont_ids = [encode(f" {letter}") for letter in CHOICE_LETTERS]

        predictions: dict[str, list[int]] = {}
        per_subject: dict[str, float] = {}
        total_correct = 0
        total_questions = 0

        for subject, questions in test.items():
            few_shot = dev.get(subject, [])[:num_shots] if num_shots > 0 else []
            subj_preds: list[int] = []
            subj_correct = 0

            for item in questions:
                prompt = format_mmlu_prompt(
                    subject=subject,
                    question=item["question"],
                    choices=item["choices"],
                    few_shot=few_shot,
                )
                prompt_ids = encode(prompt)

                scores = [
                    continuation_logprob(model, prompt_ids, cont_ids, context_length)
                    for cont_ids in choice_cont_ids
                ]
                # Lowest index wins ties automatically because range(4) is scanned in order
                best_idx = 0
                best_score = scores[0]
                for i in range(1, 4):
                    if scores[i] > best_score:
                        best_score = scores[i]
                        best_idx = i

                subj_preds.append(best_idx)
                if best_idx == int(item["answer"]):
                    subj_correct += 1

            n_subj = len(questions)
            predictions[subject] = subj_preds
            per_subject[subject] = (subj_correct / n_subj) if n_subj > 0 else 0.0
            total_correct += subj_correct
            total_questions += n_subj

        overall = (total_correct / total_questions) if total_questions > 0 else 0.0
        return {
            "predictions": predictions,
            "per_subject": per_subject,
            "overall": overall,
        }
    finally:
        if was_training:
            model.train()