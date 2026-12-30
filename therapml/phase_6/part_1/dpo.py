"""Direct Preference Optimization from first principles (Phase 6, Part 1).

DPO trains a policy to prefer a chosen response y_w over a rejected one y_l,
while measuring both against a frozen reference model.
"""
import torch.nn.functional as F

IGNORE_INDEX = -100


def sequence_logprobs(logits, labels):
    """log p(response | prompt) for each sequence: the sum over scored tokens.

    logits: (batch, seq, vocab), labels: (batch, seq).
    The output at position t predicts labels[t + 1], so the two are shifted by
    one. Prompt and padding positions are labelled -100 and contribute nothing.
    It is a sum, not a mean: it is the log of the product of token probabilities.
    """
    logp = F.log_softmax(logits[:, :-1], dim=-1)
    targets = labels[:, 1:]
    mask = targets != IGNORE_INDEX
    # -100 is not a valid index, so swap in 0 and zero those terms afterwards
    picked = logp.gather(-1, targets.masked_fill(~mask, 0).unsqueeze(-1)).squeeze(-1)
    return (picked * mask).sum(dim=-1)


def dpo_loss(policy_chosen_logps, policy_rejected_logps,
             reference_chosen_logps, reference_rejected_logps, beta):
    """DPO loss (Rafailov et al., 2023).

    A response's implicit reward is beta times how much more likely the policy
    makes it than the reference does. The loss is -log sigmoid of the margin
    (chosen reward - rejected reward): it falls as the margin grows.
    beta sets how strongly a given change in log-probability counts.
    logsigmoid stays finite for very large margins, unlike log(sigmoid(x)).

    Returns (mean loss, chosen rewards, rejected rewards).
    """
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps)
    loss = -F.logsigmoid(chosen_rewards - rejected_rewards).mean()
    return loss, chosen_rewards, rejected_rewards
