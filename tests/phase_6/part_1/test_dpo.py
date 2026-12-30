"""Phase 6 · Part 1 · Topic 8 — Preference alignment: the DPO loss

Phase 6 does not train DPO, but you should be able to explain the loss term by
term. These tests check that your understanding is exact:

* ``run_dpo_loss``: ``−log σ(β·[(log π_θ(y_w) − log π_ref(y_w)) − (log π_θ(y_l) − log π_ref(y_l))])``
  on hand-worked values, the implicit rewards, ``ln 2`` when the policy equals
  the reference, the role of β, numerical stability for large margins, and
  the direction of the gradients,
* ``run_sequence_logprobs``: summed response log-probabilities (prompt and
  padding masked with ``-100``), the ``log π(y | x)`` that DPO compares,
* a toy optimisation: minimising the DPO loss raises the chosen response's
  likelihood relative to the rejected one.
"""

import math

import pytest
import torch

from tests.adapters_0 import run_dpo_loss, run_sequence_logprobs
from tests.phase_6.common import reference_sequence_logprobs


def _t(*values):
    return torch.tensor(values, dtype=torch.float64)


# ============================================================================
# DPO loss
# ============================================================================


class TestDpoLoss:
    def test_hand_example(self):
        # chosen: policy is 2 nats above the reference, rejected: 3 nats below.
        loss, chosen, rejected = run_dpo_loss(_t(-10.0), _t(-20.0), _t(-12.0), _t(-17.0), beta=0.1)
        torch.testing.assert_close(chosen, _t(0.2))
        torch.testing.assert_close(rejected, _t(-0.3))
        assert loss.item() == pytest.approx(math.log1p(math.exp(-0.5)), abs=1e-9)  # 0.474077
        assert loss.ndim == 0

    @pytest.mark.parametrize("beta", [0.01, 0.1, 0.5, 2.0])
    def test_policy_equal_to_reference_gives_ln2(self, beta):
        logps = _t(-5.0, -12.5, -40.0)
        other = _t(-7.0, -3.0, -41.0)
        loss, chosen, rejected = run_dpo_loss(logps, other, logps, other, beta)
        assert loss.item() == pytest.approx(math.log(2))
        assert torch.count_nonzero(chosen) == 0 and torch.count_nonzero(rejected) == 0

    def test_batch_mean(self):
        pc, pr = _t(-1.0, -2.0, -3.0), _t(-4.0, -1.0, -3.5)
        rc, rr = _t(-1.5, -2.5, -2.0), _t(-3.0, -1.5, -3.0)
        beta = 0.3
        loss, _, _ = run_dpo_loss(pc, pr, rc, rr, beta)
        margins = beta * ((pc - rc) - (pr - rr))
        expected = sum(math.log1p(math.exp(-m)) for m in margins.tolist()) / 3
        assert loss.item() == pytest.approx(expected)

    def test_depends_only_on_the_log_ratios(self):
        """Adding the same constant to π_θ and π_ref of a response changes nothing:
        DPO only sees how far the policy moved away from the reference."""
        pc, pr, rc, rr = _t(-3.0), _t(-6.0), _t(-4.0), _t(-5.0)
        base, _, _ = run_dpo_loss(pc, pr, rc, rr, 0.1)
        shifted, _, _ = run_dpo_loss(pc - 50, pr + 7, rc - 50, rr + 7, 0.1)
        assert shifted.item() == pytest.approx(base.item())

    def test_beta_scales_the_margin(self):
        pc, pr, rc, rr = _t(-3.0), _t(-6.0), _t(-4.0), _t(-5.0)  # margin of 2 nats in favour of y_w
        losses = [run_dpo_loss(pc, pr, rc, rr, beta)[0].item() for beta in (0.05, 0.1, 0.5, 1.0)]
        assert losses == sorted(losses, reverse=True), "A larger β sharpens the loss for the same margin"
        assert all(loss < math.log(2) for loss in losses)

    def test_large_margins_are_stable(self):
        loss, _, _ = run_dpo_loss(_t(0.0), _t(-5000.0), _t(0.0), _t(0.0), beta=1.0)
        assert loss.item() == pytest.approx(0.0, abs=1e-12)
        loss, _, _ = run_dpo_loss(_t(-5000.0), _t(0.0), _t(0.0), _t(0.0), beta=1.0)
        assert math.isfinite(loss.item()) and loss.item() == pytest.approx(5000.0)

    def test_gradient_directions(self):
        pc = _t(-4.0, -9.0).requires_grad_()
        pr = _t(-5.0, -8.0).requires_grad_()
        loss, _, _ = run_dpo_loss(pc, pr, _t(-4.5, -9.0), _t(-5.0, -8.5), beta=0.1)
        loss.backward()
        assert (pc.grad < 0).all(), "Minimising the loss must push log π_θ(y_w | x) up"
        assert (pr.grad > 0).all(), "... and log π_θ(y_l | x) down"
        torch.testing.assert_close(pc.grad, -pr.grad)


# ============================================================================
# Summed response log-probabilities
# ============================================================================


class TestSequenceLogprobs:
    def test_matches_reference(self):
        torch.manual_seed(0)
        logits = torch.randn(3, 10, 17, dtype=torch.float64)
        labels = torch.randint(0, 17, (3, 10))
        labels[:, :4] = -100  # prompt
        labels[1, 8:] = -100  # padding
        out = run_sequence_logprobs(logits, labels)
        assert out.shape == (3,)
        torch.testing.assert_close(out.double(), reference_sequence_logprobs(logits, labels))

    def test_hand_example(self):
        # One sequence of 3 tokens with a uniform model over 4 tokens: positions 1 and 2 are labelled.
        logits = torch.zeros(1, 3, 4)
        labels = torch.tensor([[-100, 2, 3]])
        assert run_sequence_logprobs(logits, labels).item() == pytest.approx(2 * math.log(0.25))

    def test_shift_and_masking(self):
        torch.manual_seed(1)
        logits = torch.randn(1, 6, 9, dtype=torch.float64)
        labels = torch.tensor([[-100, -100, 4, 1, 7, -100]])
        base = run_sequence_logprobs(logits, labels)
        changed = logits.clone()
        changed[:, 0] += 5.0  # predicts labels[1] = -100
        changed[:, 4:] += torch.randn(1, 2, 9, dtype=torch.float64)  # predict labels[5] = -100 and nothing
        torch.testing.assert_close(run_sequence_logprobs(changed, labels), base)
        labels2 = labels.clone()
        labels2[0, 0] = 3  # the first label is never predicted
        torch.testing.assert_close(run_sequence_logprobs(logits, labels2), base)

    def test_padding_does_not_change_the_value(self):
        torch.manual_seed(2)
        logits = torch.randn(1, 5, 11, dtype=torch.float64)
        labels = torch.tensor([[-100, 3, 4, 5, 6]])
        padded_logits = torch.cat([logits, torch.randn(1, 3, 11, dtype=torch.float64)], dim=1)
        padded_labels = torch.cat([labels, torch.full((1, 3), -100)], dim=1)
        torch.testing.assert_close(
            run_sequence_logprobs(padded_logits, padded_labels), run_sequence_logprobs(logits, labels)
        )


# ============================================================================
# DPO on a toy policy
# ============================================================================


class TestDpoToyOptimisation:
    def test_dpo_prefers_the_chosen_response(self):
        torch.manual_seed(0)
        vocab, seq = 8, 6
        prompt = 2
        chosen = torch.tensor([[1, 5, 3, 3, 2, 0]])
        rejected = torch.tensor([[1, 5, 6, 7, 7, 4]])
        labels_w, labels_l = chosen.clone(), rejected.clone()
        labels_w[:, :prompt] = -100
        labels_l[:, :prompt] = -100

        ref_logits = torch.randn(1, seq, vocab)
        policy_logits = ref_logits.clone().requires_grad_()  # the policy starts at the reference
        opt = torch.optim.SGD([policy_logits], lr=0.5)

        def logps(logits):
            return run_sequence_logprobs(logits, labels_w), run_sequence_logprobs(logits, labels_l)

        with torch.no_grad():
            ref_w, ref_l = logps(ref_logits)
        losses = []
        for _ in range(50):
            # Both responses share a policy here; only the label rows differ.
            pw, pl = logps(policy_logits)
            loss, _, _ = run_dpo_loss(pw, pl, ref_w, ref_l, beta=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        pw, pl = logps(policy_logits.detach())
        assert losses[0] == pytest.approx(math.log(2), abs=1e-5)
        assert losses[-1] < 0.1
        assert (pw - ref_w).item() > 0, "The chosen response became more likely than under the reference"
        assert (pl - ref_l).item() < 0, "The rejected response became less likely"
