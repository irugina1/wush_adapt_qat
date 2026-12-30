import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train import _distillation_loss  # noqa: E402


def test_identical_logits_yields_zero_loss():
    torch.manual_seed(0)
    logits = torch.randn(2, 4, 16)
    labels = torch.tensor([[-100, 3, 5, 7], [1, 2, -100, 8]])
    loss = _distillation_loss(logits, logits.clone(), labels, temperature=2.0)
    assert torch.isfinite(loss)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_all_labels_masked_returns_zero():
    s = torch.randn(1, 3, 8, requires_grad=True)
    t = torch.randn(1, 3, 8)
    labels = torch.full((1, 3), -100)
    loss = _distillation_loss(s, t, labels, temperature=1.0)
    assert loss.item() == 0.0
    assert torch.isfinite(loss)
    # The training loop calls backward() unconditionally, so the zero must be
    # graph-connected (a bare torch.zeros(()) leaf would raise).
    loss.backward()
    assert s.grad is not None
    assert torch.all(s.grad == 0)


def test_matches_hand_computed_kl_at_temperature_one():
    # HF shift drops pos 0; pos 1 has uniform logits on both sides ⇒ KL = 0.
    student_logits = torch.tensor([[
        [0.0, 1.0, 2.0, 3.0],
        [9.0, 9.0, 9.0, 9.0],  # pos 1 — uniform
        [0.0, 0.0, 0.0, 0.0],
    ]])
    teacher_logits = torch.tensor([[
        [3.0, 2.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],  # pos 1 — uniform
        [0.0, 0.0, 0.0, 0.0],
    ]])
    labels = torch.tensor([[0, -100, 7]])

    loss = _distillation_loss(student_logits, teacher_logits, labels, temperature=1.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-6)


def test_non_zero_loss_on_different_distributions():
    # Real sanity check: loss is positive when logits disagree at a kept position.
    student_logits = torch.tensor([[
        [0.0, 0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0, 0.0],  # peaky, argmax=0
        [0.0, 0.0, 0.0, 0.0],
    ]])
    teacher_logits = torch.tensor([[
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 10.0],  # peaky, argmax=3
        [0.0, 0.0, 0.0, 0.0],
    ]])
    labels = torch.tensor([[0, -100, 7]])  # shifted → only pos 1 kept
    loss = _distillation_loss(student_logits, teacher_logits, labels, temperature=1.0)
    assert torch.isfinite(loss)
    assert loss.item() > 0.1


def test_temperature_matches_reference_kl():
    """Pin the exact T-scaled objective: KL(softmax(t/T) || log_softmax(s/T)) * T^2
    over the causally shifted, unmasked positions."""
    torch.manual_seed(0)
    s = torch.randn(2, 5, 8)
    t = torch.randn(2, 5, 8)
    labels = torch.randint(0, 8, (2, 5))
    for temperature in (1.0, 2.0, 4.0):
        loss = _distillation_loss(s, t, labels, temperature=temperature)
        s_ref = (s[..., :-1, :].reshape(-1, 8).float() / temperature)
        t_ref = (t[..., :-1, :].reshape(-1, 8).float() / temperature)
        expected = F.kl_div(
            F.log_softmax(s_ref, dim=-1),
            F.softmax(t_ref, dim=-1),
            reduction='batchmean',
        ) * temperature ** 2
        assert loss.item() == pytest.approx(expected.item(), rel=1e-4)
    # And the T^2 factor genuinely changes the value on disagreeing logits.
    l1 = _distillation_loss(s, t, labels, temperature=1.0)
    l2 = _distillation_loss(s, t, labels, temperature=2.0)
    assert l1.item() != pytest.approx(l2.item(), rel=1e-3)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_low_precision_logits_give_fp32_loss_and_finite_scaled_grads(dtype):
    # Under autocast the logits are bf16/fp16. The loss must stay fp32: casting
    # it back to the logits dtype made the backward of that cast overflow a
    # GradScaler-scaled (2**16) gradient to inf under fp16.
    torch.manual_seed(0)
    s = torch.randn(2, 6, 40, dtype=dtype, requires_grad=True)
    t = torch.randn(2, 6, 40, dtype=dtype)
    labels = torch.randint(0, 40, (2, 6))
    labels[0, :3] = -100
    loss = _distillation_loss(s, t, labels, temperature=2.0)
    assert loss.dtype == torch.float32
    (loss * 65536.0).backward()
    assert torch.isfinite(s.grad).all()
    assert torch.all(s.grad[0, :2] == 0)  # ignored positions get no gradient


def test_masked_form_matches_boolean_index_reference():
    torch.manual_seed(1)
    s = torch.randn(3, 7, 33, requires_grad=True)
    t = torch.randn(3, 7, 33)
    labels = torch.randint(0, 33, (3, 7))
    labels[1, :4] = -100
    loss = _distillation_loss(s, t, labels, temperature=1.5)

    ss = s[..., :-1, :].reshape(-1, 33)
    tt = t[..., :-1, :].reshape(-1, 33)
    mask = labels[..., 1:].reshape(-1) != -100
    ref = F.kl_div(
        F.log_softmax(ss[mask] / 1.5, dim=-1), F.softmax(tt[mask] / 1.5, dim=-1), reduction='sum',
    ) / mask.sum() * 1.5 ** 2
    torch.testing.assert_close(loss, ref)
    g_new, = torch.autograd.grad(loss, s, retain_graph=True)
    g_ref, = torch.autograd.grad(ref, s)
    torch.testing.assert_close(g_new, g_ref)


def test_eval_kl_fidelity_matches_training_loss():
    # eval_kl reports sum/count of the same objective train.py optimizes; the
    # dataset-level mean must equal the batchmean loss on a single batch.
    from eval_kl import _fidelity_sums
    torch.manual_seed(0)
    s = torch.randn(2, 5, 8)
    t = torch.randn(2, 5, 8)
    labels = torch.randint(0, 8, (2, 5))
    labels[0, :2] = -100
    kl_sum, agree, n = _fidelity_sums(s, t, labels, temperature=2.0)
    loss = _distillation_loss(s, t, labels, temperature=2.0)
    assert n == (labels[..., 1:] != -100).sum().item()
    assert 0 <= agree <= n
    assert kl_sum / n == pytest.approx(loss.item(), rel=1e-5)
