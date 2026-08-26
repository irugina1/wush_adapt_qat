"""Pin the pieces of the plain-torch loop that must match HALO's composer runs."""
import math

import pytest
import torch

from llmfoundry_utils import DecoupledAdamW, build_optimizer
from train import _build_lr_scheduler_lambda, _parse_time_to_batches


def composer_linear_with_warmup(step, total, warmup, alpha_f=0.0):
    # composer LinearWithWarmupScheduler at `step` completed batches
    if step < warmup:
        return step / warmup
    frac = (step - warmup) / (total - warmup)
    return alpha_f + (1 - alpha_f) * (1 - frac)


def test_lr_schedule_matches_composer_step_for_step():
    total, warmup = 59, 20  # gsm8k, BS=128, 20ba warmup
    lr_lambda = _build_lr_scheduler_lambda(
        'linear_decay_with_warmup', {'t_warmup': '20ba', 'alpha_f': 0},
        total_steps=total, steps_per_epoch=total)
    factors = [lr_lambda(i) for i in range(total)]
    expected = [composer_linear_with_warmup(i, total, warmup) for i in range(total)]
    assert factors == pytest.approx(expected)
    assert factors[0] == 0.0 and factors[warmup] == 1.0
    assert factors[-1] == pytest.approx(1 / 39)  # last step is NOT a zero-LR no-op


def test_lr_schedule_zero_warmup_starts_at_full_lr():
    lr_lambda = _build_lr_scheduler_lambda(
        'linear_decay_with_warmup', {'t_warmup': '0ba', 'alpha_f': 0},
        total_steps=10, steps_per_epoch=10)
    assert lr_lambda(0) == 1.0
    assert lr_lambda(9) == pytest.approx(0.1)


def test_time_parsing_no_clamp():
    assert _parse_time_to_batches('0ba', steps_per_epoch=10) == 0
    assert _parse_time_to_batches('20ba', steps_per_epoch=10) == 20
    assert _parse_time_to_batches('1ep', steps_per_epoch=59) == 59
    assert _parse_time_to_batches('2ep', steps_per_epoch=59) == 118
    assert _parse_time_to_batches('1dur', steps_per_epoch=59, total_steps=59) == 59
    assert _parse_time_to_batches('0.5dur', steps_per_epoch=59, total_steps=59) == 30
    with pytest.raises(ValueError):
        _parse_time_to_batches('3tok', steps_per_epoch=10)


def test_decoupled_adamw_decay_is_not_scaled_by_lr():
    torch.manual_seed(0)
    lr, wd = 1e-5, 0.1
    p_dec = torch.nn.Parameter(torch.ones(4))
    p_torch = torch.nn.Parameter(torch.ones(4))
    opt_dec = DecoupledAdamW([p_dec], lr=lr, weight_decay=wd)
    opt_torch = torch.optim.AdamW([p_torch], lr=lr, weight_decay=wd)
    for p in (p_dec, p_torch):
        p.grad = torch.zeros_like(p)  # isolate the decay term
    opt_dec.step(); opt_torch.step()
    # composer: p *= 1 - (lr/initial_lr)*wd = 0.9 ; torch: p *= 1 - lr*wd = 1 - 1e-6
    torch.testing.assert_close(p_dec.detach(), torch.full((4,), 1 - wd))
    torch.testing.assert_close(p_torch.detach(), torch.full((4,), 1 - lr * wd))


def test_decoupled_adamw_decay_follows_schedule_not_magnitude():
    p = torch.nn.Parameter(torch.ones(2))
    opt = DecoupledAdamW([p], lr=1e-3, weight_decay=0.1)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: 0.5)  # schedule factor 0.5
    p.grad = torch.zeros_like(p)
    opt.step()
    torch.testing.assert_close(p.detach(), torch.full((2,), 1 - 0.5 * 0.1))
    assert opt.param_groups[0]['weight_decay'] == 0.0  # torch's coupled decay stays off


def test_build_optimizer_decays_all_params():
    model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.LayerNorm(4))
    opt = build_optimizer(model, 'decoupled_adamw', {'lr': 1e-4, 'weight_decay': 0.1})
    assert isinstance(opt, DecoupledAdamW)
    assert len(opt.param_groups) == 1  # llm-foundry: one group, norms/biases included
    assert opt.param_groups[0]['decoupled_weight_decay'] == 0.1


def test_simulated_kernel_works_without_grid_in_config():
    from qllmt.nn import wrap_model
    m = torch.nn.Sequential(torch.nn.Linear(8, 8, bias=False)).bfloat16()
    wrap_model(m, {'kernel': 'simulated'}, exceptions=[])  # base.yaml-style: no fwd/bwd keys
    y = m(torch.randn(3, 8, dtype=torch.bfloat16))
    y.float().sum().backward()
    assert m[0].hq_config['fwd']['quant_x'] == 'none' and m[0].weight.grad is not None


def test_resume_position():
    from train import _resume_position
    # fresh run
    assert _resume_position(0, 0, 100) == (0, 0)
    # mid-epoch: skip the consumed batches of the same epoch
    assert _resume_position(0, 37, 100) == (0, 37)
    assert _resume_position(2, 237, 100) == (2, 37)
    # a save at an epoch's last step records the old epoch fully consumed
    assert _resume_position(0, 100, 100) == (1, 0)
    assert _resume_position(2, 300, 100) == (3, 0)
    # inconsistent state fails loudly
    with pytest.raises(ValueError):
        _resume_position(2, 100, 100)  # behind the epoch start
    with pytest.raises(ValueError):
        _resume_position(0, 150, 100)  # past the epoch end
