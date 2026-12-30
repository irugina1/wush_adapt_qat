"""Sequential calibration of `_fixed` WUSH transforms (qllmt/nn/walo_calibration.py)."""
import pytest
import torch

from qllmt.nn.walo_calibration import calibrate_fixed_wush, discover_groups, uncalibrated_fixed_wush_modules
from qllmt.nn.walo_context import token_mask
from qllmt.nn.walo_linear import WaloLinear
from qllmt.nn.wrapping_utils import wrap_model
from qllmt.nn.wush_online import activation_block_gram_sum, wush_transform_calc_online

C, G = 64, 16


class TwoBranch(torch.nn.Module):
    """up/gate share one input (a group), down sees their product, then a tail layer."""

    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.up = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.down = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.tail = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        h = torch.nn.functional.silu(self.gate(x)) * self.up(x)
        return self.tail(self.down(h))


def make(kernel='fwdwalo_WUSHG16_fixed_int8'):
    torch.manual_seed(0)
    model = TwoBranch()
    wrap_model(model, config={'kernel': kernel}, exceptions=[])
    return model


def batches(n=3, rows=5, seq=6, masked=False):
    torch.manual_seed(1)
    out = []
    for _ in range(n):
        x = torch.randn(rows, seq, C, dtype=torch.bfloat16)
        m = torch.ones(rows, seq)
        if masked:
            m[:, :2] = 0  # left padding
        out.append({'x': x, 'attention_mask': m})
    return out


def fwd(model):
    def run(mb):
        with token_mask(mb['attention_mask']):
            model(mb['x'])
    return run


def test_groups_by_shared_input_in_call_order():
    model = make()
    mods = uncalibrated_fixed_wush_modules(model)
    groups = discover_groups(model, fwd(model), batches(1)[0], mods)
    assert [[n for n, _ in g] for g in groups] == [['gate', 'up'], ['down'], ['tail']]
    assert all(m._calib_mode == 'normal' for _, m in mods)


@pytest.mark.parametrize('masked', [False, True])
def test_sequential_calibration_matches_manual(masked):
    model = make()
    mbs = batches(masked=masked)
    n = calibrate_fixed_wush(model, mbs, fwd(model))
    assert n == 4 and not uncalibrated_fixed_wush_modules(model)
    assert all(m._calib_mode == 'normal' and m._calib_gram is None for _, m in model.named_modules() if isinstance(m, WaloLinear))

    # first group: the gram of the raw inputs over all microbatches (padding excluded)
    gram = rows = 0
    for mb in mbs:
        g, r = activation_block_gram_sum(mb['x'].reshape(-1, C), G, token_mask=mb['attention_mask'])
        gram, rows = gram + g, rows + r
    T_x, T_w = wush_transform_calc_online(model.gate.weight, gram / rows, G, log_str='gate')
    assert torch.equal(model.gate.T_x, T_x) and torch.equal(model.gate.T_w, T_w)
    # masking must matter
    g_un, r_un = 0, 0
    for mb in mbs:
        g, r = activation_block_gram_sum(mb['x'].reshape(-1, C), G, token_mask=None)
        g_un, r_un = g_un + g, r_un + r
    if masked:
        assert not torch.allclose(gram / rows, g_un / r_un)

    # second group: its input is the product of the *quantized* gate/up outputs
    gram2 = rows2 = 0
    with torch.no_grad():
        for mb in mbs:
            with token_mask(mb['attention_mask']):
                h = torch.nn.functional.silu(model.gate(mb['x'])) * model.up(mb['x'])
            g, r = activation_block_gram_sum(h.reshape(-1, C), G, token_mask=mb['attention_mask'])
            gram2, rows2 = gram2 + g, rows2 + r
    T_x2, _ = wush_transform_calc_online(model.down.weight, gram2 / rows2, G, log_str='down')
    assert torch.allclose(model.down.T_x, T_x2, atol=1e-5, rtol=1e-4)
    # and NOT the gram of the unquantized gate/up outputs
    gram_u = rows_u = 0
    with torch.no_grad():
        for mb in mbs:
            x = mb['x']
            h = torch.nn.functional.silu(torch.nn.functional.linear(x, model.gate.weight)) * torch.nn.functional.linear(x, model.up.weight)
            g, r = activation_block_gram_sum(h.reshape(-1, C), G, token_mask=mb['attention_mask'])
            gram_u, rows_u = gram_u + g, rows_u + r
    T_xu, _ = wush_transform_calc_online(model.down.weight, gram_u / rows_u, G, log_str='down_unq')
    assert not torch.allclose(model.down.T_x, T_xu, atol=1e-5, rtol=1e-4)

    # a calibrated model trains (forward/backward) and is a no-op to calibrate again
    x = mbs[0]['x'].clone().requires_grad_(True)
    with token_mask(mbs[0]['attention_mask']):
        model(x).float().sum().backward()
    assert x.grad.isfinite().all()
    assert calibrate_fixed_wush(model, mbs, fwd(model)) == 0


def test_weight_only_pinned_without_activations():
    model = make('fwdwalo_WWUSHG16_fixed_int8')
    assert calibrate_fixed_wush(model, batches(1), fwd(model)) == 0 or not uncalibrated_fixed_wush_modules(model)
    assert not uncalibrated_fixed_wush_modules(model)
    T_x, _ = wush_transform_calc_online(model.gate.weight, None, G)
    assert torch.equal(model.gate.T_x, T_x)


def test_modes_restored_on_failure():
    model = make()
    mods = uncalibrated_fixed_wush_modules(model)

    def boom(mb):
        raise RuntimeError('forward failed')

    with pytest.raises(RuntimeError, match='forward failed'):
        calibrate_fixed_wush(model, batches(1), boom)
    assert all(m._calib_mode == 'normal' for _, m in mods)


# --- cached-boundary traversal (QLLMT_CALIB_CACHED) -------------------------

class Block(torch.nn.Module):
    """Toy transformer block: gate/up share an input (one group), down is a
    second group, and the residual makes each block's output depend on its
    predecessors — so a wrong traversal would show up as different statistics."""

    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.up = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.down = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)

    def forward(self, hidden_states, scale=1.0):
        h = torch.nn.functional.silu(self.gate(hidden_states)) * self.up(hidden_states)
        return hidden_states + scale * self.down(h)


class Stack(torch.nn.Module):
    """embed (not wrapped) + a ModuleList of blocks — the shape find_block_list
    looks for. Blocks are called with the hidden state positional and an extra
    keyword, like HF decoder layers."""

    def __init__(self, n_blocks=3):
        super().__init__()
        self.embed = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.layers = torch.nn.ModuleList([Block() for _ in range(n_blocks)])

    def forward(self, x):
        h = self.embed(x)
        for blk in self.layers:
            h = blk(h, scale=0.5)
        return h


def make_stack(n_blocks=3, kernel='fwdwalo_WUSHG16_fixed_int8'):
    torch.manual_seed(0)
    model = Stack(n_blocks)
    wrap_model(model, config={'kernel': kernel}, exceptions=['embed'])
    return model


def stack_ctx(mb):
    return token_mask(mb['attention_mask'])


def _calibrate(monkeypatch, cached, n_blocks=3, masked=True):
    monkeypatch.setenv('QLLMT_CALIB_CACHED', '1' if cached else '0')
    model = make_stack(n_blocks)
    mbs = batches(n=3, masked=masked)
    calibrate_fixed_wush(model, mbs, fwd(model), ctx=stack_ctx)
    return {n: (m.T_x.clone(), m.T_w.clone())
            for n, m in model.named_modules() if isinstance(m, WaloLinear)}


def test_cached_traversal_finds_the_block_list():
    from qllmt.nn.walo_calibration import find_block_list
    model = make_stack()
    blocks = find_block_list(model, uncalibrated_fixed_wush_modules(model))
    assert blocks is model.layers


def test_cached_traversal_matches_prefix(monkeypatch):
    """The whole point: same transforms, ~15x less compute. A group must still
    see inputs produced by the quantized layers before it — carried forward
    instead of recomputed."""
    ref = _calibrate(monkeypatch, cached=False)
    got = _calibrate(monkeypatch, cached=True)
    assert set(ref) == set(got) and len(ref) == 9  # 3 blocks x (gate, up, down)
    for name in ref:
        for which, a, b in (('T_x', ref[name][0], got[name][0]), ('T_w', ref[name][1], got[name][1])):
            assert a.shape == b.shape, name
            diff = (a.float() - b.float()).abs().max().item()
            assert diff < 1e-5, f'{name}.{which}: max |diff| = {diff}'


def test_cached_traversal_matches_prefix_unmasked(monkeypatch):
    ref = _calibrate(monkeypatch, cached=False, masked=False)
    got = _calibrate(monkeypatch, cached=True, masked=False)
    for name in ref:
        assert (ref[name][0].float() - got[name][0].float()).abs().max().item() < 1e-5


def test_cached_falls_back_when_layers_are_outside_a_block_list(monkeypatch, caplog):
    """TwoBranch has no ModuleList of blocks: calibration must still complete,
    via the prefix traversal, rather than failing an hours-old allocation."""
    monkeypatch.setenv('QLLMT_CALIB_CACHED', '1')
    model = make()
    with caplog.at_level('WARNING'):
        calibrate_fixed_wush(model, batches(2), fwd(model), ctx=stack_ctx)
    assert not uncalibrated_fixed_wush_modules(model)
    assert any('falling back to prefix' in r.message for r in caplog.records)


def test_cached_requires_ctx(monkeypatch, caplog):
    """Without a ctx factory the block calls could not rebuild the token mask,
    so padding would leak into the grams: fall back instead."""
    monkeypatch.setenv('QLLMT_CALIB_CACHED', '1')
    model = make_stack()
    with caplog.at_level('WARNING'):
        calibrate_fixed_wush(model, batches(2), fwd(model))
    assert not uncalibrated_fixed_wush_modules(model)
    assert any('no ctx given' in r.message for r in caplog.records)


def test_replace_hidden_handles_keyword_only_blocks():
    from qllmt.nn.walo_calibration import _replace_hidden
    h = torch.zeros(1)
    args, kwargs = _replace_hidden((), {'hidden_states': torch.ones(1), 'scale': 2}, h)
    assert args == () and kwargs['hidden_states'] is h and kwargs['scale'] == 2
    args, kwargs = _replace_hidden((torch.ones(1), 'other'), {'scale': 2}, h)
    assert args[0] is h and args[1] == 'other' and kwargs['scale'] == 2
    with pytest.raises(RuntimeError, match='neither a positional'):
        _replace_hidden((), {'scale': 2}, h)


def _count_block_forwards(monkeypatch, cached, n_blocks):
    monkeypatch.setenv('QLLMT_CALIB_CACHED', '1' if cached else '0')
    model = make_stack(n_blocks)
    calls = [0]
    hooks = [blk.register_forward_pre_hook(lambda *_: calls.__setitem__(0, calls[0] + 1))
             for blk in model.layers]
    try:
        calibrate_fixed_wush(model, batches(n=1), fwd(model), ctx=stack_ctx)
    finally:
        for h in hooks:
            h.remove()
    return calls[0]


@pytest.mark.parametrize('n_blocks', [4, 8])
def test_cached_traversal_is_linear_in_depth(monkeypatch, n_blocks):
    """The reason the cached traversal exists. Prefix re-runs the whole prefix
    per group, so block-forwards grow quadratically with depth; cached advances
    the hidden state once per block, so they grow linearly. Measured by
    counting block forwards, which is the compute, rather than wall clock."""
    prefix = _count_block_forwards(monkeypatch, False, n_blocks)
    cached = _count_block_forwards(monkeypatch, True, n_blocks)
    groups_per_block = 2  # (gate, up) and (down)
    discovery = n_blocks  # both paths first run one full passthrough forward
    # prefix: every group re-runs its whole prefix -> sum of depths, quadratic
    assert prefix == discovery + groups_per_block * n_blocks * (n_blocks + 1) // 2
    # cached: one aborted forward to capture the first block's input, then per
    # block one forward per group plus one advance (none after the last block)
    assert cached == discovery + 1 + n_blocks * groups_per_block + (n_blocks - 1)
    assert cached < prefix
