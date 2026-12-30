"""RoSTE baseline kernel (fwdwalo_ROSTE*) and its H/I selection
(qllmt/nn/roste_selection.py). The Hadamard side needs the CUDA-only
fast-hadamard-transform package; those tests are skipped without it."""
import pytest
import torch

from qllmt.nn.roste_selection import select_roste_rotations, unselected_roste_modules
from qllmt.nn.walo_context import token_mask
from qllmt.nn.walo_linear import WaloLinear, parse_kernel_name
from qllmt.nn.walo_sidecar import (
    collect_transforms,
    load_and_restore_sidecar,
    restore_sidecar_for_init,
    save_hadamard_config,
    save_sidecar,
)
from qllmt.nn.wrapping_utils import wrap_model

try:
    import fast_hadamard_transform  # noqa: F401
    HAS_FHT = torch.cuda.is_available()
except ImportError:
    HAS_FHT = False
needs_fht = pytest.mark.skipif(not HAS_FHT, reason='fast_hadamard_transform + CUDA required')

C = 256
KERNEL = 'fwdwalo_ROSTE_int3g128'


class Mlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.up = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)
        self.down = torch.nn.Linear(C, C, bias=False, dtype=torch.bfloat16)

    def forward(self, x):
        return self.down(torch.nn.functional.silu(self.gate(x)) * self.up(x))


def make(kernel=KERNEL, device='cpu'):
    torch.manual_seed(0)
    model = Mlp().to(device)
    wrap_model(model, config={'kernel': kernel}, exceptions=[])
    return model


def fwd(model):
    def run(mb):
        with token_mask(mb.get('attention_mask')):
            model(mb['x'])
    return run


def test_parse():
    s = parse_kernel_name('fwdwalo_ROSTE_int3g128')
    assert (s.transformation, s.group_size, s.precision) == ('roste', None, 'int3g128')
    assert s.selects_rotation and s.needs_sidecar and not s.caches_transforms and not s.is_wush
    assert parse_kernel_name('fwdwalo_ROSTEG128_int4g32').group_size == 128
    with pytest.raises(ValueError, match='_fixed has no meaning'):
        parse_kernel_name('fwdwalo_ROSTE_fixed_int3g128')
    assert not parse_kernel_name('fwdwalo_WUSHG128_fixed_int3g128').selects_rotation


def test_unselected_forward_raises_and_choice_validated():
    model = make()
    with pytest.raises(RuntimeError, match='no selected rotation'):
        model(torch.randn(2, C, dtype=torch.bfloat16))
    with pytest.raises(ValueError):
        model.gate.roste_choice = 'wush'
    plain = make('fwdwalo_I_int3g128')
    with pytest.raises(ValueError, match='non-ROSTE'):
        plain.gate.roste_choice = 'identity'


def test_identity_choice_matches_identity_kernel():
    ref = make('fwdwalo_I_int3g128')
    model = make()
    for _, m in unselected_roste_modules(model):
        m.roste_choice = 'identity'
    x = torch.randn(4, 5, C, dtype=torch.bfloat16)
    assert torch.equal(model(x), ref(x))


@needs_fht
@pytest.mark.parametrize('ref_kernel,kernel', [('fwdwalo_H_int3g128', 'fwdwalo_ROSTE_int3g128'),
                                               ('fwdwalo_HG64_int3g128', 'fwdwalo_ROSTEG64_int3g128')])
def test_hadamard_choice_matches_hadamard_kernel(ref_kernel, kernel):
    ref = make(ref_kernel, 'cuda')
    model = make(kernel, 'cuda')
    for _, m in unselected_roste_modules(model):
        m.roste_choice = 'hadamard'
    x = torch.randn(4, 5, C, dtype=torch.bfloat16, device='cuda', requires_grad=True)
    x2 = x.detach().clone().requires_grad_(True)
    y, y_ref = model(x), ref(x2)
    assert torch.equal(y, y_ref)
    y.float().square().sum().backward()
    y_ref.float().square().sum().backward()
    assert torch.equal(x.grad, x2.grad)
    assert torch.equal(model.gate.weight.grad, ref.gate.weight.grad)


@needs_fht
def test_switch_evicts_eval_weight_cache():
    model = make(device='cuda').eval()
    x = torch.randn(3, C, dtype=torch.bfloat16, device='cuda')
    model.gate.roste_choice = 'identity'
    y_i = model.gate(x)
    model.gate.roste_choice = 'hadamard'
    y_h = model.gate(x)
    ref = make('fwdwalo_H_int3g128', 'cuda').eval()
    assert torch.equal(y_h, ref.gate(x)) and not torch.equal(y_i, y_h)


def _manual_errors(model, mbs, choice):
    """Reference E per layer: set every layer to `choice`, record each layer's
    input by hook, then compute the errors directly from the definition."""
    from qllmt.nn import fwdwalo_fns
    for m in model.modules():
        if isinstance(m, WaloLinear):
            m.roste_choice = choice
    inputs = {}
    hooks = [m.register_forward_pre_hook(
        lambda mod, args, name=name: inputs.setdefault(name, []).append(args[0].detach().clone()))
        for name, m in model.named_modules() if isinstance(m, WaloLinear)]
    with torch.no_grad():
        for mb in mbs:
            model(mb['x'])
    for h in hooks:
        h.remove()
    errs = {}
    for name, m in model.named_modules():
        if not isinstance(m, WaloLinear):
            continue
        spec = m.active_spec
        wR = fwdwalo_fns._transform(m.weight, spec, None)
        e_w = (m.quantize_fn(wR).float() - wR.float()).pow(2).mean().item()
        x = torch.cat([t.reshape(-1, C) for t in inputs[name]])
        xR = fwdwalo_fns._transform(x, spec, None)
        e_x = (m.quantize_fn(xR).float() - xR.float()).pow(2).mean().item()
        errs[name] = e_w + e_x
    return errs


def _batches(device, n=3):
    torch.manual_seed(1)
    out = []
    for _ in range(n):
        x = torch.randn(4, 6, C, dtype=torch.bfloat16, device=device)
        x[..., 7] *= 40     # an outlier channel feeding gate/up: rotating it away pays off
        out.append({'x': x})
    return out


@needs_fht
def test_selection_matches_manual_errors_and_argmin():
    model = make(device='cuda')
    mbs = _batches('cuda')
    stats = select_roste_rotations(model, mbs, fwd(model))
    assert not unselected_roste_modules(model)
    assert set(stats) == {'gate', 'up', 'down'}
    choices = {n: m.roste_choice for n, m in model.named_modules() if isinstance(m, WaloLinear)}
    ref = make(device='cuda')
    man_i = _manual_errors(ref, mbs, 'identity')
    man_h = _manual_errors(ref, mbs, 'hadamard')
    for name, st in stats.items():
        assert st['err_identity'] == pytest.approx(man_i[name], rel=1e-4)
        assert st['err_hadamard'] == pytest.approx(man_h[name], rel=1e-4)
        assert choices[name] == ('hadamard' if st['err_hadamard'] < st['err_identity'] else 'identity')
    # the outlier channel makes the rotation win on the layers that read x
    assert choices['gate'] == choices['up'] == 'hadamard'


@needs_fht
def test_selection_excludes_padding():
    torch.manual_seed(2)
    x = torch.randn(2, 8, C, dtype=torch.bfloat16, device='cuda')
    mask = torch.ones(2, 8, device='cuda'); mask[:, :3] = 0
    x_pad = x.clone(); x_pad[:, :3] = 0; x_pad[:, :3, 11] = 500.0   # loud padding states
    a = make(device='cuda')
    sa = select_roste_rotations(a, [{'x': x_pad, 'attention_mask': mask}], fwd(a))
    b = make(device='cuda')
    sb = select_roste_rotations(b, [{'x': x[:, 3:].contiguous()}], fwd(b))
    for k in ('err_x_identity', 'err_x_hadamard'):
        assert sa['gate'][k] == pytest.approx(sb['gate'][k], rel=1e-3)


def test_sidecar_round_trip(tmp_path):
    model = make()
    model.gate.roste_choice, model.up.roste_choice, model.down.roste_choice = 'hadamard', 'identity', 'hadamard'
    model.gate._roste_errors = {'err_identity': 2.0, 'err_hadamard': 1.0}
    save_sidecar(tmp_path, collect_transforms(model))
    save_hadamard_config(tmp_path, {'kernel': KERNEL})
    fresh = make()
    assert load_and_restore_sidecar(fresh, tmp_path) == 3
    assert [fresh.gate.roste_choice, fresh.up.roste_choice, fresh.down.roste_choice] == \
        ['hadamard', 'identity', 'hadamard']
    assert fresh.gate._roste_errors == {'err_identity': 2.0, 'err_hadamard': 1.0}
    # init from a RoSTE checkpoint into a RoSTE run restores strictly too
    again = make()
    assert restore_sidecar_for_init(again, tmp_path) == 3 and again.up.roste_choice == 'identity'


def test_missing_sidecar_is_loud(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_and_restore_sidecar(make(), tmp_path)
