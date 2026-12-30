"""Tests for WaloLinear kernel-name parsing, forward/backward, and wrapping.

CPU-friendly: Hadamard kernels need the CUDA-only fast-hadamard-transform
package and are skipped when it is unavailable (WUSH kernels use the scipy
Hadamard and always run).
"""

import pytest
import torch

from qllmt.nn.walo_linear import WaloLinear, parse_kernel_name
from qllmt.nn.walo_sidecar import collect_transforms, restore_transforms
from qllmt.nn.wrapping_utils import is_wrapped, unwrap_model, wrap_model

try:
    import fast_hadamard_transform  # noqa: F401
    HAS_FHT = torch.cuda.is_available()
except ImportError:
    HAS_FHT = False

IN_F, OUT_F, BATCH, SEQ = 64, 32, 3, 8


def make_linear(dtype=torch.bfloat16):
    torch.manual_seed(0)
    return torch.nn.Linear(IN_F, OUT_F, bias=False, dtype=dtype)


def wrap_one(kernel):
    lin = make_linear()
    return WaloLinear.from_unquantized(lin, name='test_layer', hq_config={'kernel': kernel}), lin


def test_parse_kernel_name():
    spec = parse_kernel_name('fwdwalo_WUSHG16_fixed_nvfp')
    assert (spec.transformation, spec.group_size, spec.precision, spec.fixed) == \
        ('wush', 16, 'nvfp', True)
    assert parse_kernel_name('fwdwalo_HG32_int8').group_size == 32
    with pytest.raises(ValueError):
        parse_kernel_name('fwdwalo_WUSHG12_int8')  # not a power of 2


@pytest.mark.parametrize('kernel,precision,transformation,gs,fixed,weight_only', [
    ('fwdwalo_I_int8', 'int8', 'identity', None, False, False),
    ('fwdwalo_H_int8', 'int8', 'hadamard', None, False, False),
    ('fwdwalo_HG16_nvfp', 'nvfp', 'hadamard', 16, False, False),
    ('fwdwalo_WUSH_int8', 'int8', 'wush', None, False, False),
    ('fwdwalo_WUSHG16_fixed_nvfp', 'nvfp', 'wush', 16, True, False),
    ('fwdwalo_WUSHG16_fixed_nvfp_four_over_six', 'nvfp_four_over_six', 'wush', 16, True, False),
    ('fwdwalo_WWUSHG16_fixed_mxfp', 'mxfp', 'wwush', 16, True, False),
    ('fwdwalo_WUSHG32_weightonly_int8', 'int8', 'wush', 32, False, True),
])
def test_kernel_name_parsing(kernel, precision, transformation, gs, fixed, weight_only):
    module, _ = wrap_one(kernel)
    assert module.spec.precision == precision
    assert module.spec.transformation == transformation
    assert module.spec.group_size == gs
    assert module.spec.fixed == fixed
    assert module.spec.weight_only == weight_only


def test_bad_kernel_names():
    with pytest.raises(ValueError):
        wrap_one('fwdwalo_I_fp16')  # unknown precision
    with pytest.raises(ValueError):
        wrap_one('fwdwalo_XYZ_int8')  # unknown transformation
    with pytest.raises(ValueError):
        wrap_one('walo2_I_int8')  # unknown level


def _run_fwd_bwd(module, x=None):
    if x is None:
        torch.manual_seed(1)
        x = torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16)
    x = x.clone().requires_grad_(True)
    y = module(x)
    y.float().pow(2).sum().backward()
    return x, y


@pytest.mark.parametrize('kernel', [
    'fwdwalo_I_int8',
    'fwdwalo_WUSH_int8',
    'fwdwalo_WUSHG16_int8',
    'fwdwalo_WUSHG16_fixed_int8',
    'fwdwalo_WUSHG16_weightonly_int8',
    'fwdwalo_WWUSHG16_fixed_int8',
    'fwdwalo_WUSHG16_fixed_nvfp',
    'fwdwalo_WUSHG16_fixed_mxfp',
])
def test_forward_backward(kernel):
    module, lin = wrap_one(kernel)
    x, y = _run_fwd_bwd(module)

    assert y.shape == (BATCH, SEQ, OUT_F)
    assert y.dtype == torch.bfloat16
    assert x.grad is not None and x.grad.shape == x.shape
    assert module.weight.grad is not None and module.weight.grad.shape == module.weight.shape
    assert y.isfinite().all() and x.grad.isfinite().all() and module.weight.grad.isfinite().all()

    # simulated int8/fp4 quantization should stay close to the bf16 reference
    y_ref = lin(x.detach().float().to(torch.bfloat16))
    rel = (y.detach().float() - y_ref.float()).norm() / y_ref.float().norm()
    assert rel < 0.25, f'{kernel}: rel err {rel:.3f}'


@pytest.mark.skipif(not HAS_FHT, reason='fast_hadamard_transform needs CUDA')
@pytest.mark.parametrize('kernel', ['fwdwalo_H_int8', 'fwdwalo_HG16_int8'])
def test_forward_backward_hadamard(kernel):
    module, _ = wrap_one(kernel)
    module.cuda()  # the fast Hadamard kernel is CUDA-only
    torch.manual_seed(1)
    x = torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16, device='cuda')
    xa, y = _run_fwd_bwd(module, x)
    assert y.isfinite().all() and xa.grad.isfinite().all() and module.weight.grad.isfinite().all()


def test_fixed_transformation_caches():
    module, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    assert module.T_x is None and module.T_w is None
    _run_fwd_bwd(module)
    assert module.T_x is not None and module.T_w is not None
    assert module.T_x.shape == (IN_F // 16, 16, 16)
    assert module.T_x.dtype == torch.float32
    t_x = module.T_x.clone()
    _run_fwd_bwd(module)
    assert torch.equal(module.T_x, t_x), '_fixed transforms must not be recomputed'


def test_transforms_stay_out_of_state_dict():
    """T_x/T_w are non-persistent buffers: even after calibration they must not
    enter state_dict(), or resuming into a freshly wrapped model (whose buffers
    are None) would fail strict load / silently drop them. They travel in the
    walo_transforms.pt sidecar instead."""
    module, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    _run_fwd_bwd(module)
    assert module.T_x is not None  # calibrated
    state = module.state_dict()
    assert 'T_x' not in state and 'T_w' not in state
    # a fresh module loads this state strictly, and stays uncalibrated
    fresh, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    fresh.load_state_dict(state, strict=True)
    assert fresh.T_x is None and fresh.T_w is None


def test_online_transformation_not_cached():
    module, _ = wrap_one('fwdwalo_WUSHG16_int8')
    _run_fwd_bwd(module)
    assert module.T_x is None and module.T_w is None, \
        'non-_fixed kernels recompute transforms every forward'


def test_weight_only_activations_untouched():
    module, lin = wrap_one('fwdwalo_WUSHG16_fixed_weightonly_int8')
    x, y = _run_fwd_bwd(module)
    # weight-only + int8-on-weight still transforms both sides; the result
    # must differ from the fully-quantized version (activations unquantized)
    # and be strictly closer to the bf16 reference.
    module_full, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    _, y_full = _run_fwd_bwd(module_full)
    assert not torch.equal(y.detach(), y_full.detach()), \
        'weight_only output identical to fully-quantized output — flag ignored?'
    y_ref = lin(x.detach())
    err_wo = (y.detach().float() - y_ref.float()).norm()
    err_full = (y_full.detach().float() - y_ref.float()).norm()
    assert err_wo < err_full


def test_default_backward_matches_reference_reconstructions():
    """The backward must use the quantize-dequantized
    tensors mapped through the *inverse* transform: ex = ey @ q~w with
    q~w = invert(q(w @ T_w.t()), T_x), and gw = ey.t() @ q~x with
    q~x = invert(q(x @ T_x.t()), T_w). Swapping the T_w/T_x pairing (or using
    raw x/w) fails this test."""
    from qllmt.functional.quantization import int8_absmax_quantize
    from qllmt.nn.wush_online import apply_transform, invert_block_transform

    module, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    torch.manual_seed(1)
    x = torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16)
    _run_fwd_bwd(module, x)  # calibrates T_x/T_w
    module.weight.grad = None
    T_x, T_w = module.T_x, module.T_w

    xa = x.clone().requires_grad_(True)
    y = module(xa)
    torch.manual_seed(2)
    ey = torch.randn_like(y)
    y.backward(ey)

    # The inverse transform commutes with the backward matmuls and is applied
    # to the (smaller) matmul results, so compute the reference the same way.
    x2d = x.reshape(-1, IN_F)
    wH, xH = apply_transform(module.weight.detach(), T_w), apply_transform(x2d, T_x)
    # INT8: the products run on the integer codes with fp32 accumulation and
    # the tensor-wise scale applied once (quantization.int8_mm), not on a
    # bf16 quantize-dequantized copy.
    qwH, s_w = int8_absmax_quantize(wH, 'global')
    qxH, s_x = int8_absmax_quantize(xH, 'global')
    ey2d = ey.reshape(-1, OUT_F).float()
    expected_ex = invert_block_transform(
        ((ey2d @ qwH.float()) * s_w).to(torch.bfloat16), T_x).view(x.shape)
    expected_gw = invert_block_transform(
        ((ey2d.mT @ qxH.float()) * s_x).to(torch.bfloat16), T_w)

    assert torch.allclose(xa.grad.float(), expected_ex.float(), atol=1e-2, rtol=1e-2)
    assert torch.allclose(module.weight.grad.float(), expected_gw.float(), atol=1e-2, rtol=1e-2)
    # and it must NOT equal the straight-through grads on this quantized kernel
    assert not torch.equal(xa.grad, torch.matmul(ey2d.bfloat16(), module.weight.detach()).view(x.shape))


def test_wrap_unwrap_roundtrip():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(IN_F, IN_F, bias=False, dtype=torch.bfloat16),
        torch.nn.Linear(IN_F, OUT_F, bias=False, dtype=torch.bfloat16),
    )
    w0 = model[0].weight.detach().clone()
    assert not is_wrapped(model)
    wrap_model(model, config={'kernel': 'fwdwalo_WUSHG16_fixed_int8'}, exceptions=[])
    assert is_wrapped(model)
    assert isinstance(model[0], WaloLinear)
    assert model.hadamard_config['kernel'] == 'fwdwalo_WUSHG16_fixed_int8'

    unwrap_model(model)
    assert not is_wrapped(model)
    assert type(model[0]) is torch.nn.Linear
    assert torch.equal(model[0].weight, w0)


def test_wrap_skips_exceptions():
    model = torch.nn.ModuleDict({
        'proj': torch.nn.Linear(IN_F, OUT_F, bias=False, dtype=torch.bfloat16),
        'lm_head': torch.nn.Linear(IN_F, OUT_F, bias=False, dtype=torch.bfloat16),
    })
    wrap_model(model, config={'kernel': 'fwdwalo_I_int8'})
    assert isinstance(model['proj'], WaloLinear)
    assert type(model['lm_head']) is torch.nn.Linear


def test_apply_keeps_transforms_fp32():
    """.to(dtype)/.half() must not downcast the fp32 T_x/T_w buffers —
    T_w == inv(T_x).t() only holds to bf16 error after a downcast."""
    module, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    _run_fwd_bwd(module)
    t_x = module.T_x.clone()
    module.to(torch.float16)
    assert module.weight.dtype == torch.float16
    assert module.T_x.dtype == torch.float32
    assert torch.equal(module.T_x, t_x)


def test_sidecar_roundtrip():
    from qllmt.nn.walo_sidecar import save_sidecar, load_sidecar

    model = torch.nn.Sequential(
        torch.nn.Linear(IN_F, IN_F, bias=False, dtype=torch.bfloat16),
    )
    wrap_model(model, config={'kernel': 'fwdwalo_WUSHG16_fixed_int8'}, exceptions=[])
    torch.manual_seed(1)
    model(torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16))  # calibrate

    transforms = collect_transforms(model)
    assert set(transforms) == {'0'} and transforms['0']['T_x'].dtype == torch.float32

    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        assert save_sidecar(tmp, collect_transforms(model)) is not None
        loaded = load_sidecar(tmp)
    fresh = torch.nn.Sequential(
        torch.nn.Linear(IN_F, IN_F, bias=False, dtype=torch.bfloat16),
    )
    wrap_model(fresh, config={'kernel': 'fwdwalo_WUSHG16_fixed_int8'}, exceptions=[])
    assert restore_transforms(fresh, loaded) == 1
    assert torch.equal(fresh[0].T_x, model[0].T_x)
    assert torch.equal(fresh[0].T_w, model[0].T_w)


def test_frozen_weight_cache_lifecycle():
    """No-grad forwards of static-weight kernels cache the quantized weight;
    train() must evict it (it holds a full weight copy)."""
    module, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    x = torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16)
    module(x)  # grad-enabled: calibrates T but must not populate the cache
    assert module._frozen_qwH_cache is None
    module.eval()
    with torch.no_grad():
        module(x)
    assert module._frozen_qwH_cache is not None
    cached = module._frozen_qwH_cache[1]
    with torch.no_grad():
        module(x)
    assert module._frozen_qwH_cache[1] is cached  # reused, not recomputed
    module.train()
    assert module._frozen_qwH_cache is None


def test_parse_had_fallback_flag():
    spec = parse_kernel_name('fwdwalo_WUSHG16_fixed_had-fallback_nvfp')
    assert spec.had_fallback and spec.fixed and spec.precision == 'nvfp' and spec.group_size == 16
    assert parse_kernel_name('fwdwalo_WUSHG16_had-fallback_fixed_int8').had_fallback
    assert not parse_kernel_name('fwdwalo_WUSHG16_fixed_nvfp').had_fallback  # off by default
    assert parse_kernel_name('fwdwalo_WWUSHG16_had-fallback_mxfp').had_fallback
    with pytest.raises(ValueError, match='_had-fallback only applies to WUSH'):
        parse_kernel_name('fwdwalo_HG16_had-fallback_int8')



def test_calibration_honors_token_mask():
    from qllmt.nn.walo_context import token_mask
    torch.manual_seed(3)
    x = torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16)
    mask = torch.ones(BATCH, SEQ, dtype=torch.long); mask[:, :SEQ // 2] = 0   # left padding
    x_pad = x.clone(); x_pad[:, :SEQ // 2] = 50.0                                 # loud pad states
    ref, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    ref(x[:, SEQ // 2:])                                                           # calibrate on real tokens only
    masked, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    with token_mask(mask):
        masked(x_pad)
    torch.testing.assert_close(masked.T_x, ref.T_x)
    unmasked, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    unmasked(x_pad)
    assert not torch.allclose(unmasked.T_x, ref.T_x, atol=1e-3)
    bad, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    with pytest.raises(ValueError, match='token mask'), token_mask(mask[:, :-1]):
        bad(x_pad)


def test_restore_transforms_rejects_wrong_shape():
    module, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    # a bare module's name in named_modules() is '' (collect_transforms uses the same)
    bad = {'': {'T_x': torch.eye(32).expand(IN_F // 32, 32, 32).contiguous(),
                'T_w': torch.eye(32).expand(IN_F // 32, 32, 32).contiguous()}}
    with pytest.raises(ValueError, match='expects'):
        restore_transforms(module, bad)
    ok = {'': {'T_x': torch.eye(16).expand(IN_F // 16, 16, 16).contiguous(),
               'T_w': torch.eye(16).expand(IN_F // 16, 16, 16).contiguous()}}
    assert restore_transforms(module, ok) == 1


def test_restore_sidecar_for_init_gates_on_checkpoint_kernel(tmp_path):
    import json
    from qllmt.nn.walo_sidecar import restore_sidecar_for_init, save_sidecar
    fixed, _ = wrap_one('fwdwalo_WUSHG16_fixed_int8')
    # (a) checkpoint from a non-caching kernel, no sidecar: fine, nothing restored
    (tmp_path / 'hadamard_config.json').write_text(json.dumps({'kernel': 'fwdwalo_HG16_int8'}))
    assert restore_sidecar_for_init(fixed, tmp_path) == 0 and fixed.T_x is None
    # (b) checkpoint from a caching kernel but no sidecar: strict -> error
    (tmp_path / 'hadamard_config.json').write_text(json.dumps({'kernel': 'fwdwalo_WUSHG16_fixed_int8'}))
    with pytest.raises(FileNotFoundError):
        restore_sidecar_for_init(fixed, tmp_path)
    # (c) both cache: restored
    save_sidecar(tmp_path, {'': {'T_x': torch.eye(16).expand(IN_F // 16, 16, 16).contiguous(),
                                 'T_w': torch.eye(16).expand(IN_F // 16, 16, 16).contiguous()}})
    assert restore_sidecar_for_init(fixed, tmp_path) == 1 and fixed.T_x is not None
    # (d) live kernel does not cache: sidecar ignored, no error
    online, _ = wrap_one('fwdwalo_WUSHG16_int8')
    assert restore_sidecar_for_init(online, tmp_path) == 0


# ---- exact INT8 arithmetic and full-dim (non-power-of-two) Hadamard/WUSH ----

def _int8_codes(t):
    from qllmt.functional.quantization import int8_absmax_quantize
    q, s = int8_absmax_quantize(t, 'global')
    return q.double(), s.double()


def test_int8_forward_and_backward_use_exact_integer_gemm():
    """fwdwalo_*_int8 multiplies the INT8 codes exactly and applies the two
    tensor-wise scales once in fp32 -- the arithmetic of HALO's INT8 kernels
    (and of the HALO simulated path) -- instead of a bf16 GEMM on
    quantize-dequantized operands. The backward products with the codes are
    fp32-accumulated with the scale applied once, too."""
    module, _ = wrap_one('fwdwalo_I_int8')
    torch.manual_seed(1)
    x = torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16)
    xa = x.clone().requires_grad_(True)
    y = module(xa)
    torch.manual_seed(2)
    ey = torch.randn_like(y)
    y.backward(ey)

    qx, sx = _int8_codes(x.reshape(-1, IN_F))
    qw, sw = _int8_codes(module.weight.detach())
    y_ref = ((qx @ qw.T) * (sx * sw)).view(y.shape)
    # integer products are exact; only the final bf16 rounding (and fp32 vs
    # fp64 rounding of the scale product at a tie) can differ
    assert torch.allclose(y.double(), y_ref, rtol=2 ** -7, atol=0)
    assert (y == y_ref.to(torch.bfloat16)).float().mean() > 0.99
    # a bf16 GEMM on dequantized operands is NOT what we compute
    y_deq = torch.nn.functional.linear((qx * sx).bfloat16(), (qw * sw).bfloat16())
    assert not torch.equal(y.detach(), y_deq)

    ey2d = ey.reshape(-1, OUT_F).double()
    ex_ref = ((ey2d @ qw) * sw).view(x.shape)
    gw_ref = (ey2d.T @ qx) * sx
    for got, ref in ((xa.grad, ex_ref), (module.weight.grad, gw_ref)):
        assert torch.allclose(got.double(), ref, rtol=2 ** -7, atol=1e-3 * ref.abs().mean())


def test_weight_only_int8_multiplies_unquantized_activations_by_codes():
    module, _ = wrap_one('fwdwalo_I_weightonly_int8')
    torch.manual_seed(1)
    x = torch.randn(BATCH, SEQ, IN_F, dtype=torch.bfloat16)
    with torch.no_grad():
        y = module(x)
    qw, sw = _int8_codes(module.weight.detach())
    y_ref = ((x.reshape(-1, IN_F).double() @ qw.T) * sw).view(y.shape)
    assert torch.allclose(y.double(), y_ref, rtol=2 ** -7, atol=1e-3 * y_ref.abs().mean())


@pytest.mark.parametrize('n,K', [(24, 12), (56, 28), (64, 1), (96, 12), (3072, 12), (14336, 28)])
def test_hadamard_factor_and_dense_matrix(n, K):
    from qllmt.functional.hadamard import dense_hadamard, hadamard_factor
    assert hadamard_factor(n) == K
    if n > 256:
        return  # the big ones are checked against right_had on the GPU below
    M = dense_hadamard(n, dtype=torch.float64)
    assert M.shape == (n, n)
    assert torch.allclose(M @ M.T, torch.eye(n, dtype=torch.float64), atol=1e-12)
    assert torch.equal(M.abs() * n ** .5, torch.ones(n, n, dtype=torch.float64))


def test_hadamard_factor_unknown_size():
    from qllmt.functional.hadamard import dense_hadamard, hadamard_factor
    assert hadamard_factor(10) is None and hadamard_factor(1000) is None
    with pytest.raises(ValueError, match='No Hadamard matrix of size 10'):
        dense_hadamard(10)


@pytest.mark.skipif(not HAS_FHT, reason='fast_hadamard_transform needs CUDA')
@pytest.mark.parametrize('n', [56, 3072, 4096, 14336])
def test_dense_hadamard_matches_right_had(n):
    """dense_hadamard must be the very matrix right_had (the Hadamard kernels,
    HALO-1/2) applies -- including the Kronecker construction for the
    non-power-of-two Llama sizes."""
    from qllmt.functional.hadamard import dense_hadamard, right_had
    M = dense_hadamard(n, dtype=torch.float32, device='cuda')
    eye = torch.eye(n, dtype=torch.float32, device='cuda')
    assert torch.allclose(right_had(eye), M, atol=1e-5)
    assert torch.allclose(right_had(eye, transpose=True), M.T, atol=1e-5)


def test_full_dim_wush_on_non_pow2_in_features():
    """A full-dim WUSH layer on a non-power-of-two input size (Llama-3's
    down_proj is 14336 = 512 x 28) uses the Kronecker Hadamard factor instead
    of refusing."""
    torch.manual_seed(0)
    n = 24
    lin = torch.nn.Linear(n, OUT_F, bias=False, dtype=torch.bfloat16)
    module = WaloLinear.from_unquantized(lin, name='down_proj', hq_config={'kernel': 'fwdwalo_WUSH_fixed_int8'})
    torch.manual_seed(1)
    x = torch.randn(BATCH, SEQ, n, dtype=torch.bfloat16)
    xa, y = _run_fwd_bwd(module, x)
    assert module.T_x.shape == (1, n, n) and module.T_w.shape == (1, n, n)
    assert torch.allclose(module.T_x[0] @ module.T_w[0].T, torch.eye(n), atol=1e-3)
    assert y.isfinite().all() and xa.grad.isfinite().all() and module.weight.grad.isfinite().all()
    y_ref = lin(x).float()
    assert (y.detach().float() - y_ref).norm() / y_ref.norm() < 0.25
