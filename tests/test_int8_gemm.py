"""The simulated INT8 path must do the arithmetic of an INT8 GEMM kernel (HALO, Sec. 4): symmetric absmax
RTN codes computed in fp32, exact integer products with INT32 accumulation, scales applied once in fp32."""
import pytest
import torch
from qllmt.functional.quantization import int8_absmax_quantize, int8_mm, simulated_global_int8_absmax_quant
from qllmt.nn.fn_modules import _matmul_hq_simulate, SimulatedTwistFormerFn


def ref_quant(x, gran):
    xf = x.double()
    amax = {'global': xf.abs().amax(), 'row_wise': xf.abs().amax(-1, keepdim=True), 'col_wise': xf.abs().amax(-2, keepdim=True)}[gran]
    s = amax.clamp(min=1e-5) / 127
    return (xf / s).round().clamp(-127, 127), s


@pytest.mark.parametrize('gran', ['global', 'row_wise', 'col_wise'])
def test_codes_match_fp64_reference(gran):
    torch.manual_seed(0)
    x = (torch.randn(256, 320) * 3).bfloat16()
    q, s = int8_absmax_quantize(x, gran)
    rq, rs = ref_quant(x, gran)
    assert q.dtype == torch.bfloat16 and torch.equal(q, q.round()) and q.abs().max() <= 127 and s.dtype == torch.float32
    q8, _ = int8_absmax_quantize(x, gran, code_dtype=torch.int8)
    assert torch.equal(q8.bfloat16(), q)
    assert torch.allclose(s.double(), rs, rtol=1e-6)
    diff = (q.double() - rq).abs()
    assert diff.max() <= 1, 'codes may differ from fp64 only by a rounding-boundary tie'
    assert (diff > 0).float().mean() < 1e-3


def test_int8_mm_is_exact():
    torch.manual_seed(0)
    a = torch.randint(-127, 128, (48, 64), dtype=torch.int8)
    b = torch.randint(-127, 128, (64, 40), dtype=torch.int8)
    out = int8_mm(a, b)
    assert out.dtype == torch.float32 and torch.equal(out, (a.int() @ b.int()).float())
    assert torch.equal(int8_mm(a.bfloat16(), b.bfloat16()), out)


@pytest.mark.parametrize('t1,t2', [(False, True), (False, False), (True, False)])
def test_matmul_hq_simulate_matches_integer_kernel_arithmetic(t1, t2):
    """fwd (x @ w.T), bwd1 (e @ w), bwd2 (e.T @ x) shapes, global scales."""
    torch.manual_seed(1)
    m1 = (torch.randn(96, 64) * 2).bfloat16()
    m2 = (torch.randn(80, 64) if t2 else torch.randn(96 if t1 else 64, 48)).bfloat16()
    out = _matmul_hq_simulate(m1, m2, t1, t2, 'none', 'none', 'global', 'global')
    q1, s1 = int8_absmax_quantize(m1, 'global'); q2, s2 = int8_absmax_quantize(m2, 'global')
    q1, s1, q2, s2 = q1.double(), s1.double(), q2.double(), s2.double()
    ref = ((q1.mT if t1 else q1) @ (q2.mT if t2 else q2)) * s1 * s2
    assert out.dtype == torch.bfloat16 and out.shape == ref.shape
    # exact integer sum, one fp32 scale multiply, one bf16 cast: at most 1 bf16 ulp from the fp64 reference
    assert torch.allclose(out.double(), ref, rtol=2 ** -7, atol=0)
    # the old bf16 fake-quant path (q*scale rounded to bf16 before the GEMM) is measurably worse
    old = torch.mm(simulated_global_int8_absmax_quant(m1).mT if t1 else simulated_global_int8_absmax_quant(m1),
                   simulated_global_int8_absmax_quant(m2).mT if t2 else simulated_global_int8_absmax_quant(m2))
    assert (out.double() - ref).abs().sum() <= (old.double() - ref).abs().sum()


def test_row_col_scales_are_applied_in_the_epilogue_or_fall_back():
    torch.manual_seed(2)
    e = torch.randn(64, 96).bfloat16(); w = torch.randn(96, 48).bfloat16()
    # e row-wise (per output row), w col-wise (per output column): separable -> integer path
    out = _matmul_hq_simulate(e, w, False, False, 'none', 'none', 'row_wise', 'col_wise')
    qe, se = int8_absmax_quantize(e, 'row_wise'); qw, sw = int8_absmax_quantize(w, 'col_wise')
    ref = (qe.double() @ qw.double()) * se.double() * sw.double()
    assert torch.allclose(out.double(), ref, rtol=2 ** -7, atol=0)
    # e col-wise: scale varies along the contraction dim -> float fallback must still be correct
    out = _matmul_hq_simulate(e, w, False, False, 'none', 'none', 'col_wise', 'global')
    qe, se = ref_quant(e, 'col_wise'); qw, sw = ref_quant(w, 'global')
    ref = (qe * se) @ (qw * sw)   # bf16 fake-quant path: errors at the bf16 rounding level (2**-8 relative)
    assert (out.double() - ref).norm() / ref.norm() < 1e-2 and (out.double() - ref).abs().max() < 1e-2 * ref.abs().max()


def test_autograd_function_end_to_end_halo0_flags():
    torch.manual_seed(3)
    x = (torch.randn(32, 64) * 0.5).bfloat16().requires_grad_(True)
    w = (torch.randn(40, 64) * 0.05).bfloat16().requires_grad_(True)
    cfg = {'simulate': True,
           'fwd': {'had_x': 'none', 'had_w': 'none', 'quant_x': 'global', 'quant_w': 'global'},
           'bwd1': {'had_e': 'none', 'had_w': 'none', 'quant_e': 'global', 'quant_w': 'global'},
           'bwd2': {'had_e': 'none', 'had_x': 'none', 'quant_e': 'global', 'quant_x': 'global'}}
    y = SimulatedTwistFormerFn.apply(x, w, cfg)
    assert y.dtype == torch.bfloat16 and y.shape == (32, 40)
    y.backward(torch.randn_like(y))
    assert x.grad.isfinite().all() and w.grad.isfinite().all()
    # sanity vs unquantized: INT8 per-tensor error is a few percent, not more
    ref = x.detach().float() @ w.detach().float().T
    assert (y.float() - ref).norm() / ref.norm() < 0.05
