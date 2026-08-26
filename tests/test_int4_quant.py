"""INT4 = the INT8 exact-integer-GEMM arithmetic with qmax=7 (symmetric, 15 levels).
Codes must be exact integers in [-7, 7]; the code x code product stays exact in a
bf16 GEMM with fp32 accumulation, one fp32 scale epilogue."""
import torch
from qllmt.functional.quantization import int8_absmax_quantize, int8_mm
from qllmt.nn.walo_helpers import _quantize_fn_by_precision


def test_int4_codes_match_fp64_reference():
    torch.manual_seed(0)
    x = (torch.randn(256, 320) * 3).bfloat16()
    q, s = int8_absmax_quantize(x, 'global', qmax=7)
    xf = x.double()
    rs = xf.abs().amax().clamp(min=1e-5) / 7
    rq = (xf / rs).round().clamp(-7, 7)
    assert q.dtype == torch.bfloat16 and torch.equal(q, q.round()) and q.abs().max() <= 7
    assert s.dtype == torch.float32 and torch.allclose(s.double(), rs, rtol=1e-6)
    diff = (q.double() - rq).abs()
    assert diff.max() <= 1 and (diff > 0).float().mean() < 1e-3


def test_int4_codes_are_exact_in_bf16_gemm():
    torch.manual_seed(1)
    a = torch.randint(-7, 8, (48, 64), dtype=torch.int8)
    b = torch.randint(-7, 8, (64, 40), dtype=torch.int8)
    assert torch.equal(int8_mm(a.bfloat16(), b.bfloat16()), (a.int() @ b.int()).float())


def test_precision_dispatch_int4():
    torch.manual_seed(2)
    fn = _quantize_fn_by_precision('int4')
    x = (torch.randn(64, 128) * 2).bfloat16()
    q, s = fn(x)
    assert q.abs().max() <= 7 and torch.equal(q, q.round())
    # dequantized RTN error is bounded by ~half a step (bf16 storage of x vs the
    # fp32 quantization arithmetic can push a boundary value a hair past 0.5*s;
    # exactness of the codes themselves is covered by the fp64-reference test)
    assert ((q * s).float() - x.float()).abs().max() <= s.item() * 0.51


def test_int4_wraps_into_walo_linear():
    from qllmt.nn.walo_linear import parse_kernel_name
    spec = parse_kernel_name('fwdwalo_H_int4')
    assert spec.precision == 'int4'
    spec = parse_kernel_name('fwdwalo_WUSHG32_fixed_int4')
    assert spec.precision == 'int4' and spec.is_wush


def test_int4_group_quant():
    torch.manual_seed(3)
    from qllmt.nn.walo_helpers import _quantize_fn_by_precision
    x = (torch.randn(64, 128) * 2).bfloat16()
    y = _quantize_fn_by_precision('int4g32')(x)  # the dispatch the kernel actually uses
    assert y.shape == x.shape and y.dtype == x.dtype
    # per-group fp64 reference
    xf = x.double().unflatten(-1, (-1, 32))
    s = (xf.abs().amax(-1, keepdim=True) / 7).clamp(min=1e-8)
    ref = ((xf / s).round().clamp(-7, 7) * s).reshape(x.shape)
    # the function returns bf16 (like the fp4 simulate path) -> compare at bf16
    assert (y != ref.to(torch.bfloat16)).float().mean() < 1e-3  # boundary ties only
    # each group has at most 15 distinct quantized values
    g = y.double().unflatten(-1, (-1, 32))[0, 0]
    assert torch.unique(g).numel() <= 15


def test_int4_group_spec_parsing():
    from qllmt.nn.walo_linear import parse_kernel_name
    spec = parse_kernel_name('fwdwalo_HG32_int4g32')
    assert spec.precision == 'int4g32'
    spec = parse_kernel_name('fwdwalo_WUSHG128_fixed_int4g32')
    assert spec.precision == 'int4g32' and spec.is_wush and spec.fixed
    import pytest
    with pytest.raises(ValueError):
        parse_kernel_name('fwdwalo_H_int4gx')


def test_int3_group_quant_and_parsing():
    torch.manual_seed(4)
    from qllmt.nn.walo_helpers import _quantize_fn_by_precision
    fn = _quantize_fn_by_precision('int3g32')
    x = (torch.randn(64, 128) * 2).bfloat16()
    y = fn(x)
    xf = x.double().unflatten(-1, (-1, 32))
    s = (xf.abs().amax(-1, keepdim=True) / 3).clamp(min=1e-8)
    ref = ((xf / s).round().clamp(-3, 3) * s).reshape(x.shape)
    assert (y != ref.to(torch.bfloat16)).float().mean() < 1e-3
    g = y.double().unflatten(-1, (-1, 32))[0, 0]
    assert torch.unique(g).numel() <= 7
    from qllmt.nn.walo_linear import parse_kernel_name
    assert parse_kernel_name('fwdwalo_WUSHG32_fixed_int3g32').precision == 'int3g32'
