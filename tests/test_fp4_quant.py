"""nvfp / mxfp fake-quantizers against inline ports of the WUSH release's
reference math (fp32 arithmetic, e4m3 block scales under a global scale for
NVFP4, true e8m0 block scales with the 4/3 grid stretch for MXFP4)."""
import pytest
import torch

from qllmt.nn.walo_helpers import (
    cast_to_fp4,
    get_quantization_params,
    simulated_mxfp_absmax_quant,
    simulated_nvfp_absmax_quant,
)


def _rtn_e2m1_even(x):
    grid = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=x.dtype)
    sign = torch.sign(x); a = x.abs()
    idx = torch.bucketize(a, (grid[:-1] + grid[1:]) / 2, right=False)  # nearest, ties -> lower code
    # ties-to-even on the code index: bump when exactly on a midpoint and lower code is odd
    mid = (grid[:-1] + grid[1:]) / 2
    on_tie = (a[..., None] == mid).any(-1)
    q = grid[idx]
    q = torch.where(on_tie & (idx % 2 == 1), grid[(idx + 1).clamp(max=7)], q)
    return q * sign


def _ref_nvfp(x):
    xf = x.float().unflatten(-1, (-1, 16)); gabs = xf.abs().amax(-1, keepdim=True)
    gs = 6 * 448 / gabs.amax()
    s = ((gabs / 6) * gs).clamp(-448, 448).to(torch.float8_e4m3fn).float() / gs
    s = torch.where(s == 0, torch.ones_like(s), s)
    return (_rtn_e2m1_even(xf / s) * s).flatten(-2).to(x.dtype)


def _ref_mxfp(x):
    xf = x.float().unflatten(-1, (-1, 32)); gabs = xf.abs().amax(-1, keepdim=True)
    e8m0 = (gabs.clamp(min=2.0 ** -126).log2().floor() - 2).clamp(-127, 127).exp2()
    return (_rtn_e2m1_even(xf * 0.75 / e8m0) * e8m0 * (4 / 3)).flatten(-2).to(x.dtype)


@pytest.fixture()
def x():
    torch.manual_seed(0)
    return (torch.randn(64, 256) * torch.rand(1, 256) * 3).to(torch.bfloat16)


def test_cast_to_fp4_is_round_half_to_even():
    t = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -2.5, 7.0])
    assert cast_to_fp4(t.clone()).tolist() == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, -0.0, -2.0, 6.0]


def test_scales_are_fp32_and_mxfp_scales_are_powers_of_two(x):
    s_nv = get_quantization_params(x, format='nvfp')
    s_mx = get_quantization_params(x, format='mxfp')
    assert s_nv.dtype == torch.float32 and s_mx.dtype == torch.float32
    assert torch.equal(s_mx.log2(), s_mx.log2().round())  # true e8m0


def test_mxfp_matches_reference_exactly(x):
    out = simulated_mxfp_absmax_quant(x)
    assert out.dtype == x.dtype and out.shape == x.shape
    assert torch.equal(out, _ref_mxfp(x))


def test_nvfp_matches_reference(x):
    out = simulated_nvfp_absmax_quant(x)
    assert out.dtype == x.dtype and out.shape == x.shape
    ref = _ref_nvfp(x)
    differing = (out != ref).float().mean().item()
    assert differing < 1e-3, differing  # bf16 arithmetic used to move ~3% of elements
    assert torch.allclose(out.float(), ref.float(), rtol=0.0, atol=1e-2 * x.float().abs().max())


def test_nvfp_triton_rejects_non_divisible_last_dim():
    pytest.importorskip('triton')
    from qllmt.nn.nvfp_triton import rtn_nvfp4_kernel_wrapper
    # the check fires before any kernel launch, so no GPU is needed
    with pytest.raises(ValueError, match='divisible by 16'):
        rtn_nvfp4_kernel_wrapper(torch.randn(4, 40))
