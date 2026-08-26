import functools
import re
from typing import Optional, Tuple

import torch

from ..functional.quantization import int8_absmax_quantize

### Constants
FP4_E2M1_MAX = 6
FP8_E4M3_MAX = 448
NVFP_GROUPSIZE = 16
MXFP_GROUPSIZE = 32
FP32_EXPONENT_BIAS = 127
FP32_MIN_NORMAL = 2 ** (-FP32_EXPONENT_BIAS + 1)

FP4_SCALE = 3 / 4


# Utility function for inversion. Only ever called on 1-element tensors (the
# nvfp global scale), where torch.compile's dispatch overhead would dwarf the
# work — plain eager on purpose.
def get_reciprocal(x):
    if isinstance(x, torch.Tensor):
        return torch.where(x == 0, torch.tensor(0.0, dtype=x.dtype), 1.0 / x)
    elif isinstance(x, (float, int)):
        return 0.0 if x == 0 else 1.0 / x
    else:
        raise TypeError("Input must be a float, int, or a torch.Tensor.")


### NVFP Quantization ###
@torch.compile(dynamic=True)
def cast_to_fp4(x):
    sign = torch.sign(x)
    x = torch.abs(x)
    x[(x >= 0.0) & (x <= 0.25)] = 0.0
    x[(x > 0.25) & (x < 0.75)] = 0.5
    x[(x >= 0.75) & (x <= 1.25)] = 1.0
    x[(x > 1.25) & (x < 1.75)] = 1.5
    x[(x >= 1.75) & (x <= 2.5)] = 2.0
    x[(x > 2.5) & (x < 3.5)] = 3.0
    x[(x >= 3.5) & (x <= 5.0)] = 4.0
    x[x > 5.0] = 6.0
    return x * sign


@torch.compile(dynamic=True)
def quantize_dequantize_fp4(x: torch.Tensor, scales: torch.Tensor, pre_mul: float = 1.0):
    """Fake-quantize `x` to e2m1 with per-group `scales` (fp32), computing in
    fp32 like the triton kernel and the WUSH release (bf16 arithmetic here
    moved ~3% of elements by one fp4 step). `pre_mul` is the MXFP4 3/4 grid
    stretch: q = rtn(x * 3/4 / s), deq = q * s / (3/4) — applied as a separate
    exact factor so it matches the reference bit-for-bit."""
    xf = x.to(torch.float32)
    if pre_mul != 1.0:
        xf = xf * pre_mul
    q = cast_to_fp4(xf / scales).mul(scales)
    if pre_mul != 1.0:
        q = q / pre_mul
    return q.to(x.dtype)


#### MXFP quantization
def cast_to_eBm0(x: torch.Tensor, ebits: int, emax: int):
    """
    Args:
        x: input tensor
        ebits: number of exponent bits
        emax: maximum exponent value for element data format
    """
    assert ebits % 2 == 0, "EBm0 expects even number of bits"
    # (inputs are absmax-derived and non-negative by construction; an
    # `x.ge(0).all()` assert here would be a GPU->CPU sync per quantize call)
    qmin = -(2 ** (ebits - 1) - 1)
    qmax = +(2 ** (ebits - 1) - 1)
    # We clamp values instead of overflow (see https://github.com/microsoft/microxcaling/blob/7bc41952de394f5cc5e782baf132e7c7542eb4e4/mx/mx_ops.py#L83)
    return 2 ** (x.clamp(min=FP32_MIN_NORMAL).log2().floor().clamp(qmin, qmax) - emax)


def _group_size(format: str) -> int:
    if format == 'nvfp':
        return NVFP_GROUPSIZE
    if format == 'mxfp':
        return MXFP_GROUPSIZE
    raise ValueError(f'Unsupported format: {format}')


def _reshape_before_quantization(
        x: torch.Tensor,
        scales: Optional[torch.Tensor] = None,
        format='nvfp',
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    dim = x.ndim - 1
    x = x.unflatten(dim, (-1, _group_size(format)))
    if scales is not None:
        scales = scales.unsqueeze(dim + 1)
    return x, scales


def get_quantization_params(
        x: torch.Tensor,
        format: str = 'nvfp',
) -> torch.Tensor:
    """
    Get group-wise scales for an input tensor.
    """
    dim = x.ndim - 1

    # group-wise quantization
    reduce_dim = dim + 1

    x, _ = _reshape_before_quantization(x, format=format)

    x_min, x_max = torch.aminmax(x, dim=reduce_dim, keepdim=True)

    # Symmetric quantization. Everything from here on is fp32: the absmax of a
    # bf16 tensor is bf16-exact, but `absmax / 6` is not, and a bf16 division
    # here moved the e4m3 block scale by a step on ~1.5% of the groups.
    group_absmax = torch.maximum(-x_min, x_max).to(torch.float32)
    scales = group_absmax / FP4_E2M1_MAX

    # Reshape back
    x = x.flatten(dim, dim + 1)
    scales = scales.squeeze(dim + 1)
    group_absmax = group_absmax.squeeze(dim + 1)

    if format == 'nvfp':
        # e4m3 block scales under a global fp32 scale (NVFP4). The global
        # absmax is the max of the per-group absmaxes — no re-read of x.
        global_scale = FP4_E2M1_MAX * FP8_E4M3_MAX * get_reciprocal(
            group_absmax.amax().to(torch.float32).view(1),
        )
        # Clamp, convert to fp8, convert back, and rescale in one chain.
        # The clamp keeps the e4m3 cast from overflowing to inf (matches the
        # WUSH release's quantizer).
        scales = (scales * global_scale).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX) \
            .to(torch.float8_e4m3fn) \
            .to(torch.float32) \
            .mul(get_reciprocal(global_scale))
    elif format == 'mxfp':
        # MXFP4: a true e8m0 block scale 2^(floor(log2 absmax) - 2); the 4/3
        # grid stretch (https://arxiv.org/abs/2502.20586, as in the WUSH
        # release's mxfp4 reference) is applied by quantize_dequantize_fp4 via
        # pre_mul=FP4_SCALE, not folded into the scale (which would make it a
        # non-power-of-two no MX hardware can represent).
        scales = cast_to_eBm0(group_absmax, ebits=8, emax=2)
    else:
        raise ValueError(f'Unsupported format: {format}')

    # Set scales to 1 if zero. A non-finite scale (inf input) is left to
    # surface as NaN in the loss — checking isfinite here would force a
    # GPU->CPU sync on every quantize call.
    scales[scales == 0] = 1

    return scales


def _simulated_fp4_absmax_quant(x, format):
    scales = get_quantization_params(x, format=format)
    original_shape = x.shape
    original_dtype = x.dtype
    return quantize_dequantize_fp4(
        *_reshape_before_quantization(x, scales, format=format),
        pre_mul=FP4_SCALE if format == 'mxfp' else 1.0,
    ).reshape(original_shape).to(original_dtype)


simulated_nvfp_absmax_quant = functools.partial(_simulated_fp4_absmax_quant, format='nvfp')
simulated_mxfp_absmax_quant = functools.partial(_simulated_fp4_absmax_quant, format='mxfp')


def _simulated_int_group_quant(x, group_size: int, qmax: int = 7):
    """Group-wise symmetric integer quantize-dequantize: an fp32 absmax scale
    per `group_size` contiguous channels of the last dim, codes in
    [-qmax, qmax] (INT4: qmax=7, INT3: qmax=3). Like the fp4 simulate path it
    returns the dequantized tensor (per-group scales along the contraction dim
    cannot be a single-scale exact integer GEMM, so the GEMM runs on the
    dequantized bf16 operands). All arithmetic in fp32."""
    original_shape = x.shape
    original_dtype = x.dtype
    xf = x.to(torch.float32).unflatten(-1, (-1, group_size))
    scales = (xf.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-8)
    q = (xf / scales).round().clamp(-qmax, qmax) * scales
    return q.reshape(original_shape).to(original_dtype)


# int<B>g<N> precision names (the same pattern walo_linear.parse_kernel_name
# validates against — keep the vocabulary in one place).
INT_GROUP_PRECISION_RE = re.compile(r'int([34])g(\d+)')


def _quantize_fn_by_precision(precision):
    """Quantizer for a WALO precision name.

    int8 returns (integer-valued bf16 codes, fp32 tensor-wise scale) and the
    matmul runs on the codes with one fp32 scale epilogue -- the arithmetic of
    an INT8 GEMM kernel, identical to the HALO simulated path (see
    quantization.int8_absmax_quantize / int8_mm). The fp4 formats are
    quantize-dequantize (simulated) and return the dequantized tensor.
    """
    if precision == 'int8':
        return functools.partial(int8_absmax_quantize, granularity='global')
    elif precision == 'int4':
        # symmetric tensor-wise INT4 (15 levels): the INT8 arithmetic with qmax=7,
        # same exact integer-GEMM path (codes x codes, fp32 accumulate, one scale)
        return functools.partial(int8_absmax_quantize, granularity='global', qmax=7)
    elif (m := INT_GROUP_PRECISION_RE.fullmatch(precision)):
        # group-wise INT4/INT3 (int<B>g<N>): fp32 scale per N channels, dequantized like fp4
        bits, group_size = int(m.group(1)), int(m.group(2))
        return functools.partial(_simulated_int_group_quant, group_size=group_size,
                                 qmax=2 ** (bits - 1) - 1)
    elif precision == 'nvfp':
        return simulated_nvfp_absmax_quant
    elif precision == 'nvfp_four_over_six':
        from .nvfp_triton import rtn_nvfp4_four_over_six_kernel_wrapper
        return rtn_nvfp4_four_over_six_kernel_wrapper
    elif precision == 'nvfp_triton':
        from .nvfp_triton import rtn_nvfp4_kernel_wrapper
        return rtn_nvfp4_kernel_wrapper
    elif precision == 'mxfp':
        return simulated_mxfp_absmax_quant
    else:
        raise ValueError(f'Unsupported precision: {precision}')
