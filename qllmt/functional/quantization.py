import torch
import math


# ---- legacy bf16 fake-quant helpers (quantize-dequantize in the input dtype). Used by the WALO
# kernels (qllmt/nn/walo_helpers.py) and by the non-INT8 fallback path; unchanged on purpose. ----
@torch.compile(dynamic=True)
def simulated_global_int8_absmax_quant(x):
    scale = x.abs().max()
    scale = scale.clamp(min=1e-5) / 127
    return (x / scale).clamp(min=-127, max=127).round() * scale


@torch.compile(dynamic=True)
def simulated_col_wise_int8_absmax_quant(x):
    scales = x.abs().max(dim=-2, keepdim=True)[0]
    scales = scales.clamp(min=1e-5) / 127
    return (x / scales).clamp(min=-127, max=127).round() * scales


@torch.compile(dynamic=True)
def simulated_row_wise_int8_absmax_quant(x):
    scales = x.abs().max(dim=-1, keepdim=True)[0]
    scales = scales.clamp(min=1e-5) / 127
    return (x / scales).clamp(min=-127, max=127).round() * scales


# ---- INT8 GEMM emulation with the arithmetic of HALO's kernels (paper Sec. 4: tensor-wise symmetric
# absmax, round-to-nearest, INT8 x INT8 -> INT32 accumulation, scales applied once at the end). ----
INT8_ABSMAX_MODES = {
    'global': ('int8_absmax_global', 'absmax_global', 'global', 'absmax'),
    'col_wise': ('int8_absmax_col_wise', 'absmax_col_wise', 'col_wise'),
    'row_wise': ('int8_absmax_row_wise', 'absmax_row_wise', 'row_wise'),
}


def int8_absmax_granularity(mode):
    """'global' | 'row_wise' | 'col_wise' for the symmetric INT8 absmax modes, else None."""
    for gran, names in INT8_ABSMAX_MODES.items():
        if mode in names:
            return gran
    return None


@torch.compile(dynamic=True)
def int8_absmax_quantize(x, granularity='global', code_dtype=torch.bfloat16, qmax=127):
    """Symmetric absmax RTN integer codes and the fp32 scale(s) (broadcastable to x). All arithmetic is
    fp32 whatever x.dtype is: dividing and rounding in bf16 moves codes that sit near a rounding
    boundary, and re-rounding q*scale to bf16 is not what an integer kernel does. The codes are
    returned as *exact integers in bf16* by default (|q| <= 127 is exactly representable), so a
    tensor-core bf16 GEMM with fp32 output multiplies them exactly -- see int8_mm.
    qmax: 127 for INT8 (default); 7 for symmetric INT4 (15 levels, same exact-GEMM arithmetic)."""
    xf = x.float()
    if granularity == 'global':
        amax = xf.abs().amax()
    elif granularity == 'row_wise':
        amax = xf.abs().amax(dim=-1, keepdim=True)
    elif granularity == 'col_wise':
        amax = xf.abs().amax(dim=-2, keepdim=True)
    else:
        raise ValueError(f'Unsupported granularity: {granularity}')
    scale = amax.clamp(min=1e-5) / qmax
    q = (xf / scale).round().clamp(min=-qmax, max=qmax).to(code_dtype)
    return q, scale


def int8_mm(a, b):
    """Exact product of two integer-code matrices a [M, K] @ b [K, N] -> fp32 [M, N] (INT32-exact, like
    an INT8 GEMM kernel). Codes are integer-valued bf16 (or int8): every product is an exact integer and
    the fp32 accumulation is exact while partial sums stay below 2**24, which holds for real layers
    (typical |q| is O(1-10); the adversarial bound K*127**2 would need every code at +-127); beyond that
    the error is 2**-24 relative, far below the bf16 output rounding. A plain bf16 GEMM costs the
    same as the unquantized one and handles transposed views natively, whereas torch._int_mm needs a
    transposed-contiguous B to be fast, plus an int32 epilogue."""
    if a.dtype == torch.int8:
        a = a.bfloat16()
    if b.dtype == torch.int8:
        b = b.bfloat16()
    if a.is_cuda:
        return torch.mm(a, b, out_dtype=torch.float32)
    return torch.mm(a.float(), b.float())


@torch.compile(dynamic=True)
def int8_gemm_epilogue(acc, s1, s2, dtype):
    return (acc * s1 * s2).to(dtype)


@torch.compile(dynamic=True)
def scale_cast(acc, scale, dtype):
    """(acc * scale).to(dtype): the epilogue of the WALO forward-only INT8 path (one combined scale)."""
    return (acc * scale).to(dtype)


@torch.compile(dynamic=True)
def simulated_global_quant_with_scale(x, scale):
    return (x / scale).clamp(min=-127, max=127).round() * scale


@torch.compile(dynamic=True)
def jetfire_quantize_int8_(x, block_size=32):
    m, n = x.shape
    x = x.reshape(m // block_size, block_size, n // block_size, block_size)
    x = x.permute(0, 2, 1, 3).reshape(-1, block_size * block_size)  # (num_blocks, block_size * block_size)
    scales = x.abs().max(dim=-1, keepdim=True)[0].clamp_(min=1e-5).div(127)  # (num_blocks, 1)
    return (x / scales).clamp(min=-127, max=127).round().to(torch.int8), scales


@torch.compile(dynamic=True)
def jetfire_quantize_fp6_(x, block_size=32):
    m, n = x.shape
    x = x.reshape(m // block_size, block_size, n // block_size, block_size)
    x = x.permute(0, 2, 1, 3).reshape(-1, block_size * block_size)  # (num_blocks, block_size * block_size)
    scales = x.abs().max(dim=-1, keepdim=True)[0].clamp_(min=1e-5).div(28)  # (num_blocks, 1)
    return quantize_fp_codebook((x / scales).clamp(min=-28, max=28), scheme='fp6_e3m2fn', scale=1.), scales

def jetfire_quantize(x, transpose=False, simulate=False, block_size=32, prec='int8'):
    assert prec in ['int8', 'fp6'], f'Unsupported precision: {prec}'
    assert simulate, 'Jetfire quantization is only supported in simulation mode'
    assert not transpose, 'Transpose is not supported for Jetfire quantization'

    org_shape = x.shape
    x = x.reshape(-1, x.shape[-1])
    m, n = x.shape

    pad_n = pad_m = 0
    if m % block_size != 0 or n % block_size != 0:
        pad_n = block_size - n % block_size
        pad_m = block_size - m % block_size
        x = torch.nn.functional.pad(x, (0, pad_n, 0, pad_m))
        m, n = x.shape
    assert m % block_size == 0 and n % block_size == 0, f'Block size should be a multiple of the tensor size (m={m}, n={n}, block_size={block_size})'

    q, scales = jetfire_quantize_int8_(x, block_size) if prec == 'int8' else jetfire_quantize_fp6_(x, block_size)

    if simulate:
        q = q.to(x.dtype) * scales
        scales = None
    q = q.reshape(m // block_size, n // block_size, block_size, block_size).permute(0, 2, 1, 3).reshape(m, n)  # (m, n)

    if pad_m > 0 or pad_n > 0:
        q = q[:, :-pad_n] if pad_n > 0 else q
        q = q[:-pad_m] if pad_m > 0 else q

    q = q.reshape(org_shape).contiguous()
    if simulate:
        return q
    else:
        return q, scales


def simulated_quantize_fp8(x, norm_val=1., scale=None, dtype=torch.float8_e4m3fn):
    org_dtype = x.dtype
    if scale is None:
        scale = torch.norm(x, float('inf')) / torch.finfo(dtype).max * norm_val
    x = x / scale
    x = x.to(dtype)
    return x.to(org_dtype) * scale

def generate_fp_codebook(scheme='fp4_e2m1fn'):
    schemes = {
        'fp4_e3m0fn': (3, 0, 3),
        'fp4_e2m1fn': (2, 1, 1),
        'fp4_e1m2fn': (1, 2, 0),
        'fp6_e3m2fn': (3, 2, 3),
        'fp6_e2m3fn': (2, 3, 1),
    }
    n_e, n_m, bias = schemes.get(scheme, (None, None, None))
    assert n_e is not None, f'Invalid scheme: {scheme}'

    signs = torch.tensor([1.0, -1.0])
    exponents = torch.arange(0, 2 ** n_e)
    mantissas = torch.arange(0, 2 ** n_m)

    codebook = []
    for sign in signs:
        for e in exponents:
            if e == 0:
                E = 1 - bias
                for m in mantissas:
                    if m == 0:
                        value = 0.0
                    else:
                        significand = m / math.pow(2.0, n_m)
                        value = sign * math.pow(2.0, E) * significand
                    codebook.append(value)
            else:
                E = e - bias
                for m in mantissas:
                    significand = 1.0 + m / pow(2.0, n_m)
                    value = sign * math.pow(2.0, E) * significand
                    codebook.append(value)

    codebook = torch.tensor(sorted((codebook)))
    return codebook


def calculate_error(matrix_src, matrix_dst):
    return (torch.norm(matrix_src - matrix_dst) / torch.norm(matrix_src)).item()


# def reconstruct_matrix(mat, scale):
#     mat = mat.clone().to(torch.float32)
#     return mat * scale


fp_codebooks = {
    'fp4_e3m0fn': generate_fp_codebook('fp4_e3m0fn'),
    'fp4_e2m1fn': generate_fp_codebook('fp4_e2m1fn'),
    'fp4_e1m2fn': generate_fp_codebook('fp4_e1m2fn'),
    'fp6_e3m2fn': generate_fp_codebook('fp6_e3m2fn'),
    'fp6_e2m3fn': generate_fp_codebook('fp6_e2m3fn'),
}


def quantize_fp_codebook(x, scheme='fp4_e2m1fn', scale=None, gs_range=10, gs_step=1.1):
    codebook = fp_codebooks.get(scheme).to(device=x.device, dtype=x.dtype)

    if scale is None:
        scale = (torch.norm(x, float('inf')) / torch.norm(codebook, float('inf'))).item() * 0.75
    elif str(scale) == 'gs':
        cur_scale = (torch.norm(x, float('inf')) / torch.norm(codebook, float('inf'))).item()
        best_err = 1e9
        best_scale = cur_scale
        for i in range(gs_range):
            qx = quantize_fp_codebook(x, scheme=scheme, scale=cur_scale)
            error = calculate_error(x, qx)
            if error < best_err:
                best_err = error
                best_scale = cur_scale
            cur_scale /= gs_step
            del qx
        scale = best_scale

    scale = torch.tensor(scale, device=x.device) if not isinstance(scale, torch.Tensor) else scale

    # Nearest-codebook lookup in pure torch (replaces the removed
    # qllmt._CUDA.codebook_quantize kernel): bucketize against the midpoints
    # of the sorted codebook, computed in fp32 (all FP4/FP6 codebook values
    # are exactly representable in fp32 and bf16).
    codebook32 = codebook.float()
    boundaries = (codebook32[1:] + codebook32[:-1]) / 2
    idx = torch.bucketize((x / scale).float(), boundaries)
    qx = codebook32[idx].to(x.dtype)

    return qx * scale


_SIMULATED_INT8_ABSMAX_QUANT = {
    'global': simulated_global_int8_absmax_quant,
    'col_wise': simulated_col_wise_int8_absmax_quant,
    'row_wise': simulated_row_wise_int8_absmax_quant,
}


@torch.no_grad()
def quantize_simulate(x, mode, **kwargs):
    granularity = int8_absmax_granularity(mode)
    if mode == 'none':
        return x
    elif granularity is not None:
        # the INT8 absmax modes and their aliases, resolved through the one
        # vocabulary in INT8_ABSMAX_MODES (shared with the exact-GEMM path)
        return _SIMULATED_INT8_ABSMAX_QUANT[granularity](x)
    elif mode in ['int8_block32', 'block32']:
        kwargs = {'block_size': 32, 'simulate': True, **kwargs}
        return jetfire_quantize(x, **kwargs)
    elif mode in ['fp4_e3m0fn', 'fp4_e2m1fn', 'fp4_e1m2fn', 'fp6_e3m2fn', 'fp6_e2m3fn']:
        return quantize_fp_codebook(x, scheme=mode, **kwargs)
    elif mode in ['fp8_e4m3fnuz', 'fp8_e5m2fnuz']:
        dtype_dict = {
            'fp8_e4m3fnuz': torch.float8_e4m3fnuz,
            'fp8_e5m2fnuz': torch.float8_e5m2fnuz,
        }
        return simulated_quantize_fp8(x, dtype=dtype_dict.get(mode), **kwargs)
    else:
        raise ValueError(f'Unknown quantization mode: {mode}')
