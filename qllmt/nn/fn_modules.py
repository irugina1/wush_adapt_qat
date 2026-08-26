import torch
from qllmt.functional.quantization import quantize_simulate, int8_absmax_granularity, int8_absmax_quantize, int8_mm, int8_gemm_epilogue
from qllmt.functional.hadamard import left_had, right_had

def _apply_had(x, side, transpose=False):
    if side == 'left':
        return left_had(x, transpose=transpose)
    elif side == 'right':
        return right_had(x, transpose=transpose)
    elif side == 'both':
        return right_had(left_had(x, transpose=transpose), transpose=transpose)
    else:
        assert side == 'none', f"Unsupported hadamard side: {side}"
        return x


def _cancel_matmul_hads(out, arg1_mode, arg2_mode, arg1_transposed=False, arg2_transposed=False):
    # apply left transposed hadamard if needed
    left_had_needed = (not arg1_transposed and arg1_mode in ['left', 'both']) or (
            arg1_transposed and arg1_mode in ['right', 'both'])
    out = left_had(out, transpose=True) if left_had_needed else out

    # apply right transposed hadamard if needed
    right_had_needed = (not arg2_transposed and arg2_mode in ['right', 'both']) or (
            arg2_transposed and arg2_mode in ['left', 'both'])
    out = right_had(out, transpose=True) if right_had_needed else out

    # throw an error if a hadamard is stuck in between the two operands
    arg1_mid_had = (not arg1_transposed and arg1_mode in ['right', 'both']) or (
            arg1_transposed and arg1_mode in ['left', 'both'])
    arg2_mid_had = (not arg2_transposed and arg2_mode in ['left', 'both']) or (
            arg2_transposed and arg2_mode in ['right', 'both'])
    assert arg1_mid_had == arg2_mid_had, 'Hadamards are stuck in between the two operands!'

    # return the clean output
    return out


def _int8_gemm_scales_separable(scale1, scale2, transpose_mat1, transpose_mat2):
    """The scales can be applied after an integer GEMM only if mat1's scale is constant along the
    contraction dim (per output row or global) and mat2's is too (per output column or global)."""
    s1 = scale1.mT if (transpose_mat1 and scale1.dim() == 2) else scale1
    s2 = scale2.mT if (transpose_mat2 and scale2.dim() == 2) else scale2
    ok1 = s1.dim() == 0 or s1.shape[-1] == 1
    ok2 = s2.dim() == 0 or s2.shape[-2] == 1
    return ok1 and ok2, s1, s2


def _matmul_hq_simulate(mat1, mat2, transpose_mat1, transpose_mat2, had_mat1_mode, had_mat2_mode, quant_mat1_mode,
                        quant_mat2_mode):
    # apply necessary hadamard transforms
    had_mat1 = _apply_had(mat1, had_mat1_mode)
    had_mat2 = _apply_had(mat2, had_mat2_mode)

    gran1 = int8_absmax_granularity(quant_mat1_mode)
    gran2 = int8_absmax_granularity(quant_mat2_mode)
    if gran1 is not None and gran2 is not None:
        # Both operands INT8 (HALO's setting): quantize in fp32, multiply the integer codes exactly
        # (exact products, fp32 accumulation == INT32 for real layers) and apply the two scales once in
        # fp32 -- the arithmetic of an INT8 GEMM kernel. The bf16 fake-quant path below differs by bf16
        # rounding of x/scale before rounding and of q*scale before the GEMM.
        q1, s1 = int8_absmax_quantize(had_mat1, gran1)
        q2, s2 = int8_absmax_quantize(had_mat2, gran2)
        separable, s1, s2 = _int8_gemm_scales_separable(s1, s2, transpose_mat1, transpose_mat2)
        if separable:
            acc = int8_mm(q1.mT if transpose_mat1 else q1, q2.mT if transpose_mat2 else q2)
            had_out = int8_gemm_epilogue(acc, s1, s2, had_mat1.dtype)
            return _cancel_matmul_hads(
                had_out,
                arg1_mode=had_mat1_mode,
                arg2_mode=had_mat2_mode,
                arg1_transposed=transpose_mat1,
                arg2_transposed=transpose_mat2
            )

    # apply simulated (quantize-dequantize) quantization
    q_had_mat1 = quantize_simulate(had_mat1, quant_mat1_mode)
    q_had_mat2 = quantize_simulate(had_mat2, quant_mat2_mode)

    # compute hadamarded output
    had_out = torch.mm(
        q_had_mat1.mT if transpose_mat1 else q_had_mat1,
        q_had_mat2.mT if transpose_mat2 else q_had_mat2
    )

    # finalize output by cancelling the hadamards
    out = _cancel_matmul_hads(
        had_out,
        arg1_mode=had_mat1_mode,
        arg2_mode=had_mat2_mode,
        arg1_transposed=transpose_mat1,
        arg2_transposed=transpose_mat2
    )

    return out


class SimulatedTwistFormerFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, w, hq_config):
        ctx.hq_config = hq_config
        ctx.save_for_backward(x, w)

        simulate = hq_config.get('simulate', True)
        assert simulate, 'Only simulated quantization is supported for now.'

        return _matmul_hq_simulate(
            mat1=x,
            mat2=w,
            transpose_mat1=False,
            transpose_mat2=True,
            had_mat1_mode=hq_config['fwd']['had_x'],
            had_mat2_mode=hq_config['fwd']['had_w'],
            quant_mat1_mode=hq_config['fwd']['quant_x'],
            quant_mat2_mode=hq_config['fwd']['quant_w']
        )

    @staticmethod
    def backward(ctx, e):
        hq_config = ctx.hq_config
        x, w = ctx.saved_tensors

        grad_input = grad_weight = None

        if ctx.needs_input_grad[0]:
            grad_input = _matmul_hq_simulate(
                mat1=e,
                mat2=w,
                transpose_mat1=False,
                transpose_mat2=False,
                had_mat1_mode=hq_config['bwd1']['had_e'],
                had_mat2_mode=hq_config['bwd1']['had_w'],
                quant_mat1_mode=hq_config['bwd1']['quant_e'],
                quant_mat2_mode=hq_config['bwd1']['quant_w']
            )

        if ctx.needs_input_grad[1]:
            grad_weight = _matmul_hq_simulate(
                mat1=e,
                mat2=x,
                transpose_mat1=True,
                transpose_mat2=False,
                had_mat1_mode=hq_config['bwd2']['had_e'],
                had_mat2_mode=hq_config['bwd2']['had_x'],
                quant_mat1_mode=hq_config['bwd2']['quant_e'],
                quant_mat2_mode=hq_config['bwd2']['quant_x']
            )

        return grad_input, grad_weight, None


class LinearFn(torch.autograd.Function):
    """
    Y=XWt
    Ex=EyW
    Gw=ExtX
    """

    @staticmethod
    def forward(ctx, x, w, hq_config):
        assert x.dtype == w.dtype == torch.bfloat16, f'Only bfloat16 inputs are supported for now. x.dtype={x.dtype}, w.dtype={w.dtype}'
        ctx.save_for_backward(x, w)
        return x @ w.t()

    @staticmethod
    def backward(ctx, ey):
        assert ey.dtype == torch.bfloat16, f'Only bfloat16 inputs are supported for now. ey.dtype={ey.dtype}'
        x, w = ctx.saved_tensors
        ex = gw = None
        if ctx.needs_input_grad[0]:
            ex = ey @ w
        if ctx.needs_input_grad[1]:
            gw = ey.t() @ x
        return ex, gw, None
