import torch

from ..distributed import all_reduce_sum_, broadcast_pair_
from ..functional.hadamard import right_had
from ..functional.quantization import int8_mm, scale_cast
from . import flatquant
from .walo_helpers import INT_GROUP_PRECISION_RE
from .wush_online import (
    activation_block_gram_sum,
    apply_transform,
    invert_block_transform,
    wush_transform_calc_online,
)
from .walo_context import current_token_mask


def _get_wush_transforms(x2d, w, module):
    """(T_x, T_w) for the wush/wwush transformations, honoring the module's
    fixed-transform cache (kernel suffix `_fixed`)."""
    spec = module.spec
    group_size = spec.block_size(x2d.shape[-1])
    if module.T_x is None or module.T_w is None:
        # Rank sync is required so training uses identical transforms across
        # ranks, but eval forwards must not issue collectives: ranks may run
        # different numbers of eval batches, and a per-layer collective the
        # other ranks never join hangs NCCL. (Gated on module.training, NOT
        # torch.is_grad_enabled(): autograd runs Function.forward under an
        # internal no-grad, so grad mode reads False even during training.)
        sync_ranks = module.training
        gram_a = None
        if spec.transformation == 'wush':
            mask = current_token_mask()
            if mask is not None and mask.numel() != x2d.shape[0]:
                raise ValueError(
                    f'{module.name}: token mask has {mask.numel()} entries but this '
                    f'forward has {x2d.shape[0]} rows; the mask set via '
                    f'qllmt.nn.walo_context.token_mask must be the (batch, seq) '
                    f'attention mask of the current forward')
            # Accumulable (sum, count) form. Under torchrun each rank holds
            # its own microbatch slice with its own number of real tokens, so
            # both are summed across ranks — in ONE packed collective, since
            # this runs per layer per microbatch for online kernels — and the
            # normalization below is the exact global masked mean (a mean of
            # rank means would bias when token counts differ).
            gram_a, n_valid = activation_block_gram_sum(x2d, group_size, token_mask=mask)
            if sync_ranks:
                packed = torch.cat([gram_a.reshape(-1), n_valid.reshape(1)])
                all_reduce_sum_(packed)
                gram_a, n_valid = packed[:-1].view_as(gram_a), packed[-1]
            gram_a = gram_a / n_valid.clamp_min(1.0)
        # Without `_had-fallback` a failed solve raises; the reduced gram is
        # identical on every rank, so all ranks raise together rather than
        # leaving the others parked in the broadcast below.
        T_x, T_w = wush_transform_calc_online(
            w, gram_a, group_size, log_str=module.name, had_fallback=spec.had_fallback)
        if sync_ranks:
            # The reduced gram is identical across ranks, but cholesky/eigh and
            # the damping-retry/cond-fallback paths are not guaranteed
            # bit-reproducible on heterogeneous GPUs or library versions;
            # everyone takes rank 0's basis.
            T_x, T_w = broadcast_pair_(T_x, T_w)
        # Calibrate (freeze) only from a *training* forward: an eval-first
        # pass would otherwise pin transforms computed from an eval batch
        # (and, under FSDP, do so via collectives in a rank-asymmetric loop).
        # Until then, eval forwards of a '_fixed' kernel use per-forward
        # transforms and nothing is cached (see also _quantized_weight, which
        # only engages its cache once T_x is pinned).
        if spec.fixed and module.training:
            module.T_x = T_x
            module.T_w = T_w
    else:
        T_x, T_w = module.T_x, module.T_w
    return T_x, T_w


class _FlatSide:
    """FlatQuant transform handle for one GEMM side ('x' or 'w'), passed
    where WUSH passes T_x/T_w."""
    __slots__ = ('module', 'side')

    def __init__(self, module, side):
        self.module, self.side = module, side


def _flat_transforms(module):
    if not module.fq_loaded:
        raise RuntimeError(
            f'{module.name}: FLATQUANT layer has no transform. Pass '
            f'quant_config.flatquant_path=<flatquant_calibrate.py output> (train.py) or load a '
            f'checkpoint with its walo_transforms.pt sidecar.')
    return _FlatSide(module, 'x'), _FlatSide(module, 'w')


def _transform(t, spec, T):
    """Apply the kernel's block transform to the last dim of `t` (T is the
    side-specific transform for wush/wwush/flatquant, ignored otherwise)."""
    if spec.is_flatquant:
        return (flatquant.transform_x if T.side == 'x' else flatquant.transform_w)(T.module, t)
    if spec.transformation == 'hadamard':
        return right_had(t, spec.group_size)
    if spec.is_wush:
        return apply_transform(t, T)
    if spec.transformation == 'identity':
        return t
    raise ValueError(f'Unsupported transformation: {spec.transformation}')


def _untransform(t, spec, T):
    """Inverse of _transform, given the *other* side's transform (for
    xH = x @ T_x.t() the inverse is xH @ T_w and vice versa, since
    T_w = inv(T_x).t()). Hadamard is its own inverse-transpose. FlatQuant
    takes the side handle and applies that side's transpose: the gradient
    w.r.t. x (resp. W) from the gradient w.r.t. its transformed operand."""
    if spec.is_flatquant:
        return (flatquant.untransform_x if T.side == 'x' else flatquant.untransform_w)(T.module, t)
    if spec.transformation == 'hadamard':
        return right_had(t, spec.group_size, transpose=True)
    if spec.is_wush:
        return invert_block_transform(t, T)
    return t  # identity


def _flat_quantize(module, t, side):
    """Group-wise INT quantize-dequantize with FlatQuant's clipping ratios."""
    if module.spec.clip and not module.clip_loaded:
        raise RuntimeError(
            f'{module.name}: _clip kernel has no clip ratios. Pass quant_config.flatquant_path='
            f'<flatquant_calibrate.py --fixed_transforms output> or load a checkpoint with its sidecar.')
    m = INT_GROUP_PRECISION_RE.fullmatch(module.spec.precision)
    bits, group_size = int(m.group(1)), int(m.group(2))
    clip = module.fq_wclip if side == 'w' else module.fq_aclip
    return flatquant.clipped_int_group_quant(t, group_size, 2 ** (bits - 1) - 1, clip), None


def _quantize(module, t):
    """Quantize one (already transformed) operand -> (q, scale).

    INT8: q holds the integer codes (exact integers stored in bf16) and scale
    the fp32 tensor-wise scale, so the matmul can run on the codes and apply
    the scale once in fp32 -- the arithmetic of an INT8 GEMM kernel (see
    quantization.int8_mm). The fp4 formats are quantize-dequantize: q is the
    dequantized bf16 tensor and scale is None.
    """
    out = module.quantize_fn(t)
    return out if isinstance(out, tuple) else (out, None)


def _scaled_matmul(a, b, *scales):
    """a @ b for quantized operands. With INT8 codes on either side (a non-None
    scale) the product is accumulated in fp32 -- exact for code x code -- and
    the scale(s) are applied once in fp32 before the cast to a.dtype; without
    codes (fp4 formats, which are dequantized already) it is the plain bf16 GEMM.
    """
    scales = [s for s in scales if s is not None]
    if not scales:
        return torch.matmul(a, b)
    scale = scales[0] if len(scales) == 1 else scales[0] * scales[1]
    return scale_cast(int8_mm(a, b), scale, a.dtype)


def _quantized_weight(module, w, T_w):
    """Transform + quantize the weight side -> (q, scale), see _quantize.

    For input-independent weight transforms (hadamard/identity, or fixed
    wush/wwush) an eval-mode forward — _run_eval, or once per decode step
    under generate — recomputes the identical result every call, so it is
    cached on the module keyed by the weight's version counter. Gated on
    module.training, NOT torch.is_grad_enabled(): autograd runs
    Function.forward under an internal no-grad, so grad mode reads False even
    during training. WaloLinear.train()/._apply() evict the cache.
    """
    spec = module.active_spec
    # Static only when the transform pair is pinned: hadamard/identity always,
    # fixed wush/wwush only once calibrated (an uncalibrated '_fixed' layer in
    # eval recomputes T per forward, and a version-keyed qwH from an older T_w
    # would be paired with a fresh T_x).
    weight_static = (
        spec.transformation in ('hadamard', 'identity')
        or (spec.caches_transforms and module.T_x is not None)
        or (spec.is_flatquant and module.fq_loaded)
    )
    quant = (lambda t: _flat_quantize(module, t, 'w')) if spec.uses_clip \
        else (lambda t: _quantize(module, t))
    if weight_static and module._qwH_cache_enabled and not module.training:
        cached = module._frozen_qwH_cache
        if cached is not None and cached[0] == w._version:
            return cached[1]
        qwH = quant(_transform(w, spec, T_w))
        module._frozen_qwH_cache = (w._version, qwH)
        return qwH
    return quant(_transform(w, spec, T_w))


def _fwdwalo_forward(ctx, x, w, module):
    """Forward: transform -> quantize -> matmul.

    For backward, saves the quantized *transformed* tensors (qxH, qwH) — the
    inverse transform commutes with the backward matmuls (it acts on the
    dimension the matmuls don't contract), so it is applied to the small
    matmul results in backward instead of materializing full-size inverse-
    transformed copies here.
    """
    assert (x.dtype == w.dtype == torch.bfloat16), \
        f'Only bfloat16 inputs are supported for now. x.dtype={x.dtype}, w.dtype={w.dtype}'
    spec = module.active_spec

    x_shape = x.shape
    output_shape = list(x_shape[:-1]) + [w.shape[0]]
    x2d = x.reshape(-1, x_shape[-1])
    ctx._x_shape = x_shape
    ctx._spec = spec

    T_x = T_w = None
    if spec.is_wush:
        T_x, T_w = _get_wush_transforms(x2d, w, module)
    elif spec.is_flatquant:
        T_x, T_w = _flat_transforms(module)

    qwH, s_w = _quantized_weight(module, w, T_w)
    xH = _transform(x2d, spec, T_x)
    if spec.weight_only:
        qxH, s_x = xH, None
    elif spec.uses_clip:
        qxH, s_x = _flat_quantize(module, xH, 'x')
    else:
        qxH, s_x = _quantize(module, xH)

    ctx.save_for_backward(qxH, qwH, s_x, s_w)
    ctx._T_x, ctx._T_w = T_x, T_w

    return _scaled_matmul(qxH, qwH.mT, s_x, s_w).view(*output_shape)


def _fwdwalo_backward(ctx, ey):
    assert ey.dtype == torch.bfloat16, \
        f'Only bfloat16 inputs are supported for now. ey.dtype={ey.dtype}'
    qxH, qwH, s_x, s_w = ctx.saved_tensors
    ey2d = ey.reshape(-1, ey.shape[-1])
    ex = gw = None

    # ex = ey @ q~w with q~w = invert(qwH, T_x); the inverse acts on the input
    # dimension, which the ey-matmul doesn't touch, so apply it afterwards
    # (same for gw with T_w).
    spec = ctx._spec
    if ctx.needs_input_grad[0]:
        ex = _untransform(_scaled_matmul(ey2d, qwH, s_w), spec, ctx._T_x).view(*ctx._x_shape)
    if ctx.needs_input_grad[1]:
        gw = _untransform(_scaled_matmul(ey2d.mT, qxH, s_x), spec, ctx._T_w)

    return ex, gw, None


class FwdWaloFn(torch.autograd.Function):
    """Quantized forward; backward is what autograd would produce for the
    quantized forward under a straight-through estimator of the quantizer —
    the matmuls reuse the quantized matrices with the transformation inverted:

    forward:  y = q(x @ T_x.t()) @ q(w @ T_w.t()).t()
    backward: ex = ey @ q~w,  gw = ey.t() @ q~x

    With INT8 the forward multiplies the integer codes exactly (fp32
    accumulation, one fp32 scale epilogue -- the same arithmetic as the HALO
    simulated kernels), and the backward products with the codes are likewise
    accumulated in fp32 with the scale applied once.
    """

    @staticmethod
    def forward(ctx, x, w, module):
        return _fwdwalo_forward(ctx, x, w, module)

    @staticmethod
    def backward(ctx, ey):
        return _fwdwalo_backward(ctx, ey)
