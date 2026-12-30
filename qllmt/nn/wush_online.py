"""Online WUSH transforms for quantized training.

The transform math is ported from the WUSH release (v2, IST-DASLab/WUSH):
`get_wush_transform` computes, per block, the closed-form transform

    T = scaling * H @ diag(eigenvalues ** -1/4) @ U.t() @ L_w.t()

where L_w L_w.t() = gram_weight (Cholesky), and (eigenvalues, U) is the
eigendecomposition of L_w.t() @ gram_activation @ L_w. This recovers the
U and S of SVD(W'.t() @ X') without forming X', and is mathematically the
same map as the older SVD-based formulation but batched over all blocks
at once: no full (C, C) Cholesky, no sequential reverse-block loop.

Compared to the PTQ pipeline, the transform statistic here is the *raw*
diagonal block of the activation gram (X.t() @ X / n), not the GPTQ
conditional Hessian; that matches WUSH-v2's `WA` (joint weight-activation)
objective and is the right statistic for round-to-nearest online use.

The Hadamard factor H is the same matrix the Hadamard kernels apply
(hadamard.dense_hadamard), so full-dim blocks of any supported size work,
including the non-power-of-two Llama sizes (14336 = 512 x 28).

Online flow (see fwdwalo_fns.py):
  1. `activation_block_gram(x, block_size)` -> (C//B, B, B) per-block grams
  2. `wush_transform_calc_online(w, gram_a, block_size)` -> (T_x, T_w)
  3. `apply_transform(t, T)` per side -> transformed (wH, xH) to quantize

A single microbatch's block gram can be rank-deficient, so the online entry
point wraps the closed form in `get_wush_transform_robust`: re-dampen and
retry on decomposition failure. With `had_fallback=True` (kernel flag
`_had-fallback`) it additionally replaces individually ill-conditioned blocks
— or, if every retry fails, the whole layer — with a plain Hadamard (which is
what the transform decays to when the statistics are untrustworthy). By
default the fallback is OFF: a solve that still fails after the retries
raises, and no block is ever silently swapped.
"""

import contextlib
import logging
import os

import torch

from ..functional.hadamard import dense_hadamard, hadamard_factor


def _autocast_disabled(device):
    """The transform pipeline deliberately computes in fp32/fp64, but an
    ambient torch.autocast (e.g. train.py's amp_bf16) would recast einsum
    operands back to bf16 — feeding eigh/cholesky bf16 inputs and silently
    degrading (or erroring out of) every WUSH transform. Disable it locally."""
    device_type = torch.device(device).type
    if device_type in ('cuda', 'cpu'):
        return torch.autocast(device_type=device_type, enabled=False)
    return contextlib.nullcontext()

log = logging.getLogger(__name__)

# Extra finiteness checks / warnings on the transform pipeline. Off by
# default: each one is a GPU->CPU host sync, and this code runs per layer
# per forward for online (non-'_fixed') kernels.
_WUSH_DEBUG = os.environ.get('QLLMT_WUSH_DEBUG', '0') == '1'

_HADAMARD_CACHE = {}


def get_normalized_hadamard_transform(size, dtype=torch.float32, device=torch.device('cpu')):
    """(size, size) orthonormal Hadamard matrix -- the same matrix right_had applies, so the Hadamard
    factor of a WUSH transform exists for every size the Hadamard kernels support: powers of two and
    the Kronecker sizes 2^k * K (Llama-3 down_proj 14336 = 512 x 28, Llama-3.2-3B 3072 = 256 x 12),
    which a full-dim WUSH layer needs. See hadamard.dense_hadamard."""
    device = torch.device(device)
    key = (size, dtype, str(device))
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached
    hadamard = dense_hadamard(size, dtype=dtype, device=device)
    _HADAMARD_CACHE[key] = hadamard
    return hadamard


# ---------------------------------------------------------------------------
# Gram helpers (ported from WUSH/src/compute_gram.py)
# ---------------------------------------------------------------------------

def get_diag_block_gram(x, size=None, dtype=None, row_weight=None):
    """Blockwise gram = x.t() @ x.

    x: (..., m, d_in) -> (..., d_in // size, size, size)

    row_weight: optional (..., m) per-row weight applied to ONE side of the
    product (so a 0/1 token mask excludes rows exactly, with no m^2 factor).
    """
    dtype = x.dtype if dtype is None else dtype
    size = x.size(-1) if size is None or size <= 0 else size
    x = x.unflatten(dim=-1, sizes=(-1, size)).to(dtype=dtype)  # (..., m, d_in // d, d)
    if row_weight is None:
        return torch.einsum('...mgi,...mgj->...gij', x, x)  # (..., d_in // d, d, d)
    return torch.einsum('...mgi,...mgj->...gij', x * row_weight[..., None, None], x)


def activation_block_gram(X, block_size, token_mask=None):
    """Per-block activation gram from a (micro)batch of activations.

    X: (..., seq, C) -> (C // block_size, block_size, block_size), fp32,
    normalized by the number of contributing rows (a mean, not a sum — this
    keeps the statistic comparable across microbatch sizes).

    token_mask: optional (...,seq)/(n_rows,) mask (nonzero = real token). Rows
    of padding are excluded from the statistic by weighting, with no host
    sync (no boolean indexing). With left-padded batches the unmasked gram is
    dominated by repeated pad-token states.
    """
    gram, n = activation_block_gram_sum(X, block_size, token_mask=token_mask)
    return gram / n.clamp_min(1.0)


def activation_block_gram_sum(X, block_size, token_mask=None):
    """Unnormalized per-block gram (sum of x x^T over the contributing rows)
    and the number of contributing rows as an fp32 0-dim tensor -- the
    accumulable form used by the sequential calibration."""
    with _autocast_disabled(X.device):
        inp = X.flatten(end_dim=-2)  # (n_rows, C)
        if token_mask is None:
            n_rows = torch.tensor(float(inp.size(0)), dtype=torch.float32, device=inp.device)
            return get_diag_block_gram(inp, size=block_size, dtype=torch.float32), n_rows
        m = token_mask.reshape(-1).to(device=inp.device, dtype=torch.float32)
        if m.numel() != inp.size(0):
            raise ValueError(
                f'token_mask has {m.numel()} entries but the activations have '
                f'{inp.size(0)} rows')
        gram = get_diag_block_gram(inp, size=block_size, dtype=torch.float32, row_weight=m)
        return gram, m.sum()


# ---------------------------------------------------------------------------
# Block transforms (ported from WUSH/src/block_transform.py)
# ---------------------------------------------------------------------------

def apply_block_transform(x, transform, is_inverse_transpose=False,
                          high_dtype=None, round_dtype=None):
    """x @ transform.t() (blockwise), or x @ transform.inverse() when
    is_inverse_transpose=True.

    x: (..., m, d_in); transform: (..., d_in // d, d, d)
    """
    if transform is None:
        return x

    dtype = x.dtype
    high_dtype = dtype if high_dtype is None else high_dtype
    round_dtype = dtype if round_dtype is None else round_dtype
    size = transform.size(-1)
    x, transform = x.to(dtype=high_dtype), transform.to(dtype=high_dtype)
    if is_inverse_transpose:
        x_transformed = torch.linalg.solve_ex(
            transform,  # (..., d_in // d, d, d)
            x.unflatten(dim=-1, sizes=(-1, size)).transpose(-3, -2),  # (..., d_in // d, m, d)
            left=False,
            check_errors=True,
        ).result.transpose(-3, -2).flatten(start_dim=-2)  # (..., m, d_in)
    else:
        x_transformed = torch.einsum(
            '...gji,...mgi->...mgj',
            transform,  # (..., d_in // d, d, d)
            x.unflatten(dim=-1, sizes=(-1, size)),  # (..., m, d_in // d, d)
        ).flatten(start_dim=-2)  # (..., m, d_in)
    return x_transformed.to(dtype=round_dtype, memory_format=torch.contiguous_format).to(dtype=dtype)


def get_inversed_transposed_transform(transform, high_dtype=None, round_dtype=None):
    """transform.t().inverse(), batched. transform: (..., d, d)."""
    dtype = transform.dtype
    high_dtype = dtype if high_dtype is None else high_dtype
    round_dtype = dtype if round_dtype is None else round_dtype
    transform_t_inv = torch.linalg.inv_ex(
        transform.transpose(-2, -1).to(dtype=high_dtype), check_errors=True,
    ).inverse
    transform_t_inv = transform_t_inv.to(
        dtype=round_dtype, memory_format=torch.contiguous_format,
    ).to(dtype=dtype)
    if _WUSH_DEBUG:
        assert transform_t_inv.isfinite().all()
    return transform_t_inv


def get_wush_transform(gram_weight, gram_activation, preserve_norm='balanced',
                       use_hadamard=True, high_dtype=None, round_dtype=None):
    """The WUSH transform, batched over leading dims (ported verbatim from
    WUSH-v2's block_transform.get_wush_transform).

    gram_weight, gram_activation: (..., d, d)
    preserve_norm: 'balanced' | 'weight' | 'activation'
    use_hadamard: True -> WUSH, False -> WUS
    Returns transform: (..., d, d)
    """
    device = gram_weight.device
    dtype = gram_weight.dtype
    high_dtype = dtype if high_dtype is None else high_dtype
    round_dtype = dtype if round_dtype is None else round_dtype
    size = gram_weight.size(-1)

    gram_weight = gram_weight.to(dtype=high_dtype)
    gram_activation = gram_activation.to(dtype=high_dtype)
    # (..., d, d), lower triangular, cholesky_weight @ cholesky_weight.t() = gram_weight
    cholesky_weight = torch.linalg.cholesky_ex(gram_weight, upper=False, check_errors=True).L
    gram = torch.einsum(
        '...ai,...ab,...bj->...ij',
        cholesky_weight,
        gram_activation,
        cholesky_weight,
    )  # cholesky_weight.t() @ gram_activation @ cholesky_weight
    # eigh of W'.t() @ M_X @ W' = U @ S^2 @ U.t() recovers the U and S of
    # SVD(W'.t() @ X') without forming X'; sign/ordering differences of U only
    # permute/flip Hadamard columns, which keeps the transform optimal.
    eigenvalues, eigenvectors = torch.linalg.eigh(gram, UPLO='L')

    if preserve_norm == 'balanced':
        scaling = torch.ones((), dtype=high_dtype, device=device)
    elif preserve_norm == 'weight':
        scaling = ((eigenvalues ** .5).mean(dim=-1)
                   / gram_weight.diagonal(offset=0, dim1=-2, dim2=-1).mean(dim=-1)) ** .5
    elif preserve_norm == 'activation':
        scaling = (gram_activation.diagonal(offset=0, dim1=-2, dim2=-1).mean(dim=-1)
                   / (eigenvalues ** .5).mean(dim=-1)) ** .5
    else:
        raise NotImplementedError(f'Unsupported preserve_norm: {preserve_norm}')

    if use_hadamard:
        hadamard = get_normalized_hadamard_transform(size, dtype=high_dtype, device=device)
    else:
        hadamard = torch.eye(size, dtype=high_dtype, device=device)

    transform = torch.einsum(
        '...,...is,...s,...ks,...jk->...ij',
        scaling,
        hadamard,
        eigenvalues ** -.25,
        eigenvectors,
        cholesky_weight,
    )  # scaling * hadamard @ (eigenvalues ** -.25).diag() @ eigenvectors.t() @ cholesky_weight.t()

    transform = transform.to(dtype=round_dtype, memory_format=torch.contiguous_format).to(dtype=dtype)
    if _WUSH_DEBUG:
        assert transform.isfinite().all()
    return transform


def _dampen_gram_robust(gram, ratio):
    """gram + ratio * mean(diag(gram)) * I per block, except that a degenerate
    block (zero / non-finite diagonal) is dampened by the healthy blocks'
    scale instead of its own — a zero block would otherwise receive zero
    damping and stay singular forever.

    gram: (n_blocks, d, d)
    """
    diag_mean = gram.diagonal(offset=0, dim1=-2, dim2=-1).mean(dim=-1)  # (n_blocks,)
    healthy = diag_mean.isfinite() & (diag_mean > 0)
    # No host syncs here (this runs per layer per forward for online kernels):
    # the floor is the healthy blocks' mean, or 1.0 when none are healthy.
    n_healthy = healthy.sum()
    floor = torch.where(
        n_healthy > 0,
        torch.where(healthy, diag_mean, 0.0).sum() / n_healthy.clamp_min(1),
        torch.ones((), dtype=gram.dtype, device=gram.device),
    )
    diag_add = ratio * torch.where(healthy, diag_mean, floor)
    gram = torch.nan_to_num(gram, nan=0.0, posinf=0.0, neginf=0.0)
    gram.diagonal(offset=0, dim1=-2, dim2=-1).add_(diag_add[:, None])
    return gram


def get_wush_transform_robust(gram_weight, gram_activation, use_hadamard=True,
                              damp_ratio=1e-2, max_attempts=8,
                              cond_threshold=1e4, log_str='', had_fallback=False):
    """`get_wush_transform` hardened for online (single-microbatch) statistics.

    - On decomposition failure or non-finite output, multiply the damping of
      both grams by 4 and retry (up to max_attempts).
    - had_fallback=False (default): if every attempt fails (including
      non-finite results), raise. The solved transform is returned as is.
    - had_fallback=True (kernel flag `_had-fallback`): if every attempt fails,
      use a plain Hadamard for the whole layer; after a successful solve,
      replace any block whose transform has condition number > cond_threshold
      (or non-finite entries) with a Hadamard — T_w = inv(T_x).t() on the
      weight side would otherwise blow up on that block.

    gram_weight, gram_activation: (n_blocks, d, d), fp32.
    Returns transform: (n_blocks, d, d), fp32.
    """
    device = gram_weight.device
    size = gram_weight.size(-1)

    ratio = damp_ratio
    transform = None
    for attempt in range(max_attempts):
        try:
            transform = get_wush_transform(
                _dampen_gram_robust(gram_weight, ratio),
                _dampen_gram_robust(gram_activation, ratio),
                preserve_norm='balanced',
                use_hadamard=use_hadamard,
                high_dtype=torch.float32,
                round_dtype=torch.float32,
            )
            # A solve that "succeeds" with inf/NaN (an eigenvalue rounding to
            # <= 0 before the ** -.25) must re-dampen like a thrown failure;
            # otherwise the NaN would be pinned/saved for a `_fixed` kernel.
            # One host sync per solve — negligible next to the eigh itself.
            if not bool(transform.isfinite().all()):
                transform = None
                raise RuntimeError('non-finite WUSH transform')
            break
        except (RuntimeError, AssertionError):
            ratio *= 4
            log.warning(
                f'{log_str}: WUSH transform failed at attempt {attempt + 1}, '
                f'retrying with damp_ratio={ratio:.0e}',
            )
    if transform is None:
        if not had_fallback:
            raise RuntimeError(
                f'{log_str}: WUSH transform failed after {max_attempts} damping '
                f'attempts (final damp_ratio={ratio:.0e}). Use a `_had-fallback` '
                f'kernel to degrade to Hadamard instead of failing.')
        log.warning(f'{log_str}: all WUSH attempts failed; falling back to Hadamard.')
        hadamard = get_normalized_hadamard_transform(size, dtype=torch.float32, device=device)
        return hadamard.expand_as(gram_weight).contiguous()

    if not had_fallback:
        return transform  # finite by the check in the loop above

    hadamard = get_normalized_hadamard_transform(size, dtype=torch.float32, device=device)
    # Per-block conditioning check: a bad block poisons inv(T_x) for the
    # weight-side transform, so swap it for a Hadamard instead of crashing.
    # cond(T) via eigvalsh(T.t() @ T) — its eigenvalues are the squared
    # singular values of T, and batched eigvalsh is markedly cheaper than a
    # full SVD on this per-layer-per-forward path. Sanitize first: eigvalsh
    # raises on non-finite input, while the `finite` mask already condemns
    # those blocks.
    finite = transform.isfinite().all(dim=-1).all(dim=-1)
    # In place: `transform` is freshly allocated above, and any block this
    # zeroing touches is already condemned by `finite` and replaced below.
    transform.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    eigenvalues = torch.linalg.eigvalsh(transform.transpose(-2, -1) @ transform)  # ascending, (n_blocks, d)
    cond = (
        eigenvalues[..., -1].clamp_min(0.0)
        / eigenvalues[..., 0].clamp_min(torch.finfo(torch.float32).tiny)
    ).sqrt()
    bad = (~finite) | (~cond.isfinite()) | (cond > cond_threshold)
    if _WUSH_DEBUG:
        n_bad = int(bad.sum())  # host sync — debug only
        if n_bad:
            log.warning(
                f'{log_str}: replacing {n_bad}/{bad.numel()} ill-conditioned '
                f'WUSH blocks (cond > {cond_threshold:.0e}) with Hadamard.',
            )
    # Applied unconditionally (a no-op when no block is bad) so the hot path
    # never has to read `bad` back to the host.
    transform = torch.where(bad[..., None, None], hadamard, transform)
    return transform


# ---------------------------------------------------------------------------
# Online entry points used by fwdwalo_fns
# ---------------------------------------------------------------------------

@torch.no_grad()
def wush_transform_calc_online(W, gram_activation, block_size, log_str='',
                               use_hadamard=True, had_fallback=False):
    """Compute (T_x, T_w) for every block of a layer at once.

    W: (R, C) weight; gram_activation: (C // block_size, block_size,
    block_size) per-block activation gram (see activation_block_gram), or None
    for a weight-only transform (identity activation statistics — the 'wwush'
    kernels).

    Returns (T_x, T_w), both (C // block_size, block_size, block_size) fp32,
    with T_w = inv(T_x).t() so that (x @ T_x.t()) @ (w @ T_w.t()).t() == x @ w.t().
    """
    n_vectors = W.size(-1)
    if block_size is None or block_size <= 0:
        block_size = n_vectors
    if n_vectors % block_size != 0:
        raise ValueError(f'block_size {block_size} must divide in_features {n_vectors}')
    if use_hadamard and hadamard_factor(block_size) is None:
        # Validate up front: this is a configuration error, not something
        # damping retries can fix.
        raise ValueError(
            f'WUSH needs a Hadamard matrix of its block size and none exists for '
            f'{block_size} (in_features={n_vectors}): use a power-of-2 group size '
            f'(fwdwalo_WUSHG<G>_...) that divides in_features, or a full-dim size of '
            f'the form 2^k * K with a known factor K (qllmt.functional.hadamard.hadamard_factor)')

    with _autocast_disabled(W.device):
        gram_weight = get_diag_block_gram(W, size=block_size, dtype=torch.float32) / W.size(0)
        if gram_activation is None:
            gram_activation = torch.eye(
                block_size, dtype=torch.float32, device=W.device,
            ).expand_as(gram_weight)
        else:
            gram_activation = gram_activation.to(device=W.device, dtype=torch.float32)
            assert gram_activation.shape == gram_weight.shape, (
                f'gram_activation shape {tuple(gram_activation.shape)} does not match '
                f'weight blocks {tuple(gram_weight.shape)}'
            )

        T_x = get_wush_transform_robust(
            gram_weight, gram_activation, use_hadamard=use_hadamard, log_str=log_str,
            had_fallback=had_fallback,
        )
        T_w = get_inversed_transposed_transform(T_x, high_dtype=torch.float32,
                                                round_dtype=torch.float32)
        return T_x, T_w


# Deviation from the WUSH release: block transforms are applied with a bf16
# batched matmul (fp32 accumulation) instead of the reference fp32 einsum --
# 3.5-8x faster on the hot path (4-5 applies per layer per training step) at
# relative error 2.4e-3 vs fp64, barely above the 1.66e-3 floor of bf16-rounding
# the exact result and an order of magnitude under the quantization noise
# applied right after. QLLMT_WUSH_APPLY=tf32|fp32 restores the reference paths.
_APPLY_MODE = os.environ.get('QLLMT_WUSH_APPLY', 'bf16')
if _APPLY_MODE not in ('bf16', 'tf32', 'fp32'):
    raise ValueError(f'QLLMT_WUSH_APPLY must be bf16, tf32 or fp32, got {_APPLY_MODE!r}')


@torch.no_grad()
def apply_transform(t, T):
    """t @ T.t(), blockwise over the last dimension: t (..., C), T (C // d, d, d)
    fp32. bf16 operands go through a bf16 batched matmul (fp32 accumulation,
    see _APPLY_MODE); anything else, or QLLMT_WUSH_APPLY=fp32, uses the fp32
    einsum of the WUSH release (autocast-proof)."""
    if t.dtype != torch.bfloat16 or _APPLY_MODE == 'fp32':
        with _autocast_disabled(t.device):
            return apply_block_transform(t, T, high_dtype=torch.float32)
    lead, C = t.shape[:-1], t.shape[-1]
    g, d, _ = T.shape
    tb = t.reshape(-1, g, d).transpose(0, 1)  # (g, m, d), a view
    Tt = T.transpose(1, 2)                     # (g, d, d): out_g = t_g @ T_g.t()
    if _APPLY_MODE == 'bf16':
        out = torch.bmm(tb, Tt.to(torch.bfloat16))
    else:  # tf32: fp32 operands, tensor-core products with 10-bit mantissas, fp32 accumulation
        with _autocast_disabled(t.device):
            prev = torch.backends.cuda.matmul.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = True
            try:
                out = torch.bmm(tb.float(), Tt).to(torch.bfloat16)
            finally:
                torch.backends.cuda.matmul.allow_tf32 = prev
    return out.transpose(0, 1).reshape(*lead, C)


@torch.no_grad()
def invert_block_transform(t, T):
    """Undo `x -> x @ T.t()` given the *forward* partner's transform: for
    xH = x @ T_x.t() the inverse is xH @ T_w (and for wH = w @ T_w.t() it is
    wH @ T_x), because T_w = inv(T_x).t().

    t: (..., C); T: (C // d, d, d). Returns t @ T blockwise — i.e.
    apply_transform with T transposed, delegated so the two directions share
    one implementation (a dtype/contiguity fix cannot reach only one of them).
    """
    return apply_transform(t, T.transpose(-2, -1))
