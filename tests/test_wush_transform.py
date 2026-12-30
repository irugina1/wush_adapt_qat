"""Unit tests for qllmt.nn.wush_online (CPU-friendly).

Covers the invariants from the WUSH release's block_transform._unit_test plus
the online robustness wrappers.
"""

import pytest
import torch

from qllmt.nn.wush_online import (
    _dampen_gram_robust,
    activation_block_gram,
    apply_block_transform,
    apply_transform,
    get_diag_block_gram,
    get_inversed_transposed_transform,
    get_normalized_hadamard_transform,
    get_wush_transform,
    get_wush_transform_robust,
    invert_block_transform,
    wush_transform_calc_online,
)

HIGH = torch.float64
D = 16          # block size
N_BLOCKS = 6
C = D * N_BLOCKS
D_OUT = 48
N_ROWS = 200


@pytest.fixture()
def data():
    torch.manual_seed(0)
    W = torch.randn(D_OUT, C, dtype=HIGH)
    # scaled columns emulate activation outliers
    X = torch.randn(N_ROWS, C, dtype=HIGH) * torch.linspace(0.1, 5.0, C, dtype=HIGH)
    return W, X


def _grams(W, X):
    gw = get_diag_block_gram(W, size=D, dtype=HIGH) / D_OUT
    ga = get_diag_block_gram(X, size=D, dtype=HIGH) / N_ROWS
    return gw, ga


def test_diag_block_gram_matches_direct(data):
    W, _ = data
    gram = get_diag_block_gram(W, size=D, dtype=HIGH)
    blocks = W.unflatten(-1, (-1, D)).transpose(-3, -2)  # (n_blocks, m, D)
    direct = blocks.transpose(-2, -1) @ blocks
    assert torch.allclose(gram, direct)


def test_dampen_gram_robust():
    # Test the production damping path (get_wush_transform_robust uses it).
    g = (torch.eye(4, dtype=HIGH) * torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=HIGH)).unsqueeze(0)
    damped = _dampen_gram_robust(g, ratio=0.1)
    assert torch.allclose(damped[0], g[0] + 0.1 * 2.5 * torch.eye(4, dtype=HIGH))
    assert torch.allclose(g[0].diagonal(), torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=HIGH)), \
        '_dampen_gram_robust must not mutate its input'

    # A degenerate (all-zero) block is dampened by the healthy blocks' scale,
    # not its own zero diagonal (which would leave it singular forever).
    g2 = torch.stack([g[0], torch.zeros(4, 4, dtype=HIGH)])
    damped2 = _dampen_gram_robust(g2, ratio=0.1)
    assert torch.allclose(damped2[1], 0.1 * 2.5 * torch.eye(4, dtype=HIGH))


def test_hadamard_matrix_orthonormal():
    h = get_normalized_hadamard_transform(D, dtype=HIGH)
    assert torch.allclose(h @ h.t(), torch.eye(D, dtype=HIGH), atol=1e-12)
    # non-power-of-two sizes with a known Kronecker factor (Llama-3 down_proj
    # 14336 = 512 x 28, Llama-3.2-3B 3072 = 256 x 12) are available too
    for n in (12, 24, 56):
        h = get_normalized_hadamard_transform(n, dtype=HIGH)
        assert torch.allclose(h @ h.t(), torch.eye(n, dtype=HIGH), atol=1e-12)
    with pytest.raises(ValueError, match='No Hadamard matrix of size 10'):
        get_normalized_hadamard_transform(10)


def test_matmul_preserved_and_invariants(data):
    W, X = data
    gw, ga = _grams(W, X)
    T = get_wush_transform(gw, ga, high_dtype=HIGH, round_dtype=HIGH)

    wt = apply_block_transform(W, T, is_inverse_transpose=True, high_dtype=HIGH, round_dtype=HIGH)
    xt = apply_block_transform(X, T, high_dtype=HIGH, round_dtype=HIGH)

    # the transform must not change the product
    y_ref = X @ W.t()
    y_tr = xt @ wt.t()
    assert (y_ref - y_tr).norm() / y_ref.norm() < 1e-10

    # transformed weight/activation grams are proportional
    gwt = get_diag_block_gram(wt, size=D, dtype=HIGH) / D_OUT
    gxt = get_diag_block_gram(xt, size=D, dtype=HIGH) / N_ROWS
    c = gwt.diagonal(dim1=-2, dim2=-1).sum(-1) / gxt.diagonal(dim1=-2, dim2=-1).sum(-1)
    assert (gwt - c[:, None, None] * gxt).norm() / gwt.norm() < 1e-8

    # marginal variances are equalized within each block
    for t in (wt, xt):
        v = t.pow(2).mean(0).unflatten(-1, (-1, D))
        assert torch.allclose(v, v.mean(-1, keepdim=True), atol=1e-8, rtol=1e-5)


def test_preserve_norm_modes(data):
    W, X = data
    gw, ga = _grams(W, X)
    for preserve_norm in ('balanced', 'weight', 'activation'):
        T = get_wush_transform(gw, ga, preserve_norm=preserve_norm,
                               high_dtype=HIGH, round_dtype=HIGH)
        assert T.isfinite().all()
    with pytest.raises(NotImplementedError):
        get_wush_transform(gw, ga, preserve_norm='bogus')


def test_wus_no_hadamard(data):
    W, X = data
    gw, ga = _grams(W, X)
    T_wush = get_wush_transform(gw, ga, use_hadamard=True, high_dtype=HIGH, round_dtype=HIGH)
    T_wus = get_wush_transform(gw, ga, use_hadamard=False, high_dtype=HIGH, round_dtype=HIGH)
    h = get_normalized_hadamard_transform(D, dtype=HIGH)
    assert torch.allclose(h @ T_wus, T_wush, atol=1e-10)


def test_inverse_transpose_transform(data):
    W, X = data
    gw, ga = _grams(W, X)
    T = get_wush_transform(gw, ga, high_dtype=HIGH, round_dtype=HIGH)
    T_it = get_inversed_transposed_transform(T, high_dtype=HIGH, round_dtype=HIGH)
    eye = torch.eye(D, dtype=HIGH).expand_as(T)
    assert torch.allclose(T.transpose(-2, -1) @ T_it, eye, atol=1e-8)
    # apply with is_inverse_transpose == apply the materialized T^-T
    w1 = apply_block_transform(W, T, is_inverse_transpose=True, high_dtype=HIGH, round_dtype=HIGH)
    w2 = apply_block_transform(W, T_it, high_dtype=HIGH, round_dtype=HIGH)
    assert torch.allclose(w1, w2, atol=1e-8)


def test_online_pipeline_bf16(data):
    W, X = data
    Wb, Xb = W.to(torch.bfloat16), X.to(torch.bfloat16)
    gram_a = activation_block_gram(Xb, D)
    assert gram_a.shape == (N_BLOCKS, D, D)
    assert gram_a.dtype == torch.float32

    T_x, T_w = wush_transform_calc_online(Wb, gram_a, D, log_str='test')
    assert T_x.dtype == T_w.dtype == torch.float32
    wH, xH = apply_transform(Wb, T_w), apply_transform(Xb, T_x)
    assert wH.dtype == Wb.dtype and xH.dtype == Xb.dtype

    y_ref = Xb.float() @ Wb.float().t()
    y_tr = xH.float() @ wH.float().t()
    assert (y_ref - y_tr).norm() / y_ref.norm() < 2e-2  # bf16 storage noise

    # inverse mapping used by the quantized-backward path
    x_rec = invert_block_transform(xH, T_w)
    w_rec = invert_block_transform(wH, T_x)
    assert (x_rec.float() - Xb.float()).norm() / Xb.float().norm() < 2e-2
    assert (w_rec.float() - Wb.float()).norm() / Wb.float().norm() < 2e-2


def test_wwush_identity_gram(data):
    W, _ = data
    T_x, T_w = wush_transform_calc_online(W.float(), None, D)
    assert T_x.isfinite().all() and T_w.isfinite().all()
    assert T_x.shape == (N_BLOCKS, D, D)


def test_full_dim_block():
    # full-dim WUSH needs a Hadamard of the full width (power of 2 or 2^k * K)
    torch.manual_seed(0)
    c = 64
    W = torch.randn(D_OUT, c)
    X = torch.randn(N_ROWS, c)
    gram_a = activation_block_gram(X, c)
    T_x, T_w = wush_transform_calc_online(W, gram_a, c)
    assert T_x.shape == (1, c, c)

    # a non-power-of-2 full dim with a known Hadamard factor (96 = 8 x 12) works ...
    T_x, T_w = wush_transform_calc_online(torch.randn(D_OUT, 96),
                                          activation_block_gram(torch.randn(N_ROWS, 96), 96), 96)
    assert T_x.shape == (1, 96, 96) and T_x.isfinite().all()
    assert torch.allclose(T_x[0] @ T_w[0].t(), torch.eye(96), atol=1e-3)
    # ... and one without fails fast with a clear message (no damping retries)
    with pytest.raises(ValueError, match='Hadamard'):
        wush_transform_calc_online(torch.randn(D_OUT, 10),
                                   activation_block_gram(torch.randn(N_ROWS, 10), 10), 10)


def test_robust_rank_deficient(data):
    W, _ = data
    x1 = torch.randn(1, C)  # rank-1 statistics
    gram_a = activation_block_gram(x1, D)
    T_x, T_w = wush_transform_calc_online(W.float(), gram_a, D, log_str='rank1')
    assert T_x.isfinite().all() and T_w.isfinite().all()


def test_robust_zero_gram(data):
    """An all-zero activation gram must not crash or return non-finite blocks;
    the absolute damping floor turns it into (a multiple of) the identity, so
    WUSH degrades to weight whitening + Hadamard."""
    W, _ = data
    gw = get_diag_block_gram(W.float(), size=D, dtype=torch.float32) / D_OUT
    ga = torch.zeros_like(gw)
    T = get_wush_transform_robust(gw, ga, log_str='zero')
    assert T.isfinite().all()
    T_wwush = get_wush_transform_robust(gw, torch.eye(D).expand_as(gw).contiguous())
    # same map up to per-block scale (identity gram is recovered up to the floor scale)
    for b in range(N_BLOCKS):
        scale = (T[b] / T_wwush[b]).median()
        assert torch.allclose(T[b], scale * T_wwush[b], atol=1e-3, rtol=1e-2)


def test_transform_immune_to_ambient_autocast(data):
    """train.py runs the model under torch.autocast(bf16); the transform
    pipeline must still compute in fp32 (autocast would recast the einsum
    operands to bf16 and feed eigh a bf16 matrix)."""
    W, X = data
    Wb, Xb = W.to(torch.bfloat16), X.to(torch.bfloat16)
    gram_ref = activation_block_gram(Xb, D)
    T_x_ref, T_w_ref = wush_transform_calc_online(Wb, gram_ref, D)
    with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
        gram_ac = activation_block_gram(Xb, D)
        T_x_ac, T_w_ac = wush_transform_calc_online(Wb, gram_ac, D)
        wH, xH = apply_transform(Wb, T_w_ac), apply_transform(Xb, T_x_ac)
        x_rec = invert_block_transform(xH, T_w_ac)
    assert gram_ac.dtype == torch.float32 and torch.equal(gram_ac, gram_ref)
    assert T_x_ac.dtype == torch.float32 and torch.equal(T_x_ac, T_x_ref)
    assert torch.equal(T_w_ac, T_w_ref)
    wH_ref, xH_ref = apply_transform(Wb, T_w_ref), apply_transform(Xb, T_x_ref)
    assert torch.equal(wH, wH_ref) and torch.equal(xH, xH_ref)
    assert torch.equal(x_rec, invert_block_transform(xH_ref, T_w_ref))


def test_robust_bad_block_replaced_only_with_fallback(data):
    W, X = data
    gw, ga = _grams(W, X)
    gw, ga = gw.float(), ga.float()
    ga[2] = 0.0  # one degenerate block; the rest are fine
    h = get_normalized_hadamard_transform(D, dtype=torch.float32)

    T_fb = get_wush_transform_robust(gw, ga, log_str='oneblock', had_fallback=True)
    assert T_fb.isfinite().all()
    # the healthy blocks stay genuine WUSH transforms (not Hadamard)
    assert not torch.allclose(T_fb[0], h, atol=1e-3)

    # default: no block is ever swapped for a Hadamard; the damping floor makes
    # the degenerate block solvable and the result is returned as computed
    T = get_wush_transform_robust(gw, ga, log_str='oneblock')
    assert T.isfinite().all()
    assert not torch.allclose(T[2], h, atol=1e-3)
    torch.testing.assert_close(T[0], T_fb[0])  # healthy blocks identical in both modes


def test_robust_all_attempts_failed_raises_unless_fallback(data):
    W, X = data
    gw, ga = _grams(W, X)
    gw, ga = gw.float(), ga.float()
    with pytest.raises(RuntimeError, match='_had-fallback'):
        get_wush_transform_robust(gw, ga, max_attempts=0, log_str='nofb')
    T = get_wush_transform_robust(gw, ga, max_attempts=0, log_str='fb', had_fallback=True)
    h = get_normalized_hadamard_transform(D, dtype=torch.float32)
    assert all(torch.equal(T[b], h) for b in range(N_BLOCKS))


def test_online_calc_threads_fallback_flag(data):
    W, _ = data
    gram_a = activation_block_gram(torch.randn(1, C), D)  # rank-1 statistics
    for had_fallback in (False, True):
        T_x, T_w = wush_transform_calc_online(W.float(), gram_a, D, log_str='rank1',
                                              had_fallback=had_fallback)
        assert T_x.isfinite().all() and T_w.isfinite().all()


def test_masked_gram_excludes_padding(data):
    W, X = data
    n_valid = N_ROWS // 3
    mask = torch.zeros(N_ROWS, dtype=torch.bool); mask[:n_valid] = True
    X_pad = X.clone(); X_pad[n_valid:] = 1e3  # "padding" rows with huge activations
    g_masked = activation_block_gram(X_pad, D, token_mask=mask)
    g_valid = activation_block_gram(X[:n_valid], D)
    torch.testing.assert_close(g_masked, g_valid)
    # (batch, seq) shaped mask works and is flattened row-major like the activations
    Xb = X_pad.view(4, N_ROWS // 4, C); mb = mask.view(4, N_ROWS // 4)
    torch.testing.assert_close(activation_block_gram(Xb, D, token_mask=mb), g_valid)
    with pytest.raises(ValueError, match='entries'):
        activation_block_gram(X, D, token_mask=mask[:-1])
    # an all-masked batch gives a zero gram, not NaN (the damping floor handles it downstream)
    assert torch.equal(activation_block_gram(X, D, token_mask=torch.zeros(N_ROWS, dtype=torch.bool)),
                       torch.zeros(N_BLOCKS, D, D))


def test_non_finite_solve_triggers_retry(data, monkeypatch):
    import qllmt.nn.wush_online as wo
    W, X = data
    gw, ga = _grams(W, X)
    real = wo.get_wush_transform
    calls = {'n': 0}
    def flaky(*args, **kwargs):
        calls['n'] += 1
        out = real(*args, **kwargs)
        return out * float('nan') if calls['n'] == 1 else out   # first attempt "succeeds" with NaN
    monkeypatch.setattr(wo, 'get_wush_transform', flaky)
    T = wo.get_wush_transform_robust(gw.float(), ga.float(), log_str='flaky')
    assert calls['n'] == 2 and T.isfinite().all()
    calls['n'] = 0
    monkeypatch.setattr(wo, 'get_wush_transform', lambda *a, **k: real(*a, **k) * float('nan'))
    with pytest.raises(RuntimeError, match='damping attempts'):
        wo.get_wush_transform_robust(gw.float(), ga.float(), max_attempts=3, log_str='always-nan')


def test_apply_transform_bf16_matches_fp32_reference():
    """The hot-path bf16 batched-matmul application of the block transforms
    must agree with the fp32 einsum of the WUSH release to bf16 precision (and
    go through the same code for the inverse direction)."""
    from qllmt.nn.wush_online import apply_transform, invert_block_transform
    torch.manual_seed(0)
    T = torch.randn(N_BLOCKS, D, D) / D ** .5 + torch.eye(D)
    x = torch.randn(5, 7, C, dtype=torch.bfloat16)
    got = apply_transform(x, T)
    ref = apply_block_transform(x.float(), T, high_dtype=torch.float32)
    assert got.dtype == torch.bfloat16 and got.shape == x.shape
    assert (got.float() - ref).norm() / ref.norm() < 1e-2
    # apply then invert with the partner transform recovers x to bf16 precision
    T_w = torch.linalg.inv(T).transpose(-2, -1)
    back = invert_block_transform(got, T_w)
    assert (back.float() - x.float()).norm() / x.float().norm() < 2e-2
