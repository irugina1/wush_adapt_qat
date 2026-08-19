"""Tests for the pure-torch FP4/FP6 codebook quantizer (the replacement of the
removed qllmt._CUDA.codebook_quantize kernel)."""

import pytest
import torch

from qllmt.functional.quantization import (
    fp_codebooks,
    generate_fp_codebook,
    jetfire_quantize,
    quantize_fp_codebook,
    quantize_simulate,
)

SCHEMES = ['fp4_e3m0fn', 'fp4_e2m1fn', 'fp4_e1m2fn', 'fp6_e3m2fn', 'fp6_e2m3fn']


@pytest.mark.parametrize('scheme', SCHEMES)
def test_codebook_structure(scheme):
    cb = generate_fp_codebook(scheme)
    bits = 4 if scheme.startswith('fp4') else 6
    assert cb.numel() == 2 ** bits
    assert torch.equal(cb, cb.sort().values), 'codebook must be sorted'
    assert torch.equal(cb, -cb.flip(0)), 'codebook must be symmetric'
    assert torch.equal(cb, fp_codebooks[scheme])


@pytest.mark.parametrize('scheme', SCHEMES)
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_codebook_values_are_fixed_points(scheme, dtype):
    """Quantizing the codebook values themselves (scale=1) must return them
    unchanged — every codebook entry is exactly representable."""
    cb = fp_codebooks[scheme].to(dtype)
    q = quantize_fp_codebook(cb, scheme=scheme, scale=1.0)
    assert torch.equal(q, cb)


@pytest.mark.parametrize('scheme', SCHEMES)
def test_codebook_matches_bruteforce_nearest(scheme):
    """The bucketize lookup must agree with brute-force nearest-neighbor."""
    torch.manual_seed(0)
    cb = fp_codebooks[scheme]
    x = torch.randn(512) * 3
    q = quantize_fp_codebook(x, scheme=scheme, scale=1.0)
    nearest = cb[(x[:, None] - cb[None, :]).abs().argmin(dim=1)]
    assert torch.equal(q, nearest)


def test_quantize_simulate_fp_modes_and_scale_search():
    torch.manual_seed(0)
    x = torch.randn(64, 64, dtype=torch.bfloat16)
    for mode in ('fp4_e2m1fn', 'fp6_e3m2fn'):
        q = quantize_simulate(x, mode)
        assert q.shape == x.shape and q.dtype == x.dtype and q.isfinite().all()
        # quantization error should be bounded for the default absmax scaling
        assert (q.float() - x.float()).norm() / x.float().norm() < 0.5
    # the 'gs' grid-search scale path is pure python over the same lookup
    q = quantize_fp_codebook(x, scheme='fp6_e3m2fn', scale='gs')
    assert q.isfinite().all()


def test_jetfire_fp6():
    torch.manual_seed(0)
    x = torch.randn(64, 96, dtype=torch.bfloat16)  # exercises block padding
    q = jetfire_quantize(x, simulate=True, block_size=32, prec='fp6')
    assert q.shape == x.shape and q.dtype == x.dtype and q.isfinite().all()
    assert (q.float() - x.float()).norm() / x.float().norm() < 0.5
