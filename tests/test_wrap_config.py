"""The 'simulated' kernel's config merge: a partially specified fwd/bwd1/bwd2
block keeps that block's remaining defaults, and unknown block keys fail at
wrap time instead of as a KeyError inside the kernel's first forward."""
import pytest

from qllmt.nn.wrapping_utils import _SIMULATED_DEFAULT_GRID, _merge_simulated_grid


def test_partial_block_keeps_defaults():
    merged = _merge_simulated_grid({'kernel': 'simulated', 'fwd': {'quant_x': 'int8_absmax_global'}})
    assert merged['fwd'] == {'had_x': 'none', 'had_w': 'none',
                             'quant_x': 'int8_absmax_global', 'quant_w': 'none'}
    assert merged['bwd1'] == _SIMULATED_DEFAULT_GRID['bwd1']
    assert merged['simulate'] is True
    assert merged['kernel'] == 'simulated'


def test_full_block_passthrough():
    fwd = {'had_x': 'had_left', 'had_w': 'had_right', 'quant_x': 'global', 'quant_w': 'global'}
    assert _merge_simulated_grid({'fwd': fwd})['fwd'] == fwd


def test_unknown_block_key_fails_at_wrap_time():
    with pytest.raises(ValueError, match='quant_config.fwd'):
        _merge_simulated_grid({'fwd': {'quant_xx': 'global'}})


def test_defaults_not_mutated():
    before = {k: dict(v) if isinstance(v, dict) else v for k, v in _SIMULATED_DEFAULT_GRID.items()}
    _merge_simulated_grid({'fwd': {'quant_x': 'global'}})
    assert _SIMULATED_DEFAULT_GRID == before
