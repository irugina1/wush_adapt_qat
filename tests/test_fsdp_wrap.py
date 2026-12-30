import pytest
import torch

from qllmt.fsdp_wrap import _resolve_mixed_precision, _resolve_sharding_strategy, canonicalize_fsdp_key


def test_full_means_no_fsdp_casting():
    assert _resolve_mixed_precision('FULL', torch.bfloat16) is None
    assert _resolve_mixed_precision(None, torch.bfloat16) is None
    assert _resolve_mixed_precision('full', torch.bfloat16) is None


def test_pure_and_default_keep_buffers_fp32():
    pure = _resolve_mixed_precision('PURE', torch.bfloat16)
    assert (pure.param_dtype, pure.reduce_dtype, pure.buffer_dtype) == (
        torch.bfloat16, torch.bfloat16, torch.float32)
    default = _resolve_mixed_precision('DEFAULT', torch.bfloat16)
    assert (default.param_dtype, default.reduce_dtype, default.buffer_dtype) == (
        torch.bfloat16, torch.float32, torch.float32)


def test_fp32_model_gets_no_policy():
    assert _resolve_mixed_precision('PURE', torch.float32) is None


def test_unknown_names_rejected():
    with pytest.raises(ValueError):
        _resolve_mixed_precision('BF16', torch.bfloat16)
    with pytest.raises(ValueError):
        _resolve_sharding_strategy('zero3')


def test_canonicalize_fsdp_key():
    assert canonicalize_fsdp_key(
        '_fsdp_wrapped_module.model.layers.0._fsdp_wrapped_module._checkpoint_wrapped_module.mlp.up_proj.weight'
    ) == 'model.layers.0.mlp.up_proj.weight'
