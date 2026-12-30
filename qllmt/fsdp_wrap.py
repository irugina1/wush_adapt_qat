"""FSDP wrap for HF causal LMs (train.py uses this when WORLD_SIZE > 1)."""

import functools
import re
from typing import Any, Dict, Optional, Set

import torch
import torch.nn as nn
from torch.distributed.fsdp import (
    BackwardPrefetch,
    CPUOffload,
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    ShardingStrategy,
)
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    CheckpointImpl,
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

try:  # FSDP1 internal; see reshard_fsdp_root_after_forward
    from torch.distributed.fsdp._runtime_utils import _reshard as _fsdp_reshard
except ImportError:  # pragma: no cover - torch version drift
    _fsdp_reshard = None


_FSDP_LEAD_PREFIX = '_fsdp_wrapped_module.'
_INNER_WRAPPER_RE = re.compile(r'\.(?:_fsdp_wrapped_module|_checkpoint_wrapped_module)')


def canonicalize_fsdp_key(name: str) -> str:
    """Strip FSDP / activation-checkpoint wrapper segments to match HF naming."""
    if name.startswith(_FSDP_LEAD_PREFIX):
        name = name[len(_FSDP_LEAD_PREFIX):]
    return _INNER_WRAPPER_RE.sub('', name)


_SHARDING_STRATEGY_BY_NAME = {
    'full_shard': ShardingStrategy.FULL_SHARD,
    'shard_grad_op': ShardingStrategy.SHARD_GRAD_OP,
    'no_shard': ShardingStrategy.NO_SHARD,
    'hybrid_shard': ShardingStrategy.HYBRID_SHARD,
    '_hybrid_shard_zero2': ShardingStrategy._HYBRID_SHARD_ZERO2,
}


def _resolve_sharding_strategy(name: str) -> ShardingStrategy:
    key = str(name).lower()
    if key not in _SHARDING_STRATEGY_BY_NAME:
        raise ValueError(
            f'Unsupported FSDP sharding_strategy {name!r}; '
            f'expected one of {sorted(_SHARDING_STRATEGY_BY_NAME)}'
        )
    return _SHARDING_STRATEGY_BY_NAME[key]


# FSDP1 reshards SHARD_GRAD_OP / _HYBRID_SHARD_ZERO2 units only in the
# post-backward; a module that never runs backward (inference_only below)
# would keep every layer unsharded on every rank after its first forward, so
# those strategies map to their post-forward-resharding counterparts.
_INFERENCE_SHARDING_STRATEGY = {
    'shard_grad_op': 'full_shard',
    '_hybrid_shard_zero2': 'hybrid_shard',
}


def _resolve_mixed_precision(spec, model_dtype: torch.dtype) -> Optional[MixedPrecision]:
    """Map the composer-style 'mixed_precision' name to an FSDP policy.

    FULL    (default) no FSDP-level casting: params, grad reduction and buffers
            all keep the dtypes they already have (bf16 model -> bf16 comms).
    PURE    params and grad reduction in model_dtype; buffers fp32.
    DEFAULT params in model_dtype, grad reduction in fp32 (2x grad traffic,
            more accurate accumulation across ranks); buffers fp32.

    PURE/DEFAULT pin buffers to fp32 because FSDP casts buffers with a plain
    .to() that bypasses WaloLinear._apply, and T_x/T_w must stay fp32
    (T_w == inv(T_x).t() only holds to bf16 error after a downcast)."""
    key = 'FULL' if spec is None else str(spec).upper()
    if key == 'FULL':
        return None
    if key not in ('PURE', 'DEFAULT'):
        raise ValueError(
            f'Unsupported mixed_precision spec: {spec!r}; expected FULL, PURE or DEFAULT')
    if model_dtype not in (torch.bfloat16, torch.float16):
        return None
    return MixedPrecision(
        param_dtype=model_dtype,
        reduce_dtype=model_dtype if key == 'PURE' else torch.float32,
        buffer_dtype=torch.float32,
    )


def _discover_transformer_layer_classes(model: nn.Module) -> Set[type]:
    """Find the HF decoder block class via `model.model.layers[0]`, falling
    back to a class-name walk seeded from the `_no_split_modules` names HF
    models declare for exactly this purpose (they survive wrappers like PEFT,
    where `model.model` is not the backbone)."""
    classes: Set[type] = set()
    inner = getattr(model, 'model', None)
    layers = getattr(inner, 'layers', None) if inner is not None else None
    if layers is not None and len(layers) > 0:
        classes.add(type(layers[0]))
        return classes

    target_names = set()
    for module in model.modules():
        no_split = getattr(module, '_no_split_modules', None)
        if no_split:
            target_names.update(no_split)
    for module in model.modules():
        if module.__class__.__name__ in target_names:
            classes.add(module.__class__)
    if not classes:
        raise RuntimeError(
            'Could not auto-discover the transformer decoder layer class for FSDP wrapping '
            '(no `model.model.layers`, no `_no_split_modules` match). '
            'Add the class to qllmt.fsdp_wrap._discover_transformer_layer_classes.'
        )
    return classes


def wrap_model_with_fsdp(
    model: nn.Module,
    fsdp_config: Dict[str, Any],
    local_rank: int,
    model_dtype: torch.dtype,
    inference_only: bool = False,
) -> FSDP:
    """Wrap a (walo-wrapped) HF causal LM with FSDP per fsdp_config.
    See _SHARDING_STRATEGY_BY_NAME / _resolve_mixed_precision for value sets.

    inference_only: for modules that only ever run no-grad forwards (the QAD
    teacher): activation checkpointing is dropped (there is no backward to
    save memory for) and the sharding strategy is remapped per
    _INFERENCE_SHARDING_STRATEGY. The root unit still needs
    reshard_fsdp_root_after_forward after each forward."""
    strategy_name = str(fsdp_config.get('sharding_strategy', 'full_shard')).lower()
    if inference_only:
        fsdp_config = dict(fsdp_config)
        fsdp_config['activation_checkpointing'] = False
        strategy_name = _INFERENCE_SHARDING_STRATEGY.get(strategy_name, strategy_name)
    sharding_strategy = _resolve_sharding_strategy(strategy_name)
    mixed_precision = _resolve_mixed_precision(
        fsdp_config.get('mixed_precision', 'FULL'),
        model_dtype=model_dtype,
    )
    transformer_layer_classes = _discover_transformer_layer_classes(model)
    auto_wrap_policy = functools.partial(
        transformer_auto_wrap_policy,
        transformer_layer_cls=transformer_layer_classes,
    )

    fsdp_kwargs = dict(
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision,
        auto_wrap_policy=auto_wrap_policy,
        device_id=local_rank,
        forward_prefetch=bool(fsdp_config.get('forward_prefetch', True)),
        backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
        limit_all_gathers=bool(fsdp_config.get('limit_all_gathers', True)),
        use_orig_params=True,
        # Without this, per-rank nondeterminism in from_pretrained / T_x/T_w
        # init silently desyncs ranks and FSDP doesn't detect it.
        sync_module_states=True,
    )
    if fsdp_config.get('activation_cpu_offload', False):
        fsdp_kwargs['cpu_offload'] = CPUOffload(offload_params=True)

    fsdp_model = FSDP(model, **fsdp_kwargs)

    if fsdp_config.get('activation_checkpointing', False):
        non_reentrant = not bool(fsdp_config.get('activation_checkpointing_reentrant', False))
        wrapper_fn = functools.partial(
            checkpoint_wrapper,
            checkpoint_impl=(
                CheckpointImpl.NO_REENTRANT if non_reentrant else CheckpointImpl.REENTRANT
            ),
        )
        def check_fn(submodule: nn.Module) -> bool:
            return type(submodule) in transformer_layer_classes
        apply_activation_checkpointing(
            fsdp_model,
            checkpoint_wrapper_fn=wrapper_fn,
            check_fn=check_fn,
        )

    return fsdp_model


_warned_no_reshard = False


def reshard_fsdp_root_after_forward(fsdp_model: FSDP) -> None:
    """Free the root FSDP unit's unsharded parameters after a no-grad forward.

    FSDP1 deliberately keeps the *root* unit (everything the auto-wrap policy
    did not wrap: embeddings, lm_head, final norm) unsharded after forward so
    the backward can reuse it, and only frees it in the post-backward final
    callback. A module that only ever runs forward under no_grad (the QAD
    teacher) never triggers that callback, so its root would stay unsharded on
    every rank for the rest of the run (~2 GB/rank for an 8B untied vocab).
    This mirrors torch's own `_catch_all_reshard` for the root handle only.
    Non-root units are resharded in the post-forward already (for the
    resharding strategies; see _INFERENCE_SHARDING_STRATEGY above)."""
    handle = getattr(fsdp_model, '_handle', None)
    if handle is None or not getattr(handle, 'uses_sharded_strategy', True):
        return
    try:
        if _fsdp_reshard is None:
            raise AttributeError('_runtime_utils._reshard not found')
        flat_param = handle.flat_param
        already_resharded = (
            flat_param.data_ptr() == flat_param._local_shard.data_ptr()
            and not handle._skipped_use_sharded_views
        )
        if already_resharded:
            return
        _fsdp_reshard(fsdp_model, handle, True)
    except AttributeError as exc:
        # Every name this touches is an FSDP1 private; on torch drift degrade
        # to the documented warn-once path (extra memory, not correctness).
        global _warned_no_reshard
        if not _warned_no_reshard:
            import warnings
            warnings.warn(
                f'FSDP1 internals unavailable ({exc}); the teacher root unit '
                'will stay unsharded after forward (extra memory, not a '
                'correctness issue).')
            _warned_no_reshard = True
