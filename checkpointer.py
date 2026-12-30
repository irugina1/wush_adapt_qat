"""Checkpoint helpers for quantization-wrapped models.

Only two things live here:
  - find_hadamard_config: walk wrapper attributes to locate the quant config
    that wrap_model() stamped onto the model.
  - wrap_from_pretrained: re-wrap a vanilla HF checkpoint using the
    hadamard_config.json saved next to it (written by train.py's HF
    checkpointing), restoring the WUSH transform sidecar with strict
    validation.
"""

import logging

from qllmt.nn import wrap_model
from qllmt.nn.walo_sidecar import (
    hadamard_config_path,
    load_and_restore_sidecar,
    load_hadamard_config,
)

log = logging.getLogger(__name__)


def find_hadamard_config(model):
    config = getattr(model, "hadamard_config", None)
    if config is not None:
        return config
    if hasattr(model, "module"):
        return find_hadamard_config(model.module)
    if hasattr(model, "model"):
        return find_hadamard_config(model.model)
    return None


def wrap_from_pretrained(model, path):
    hadamard_config = load_hadamard_config(path)

    if hadamard_config is None:
        print(f'No hadamard config found at {hadamard_config_path(path)}')
        return model

    # The checkpoint records the transform-apply numerics it was trained
    # under (see walo_sidecar.save_hadamard_config); warn when the current
    # environment evaluates under different numerics.
    saved_apply = hadamard_config.pop('wush_apply', None)
    if saved_apply is not None:
        from qllmt.nn.wush_online import _APPLY_MODE
        if saved_apply != _APPLY_MODE:
            print(f'WARNING: checkpoint was trained with QLLMT_WUSH_APPLY={saved_apply} '
                  f'but this process applies transforms with {_APPLY_MODE}.')

    print(f'Wrapping model with config: {hadamard_config}')
    wrap_model(model, config=hadamard_config)

    load_and_restore_sidecar(model, path)

    return model
