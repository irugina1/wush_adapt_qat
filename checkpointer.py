"""Checkpoint helpers for quantization-wrapped models.

Only two things live here:
  - find_hadamard_config: walk wrapper attributes to locate the quant config
    that wrap_model() stamped onto the model.
  - wrap_from_pretrained: re-wrap a vanilla HF checkpoint using the
    hadamard_config.json saved next to it (written by train.py's HF
    checkpointing).
"""

import json
import logging
import os

from qllmt.nn import wrap_model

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
    hadamard_config = None
    hadamard_config_path = os.path.join(path, 'hadamard_config.json')
    if os.path.exists(hadamard_config_path):
        with open(hadamard_config_path, 'r') as f:
            hadamard_config = json.load(f)

    if hadamard_config is None:
        print(f'No hadamard config found at {hadamard_config_path}')
        return model

    print(f'Wrapping model with config: {hadamard_config}')
    wrap_model(model, config=hadamard_config)

    return model
