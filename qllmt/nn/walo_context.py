"""Per-forward context for WALO layers.

`token_mask(mask)` tells every WaloLinear which rows of the current forward
are real tokens (nonzero) vs padding, so WUSH calibration statistics exclude
pad positions. train.py wraps each microbatch forward in it; outside the
context (eval.py generate, unit tests) no mask is set and all rows count.
"""
import contextlib
from typing import Optional

import torch

_TOKEN_MASK: Optional[torch.Tensor] = None


@contextlib.contextmanager
def token_mask(mask: Optional[torch.Tensor]):
    """mask: (batch, seq) attention mask (1 = real token), or None."""
    global _TOKEN_MASK
    previous = _TOKEN_MASK
    _TOKEN_MASK = mask
    try:
        yield
    finally:
        _TOKEN_MASK = previous


def current_token_mask() -> Optional[torch.Tensor]:
    return _TOKEN_MASK
