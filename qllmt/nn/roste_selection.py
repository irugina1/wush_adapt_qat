"""RoSTE baseline: per-layer choice between a Hadamard rotation and none.

RoSTE (Wei et al., "RoSTE: An Efficient Quantization-Aware Supervised
Fine-Tuning Approach for Large Language Models", ICML 2025, arXiv 2502.09003)
fixes, before QAT, for every rotatable module whether it runs rotated (random
Hadamard) or unrotated. Its practical rule (Sec. 5, and the reference code
github.com/OptimAI-Lab/RoSTE, rotate_model_r234_quant_error.py +
rotate_model_r234_search_config.py):

  1. run the quantized model once with every rotation OFF and once with every
     rotation ON, over a calibration batch;
  2. at every module record  E = mean((Q(W R) - W R)^2) + mean((Q(X R) - X R)^2),
     the weight plus activation quantization error in the rotated basis, X
     being that module's input *in that run* (so downstream inputs already
     carry the upstream quantization of the same run);
  3. keep, per module, the configuration with the smaller E (ties: no rotation).

Mapping onto WALO: every WaloLinear applies its transform locally (x R and
W R on the contraction dim), so each linear is its own selectable module and
the two candidates are exactly the existing kernels H (or HG<N>) and I with
the same quantizer. Differences from the reference code, all forced by or
neutral under the WALO setup:
  - no global residual rotation (RoSTE's R1, always on there): WALO
    transforms are per linear, as for the H and TWIST arms;
  - no KV-cache quantization: WALO quantizes the linear layers only;
  - per-linear rather than per-rotation-group choices (the reference ties
    V/O, and Q/K, because its R2/R3 couple them; WALO transforms do not);
  - activation errors are averaged over real tokens only (the reference pads
    to 512 and averages over the padding too);
  - the quantizer is the run's own (e.g. symmetric group-wise INT3), not the
    reference's asymmetric per-token/per-channel one.
"""
import logging
import time
from typing import Callable, Dict, List, Sequence, Tuple

import torch

from ..distributed import all_reduce_sum_, broadcast_, is_main_process
from . import fwdwalo_fns
from .walo_calibration import _unsharded_weights
from .walo_context import current_token_mask
from .walo_linear import WaloLinear

log = logging.getLogger(__name__)

CANDIDATES = ('identity', 'hadamard')   # order matters only for the tie-break (first wins)
_ROW_CHUNK = 8192                       # rows per chunk of the activation-error reduction


def roste_modules(model: torch.nn.Module) -> List[Tuple[str, WaloLinear]]:
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, WaloLinear) and m.spec.selects_rotation]


def unselected_roste_modules(model: torch.nn.Module) -> List[Tuple[str, WaloLinear]]:
    return [(n, m) for n, m in roste_modules(model) if m.roste_choice is None]


def _dequantized(module: WaloLinear, t: torch.Tensor) -> torch.Tensor:
    """Q(t) as a tensor in t's scale, whatever the precision's return form."""
    q, scale = fwdwalo_fns._quantize(module, t)
    return q if scale is None else q.float() * scale


@torch.no_grad()
def _weight_error(module: WaloLinear) -> float:
    """mean((Q(W R) - W R)^2) under the module's active rotation."""
    spec = module.active_spec
    wR = fwdwalo_fns._transform(module.weight, spec, None)
    return float((_dequantized(module, wR).float() - wR.float()).pow(2).mean())


@torch.no_grad()
def _activation_error_sum(module: WaloLinear, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """(sum of (Q(x R) - x R)^2 over real-token rows, number of such elements)."""
    spec = module.active_spec
    x2d = x.reshape(-1, x.shape[-1])
    mask = current_token_mask()
    if mask is not None:
        if mask.numel() != x2d.shape[0]:
            raise ValueError(f'{module.name}: token mask has {mask.numel()} entries but this '
                             f'forward has {x2d.shape[0]} rows')
        x2d = x2d[mask.reshape(-1).bool()]
    total = torch.zeros((), dtype=torch.float64, device=x.device)
    if spec.weight_only:      # activations stay unquantized: no activation error
        return total, torch.tensor(float(x2d.numel()), dtype=torch.float64, device=x.device)
    for lo in range(0, x2d.shape[0], _ROW_CHUNK):
        xR = fwdwalo_fns._transform(x2d[lo:lo + _ROW_CHUNK], spec, None)
        total += (_dequantized(module, xR).float() - xR.float()).pow(2).sum(dtype=torch.float64)
    return total, torch.tensor(float(x2d.numel()), dtype=torch.float64, device=x.device)


@torch.no_grad()
def select_roste_rotations(model: torch.nn.Module, microbatches: Sequence[Dict],
                           forward: Callable[[Dict], object]) -> Dict[str, Dict[str, float]]:
    """Select every unselected ROSTE layer's rotation (see the module docstring).

    forward(microbatch) must run the model under the training autocast and the
    token-mask context (padding is excluded from the activation errors through
    it). Under torchrun each rank streams its own share of the calibration
    microbatches; the error sums are reduced across ranks, so every rank makes
    the same choice. Returns {layer: {'err_identity': E, 'err_hadamard': E, ...}}.
    """
    if not microbatches:
        raise ValueError('RoSTE selection needs at least one calibration microbatch')
    todo = unselected_roste_modules(model)
    if not todo:
        return {}
    t0 = time.time()

    stats: Dict[str, Dict[str, float]] = {name: {} for name, _ in todo}
    for choice in CANDIDATES:
        for _, m in todo:
            m.roste_choice = choice
        with _unsharded_weights(model, [m for _, m in todo]):
            w_err = {name: _weight_error(m) for name, m in todo}
        acc: Dict[str, List[torch.Tensor]] = {}

        def _hook(mod, args, name):
            s, n = _activation_error_sum(mod, args[0])
            if name in acc:
                acc[name][0] += s
                acc[name][1] += n
            else:
                acc[name] = [s, n]

        hooks = [m.register_forward_pre_hook(lambda mod, args, name=name: _hook(mod, args, name))
                 for name, m in todo]
        # full forwards: past the last decoder layer only the final norm and a
        # one-position LM head remain (train.py's calibration forward passes
        # logits_to_keep=1 and no labels), so there is nothing worth cutting
        try:
            for mb in microbatches:
                forward(mb)
        finally:
            for h in hooks:
                h.remove()
        missing = [name for name, _ in todo if name not in acc]
        if missing:
            raise RuntimeError(f'RoSTE selection never reached {len(missing)} layers, e.g. {missing[:3]}')
        # one packed all-reduce for every layer's (sum, count)
        packed = torch.stack([torch.stack(acc[name]) for name, _ in todo])
        device = packed.device
        all_reduce_sum_(packed)
        for (name, _), (s, n) in zip(todo, packed.tolist()):
            a_err = s / max(n, 1.0)
            stats[name][f'err_w_{choice}'] = w_err[name]
            stats[name][f'err_x_{choice}'] = a_err
            stats[name][f'err_{choice}'] = w_err[name] + a_err
        log.info(f'RoSTE selection: all-{choice} pass done, {time.time() - t0:.0f}s')

    use_had = torch.tensor(
        [stats[name]['err_hadamard'] < stats[name]['err_identity'] for name, _ in todo],
        dtype=torch.float32, device=device)
    # identical inputs on every rank, but fp reductions may differ in the last
    # bit across heterogeneous ranks: everyone takes rank 0's choices
    broadcast_(use_had)
    for (name, m), h in zip(todo, use_had.tolist()):
        m.roste_choice = 'hadamard' if h else 'identity'
        m._roste_errors = stats[name]
    n_had = int(sum(use_had.tolist()))
    log.info(f'RoSTE selection done: hadamard on {n_had}/{len(todo)} layers, identity on '
             f'{len(todo) - n_had}, {time.time() - t0:.0f}s')
    for name, m in todo:
        if not is_main_process():   # identical on every rank
            break
        st = stats[name]
        log.info(f'RoSTE {name}: {m.roste_choice:8s} E_I={st["err_identity"]:.4e} '
                 f'(w {st["err_w_identity"]:.3e}, x {st["err_x_identity"]:.3e})  '
                 f'E_H={st["err_hadamard"]:.4e} (w {st["err_w_hadamard"]:.3e}, x {st["err_x_hadamard"]:.3e})')
    return stats
