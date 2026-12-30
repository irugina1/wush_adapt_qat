"""The save/load lifecycle of WaloLinear's calibrated T_x/T_w transforms.

The transforms are non-persistent fp32 buffers (deliberately excluded from
state_dict), so checkpoints carry them in a sidecar file next to the HF
weights. Every consumer (train.py's checkpoint/resume paths, eval loading,
checkpointer.wrap_from_pretrained) goes through this module so the layer
membership test, the payload schema, and the filename exist exactly once.
"""

import json
import logging
import os
from typing import Callable, Dict, Optional

import torch

from .walo_linear import WaloLinear

log = logging.getLogger(__name__)

SIDECAR_FILENAME = 'walo_transforms.pt'
HADAMARD_CONFIG_FILENAME = 'hadamard_config.json'

Transforms = Dict[str, Dict[str, torch.Tensor]]


def sidecar_path(directory) -> str:
    return os.path.join(str(directory), SIDECAR_FILENAME)


def hadamard_config_path(directory) -> str:
    return os.path.join(str(directory), HADAMARD_CONFIG_FILENAME)


def save_hadamard_config(directory, config: dict) -> None:
    """Write the quant config next to an HF checkpoint. For WALO kernels the
    resolved transform-apply numerics (QLLMT_WUSH_APPLY: bf16|tf32|fp32) are
    recorded as 'wush_apply' -- an env var alone leaves a run's numerics
    unreconstructable from its artifacts (two checkpoints trained under
    different apply modes would otherwise be byte-identical)."""
    config = dict(config)
    if str(config.get('kernel', '')).startswith('fwdwalo'):
        from .wush_online import _APPLY_MODE
        config['wush_apply'] = _APPLY_MODE
    with open(hadamard_config_path(directory), 'w') as f:
        json.dump(config, f)


def load_hadamard_config(directory) -> Optional[dict]:
    """The saved quant config, or None when the file doesn't exist."""
    path = hadamard_config_path(directory)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def collect_transforms(module: torch.nn.Module,
                       key_fn: Optional[Callable[[str], str]] = None) -> Transforms:
    """Calibrated transforms as {layer_name: {'T_x': cpu, 'T_w': cpu}}; RoSTE
    layers instead store {'use_hadamard': bool tensor, 'err_*': float tensors}.
    key_fn maps module names to checkpoint keys (e.g. to strip wrapper prefixes)."""
    transforms: Transforms = {}
    for name, mod in module.named_modules():
        if isinstance(mod, WaloLinear) and mod.spec.selects_rotation:
            # RoSTE: the selected rotation (+ the errors it was chosen from)
            if mod.roste_choice is not None:
                entry = {'use_hadamard': torch.tensor(mod.roste_choice == 'hadamard')}
                for k, v in (mod._roste_errors or {}).items():
                    entry[k] = torch.tensor(float(v))
                transforms[key_fn(name) if key_fn else name] = entry
        elif isinstance(mod, WaloLinear) and mod.spec.is_flatquant:
            # FlatQuant: {'fq_s', 'fq_A1', ...} (see qllmt/nn/flatquant.py FQ_KEYS)
            if mod.fq_loaded:
                transforms[key_fn(name) if key_fn else name] = {
                    f'fq_{k}': getattr(mod, f'fq_{k}').detach().cpu()
                    for k in ('s', 'A1', 'A2', 'A1i', 'A2i', 'wclip', 'aclip')}
        elif isinstance(mod, WaloLinear) and mod.T_x is not None and mod.T_w is not None:
            entry = {
                'T_x': mod.T_x.detach().cpu(),
                'T_w': mod.T_w.detach().cpu(),
            }
            if mod.spec.clip and mod.clip_loaded:
                entry['fq_wclip'] = mod.fq_wclip.detach().cpu()
                entry['fq_aclip'] = mod.fq_aclip.detach().cpu()
            transforms[key_fn(name) if key_fn else name] = entry
    return transforms


def validate_sidecar_coverage(module: torch.nn.Module,
                              transforms: Optional[Transforms],
                              source: str) -> None:
    """Fail loudly when the fixed-transform layers and the sidecar don't line
    up: a fixed-WUSH layer left without its calibrated transforms silently
    recalibrates from the next batch — in a different basis than the one the
    checkpoint's weights were trained in.

    Only '_fixed' WUSH/WWUSH kernels cache T_x/T_w and therefore expect a
    sidecar; hadamard/identity/online-WUSH checkpoints legitimately have none
    (transforms=None passes when the model has no fixed layers). `source`
    names the sidecar in error messages."""
    fixed_layer_names = {
        name for name, mod in module.named_modules()
        if isinstance(mod, WaloLinear) and mod.spec.needs_sidecar
    }
    if transforms is None:
        if fixed_layer_names:
            raise FileNotFoundError(
                f'Model has {len(fixed_layer_names)} fixed-transform WaloLinear layers but no '
                f'sidecar was found at {source}.',
            )
        return
    missing_in_ckpt = fixed_layer_names - set(transforms)
    if missing_in_ckpt:
        raise ValueError(
            f'{source} is missing transforms for '
            f'{len(missing_in_ckpt)} fixed-transform WaloLinear layers in the model '
            f'(first few: {sorted(missing_in_ckpt)[:5]}).',
        )
    extra_in_ckpt = set(transforms) - fixed_layer_names
    if extra_in_ckpt:
        raise ValueError(
            f'{source} contains transforms for '
            f'{len(extra_in_ckpt)} names that are not fixed-transform WaloLinear layers '
            f'in the model (first few: {sorted(extra_in_ckpt)[:5]}).',
        )


def restore_transforms(module: torch.nn.Module, transforms: Transforms) -> int:
    """Install collected transforms onto matching WaloLinear layers (moved to
    each layer's device; WaloLinear keeps them fp32 through dtype casts).
    Returns the number of layers restored; unknown names are warned about."""
    if not transforms:
        return 0
    named = dict(module.named_modules())
    restored = 0
    for name, bufs in transforms.items():
        mod = named.get(name)
        if isinstance(mod, WaloLinear) and mod.spec.selects_rotation:
            if 'use_hadamard' not in bufs:
                raise ValueError(f'{name}: ROSTE layer but the checkpoint entry has no '
                                 f'use_hadamard (keys {sorted(bufs)})')
            mod.roste_choice = 'hadamard' if bool(bufs['use_hadamard']) else 'identity'
            mod._roste_errors = {k: float(v) for k, v in bufs.items() if k.startswith('err_')}
            restored += 1
        elif isinstance(mod, WaloLinear) and mod.spec.is_flatquant:
            if 'fq_s' not in bufs:
                raise ValueError(f'{name}: FLATQUANT layer but the entry has no FlatQuant '
                                 f'tensors (keys {sorted(bufs)})')
            mod.set_flatquant({k[3:]: v for k, v in bufs.items() if k.startswith('fq_')})
            restored += 1
        elif isinstance(mod, WaloLinear):
            if 'T_x' not in bufs:
                raise ValueError(f'{name}: checkpoint entry has no T_x/T_w (keys {sorted(bufs)}); '
                                 f'was it saved from a different kernel ({mod.spec})?')
            gs = mod.spec.block_size(mod.in_features)
            expected = (mod.in_features // gs, gs, gs)
            for key in ('T_x', 'T_w'):
                t = bufs[key]
                if tuple(t.shape) != expected or t.dtype != torch.float32:
                    # apply_block_transform takes the block size from the
                    # tensor, so a mismatched group size would otherwise be
                    # applied silently under a config that says otherwise.
                    raise ValueError(
                        f'{name}: checkpoint {key} has shape {tuple(t.shape)} dtype {t.dtype}, '
                        f'but kernel {mod.spec} expects {expected} fp32 '
                        f'(in_features={mod.in_features}, group_size={gs})')
            mod.T_x = bufs['T_x'].to(device=mod.weight.device)
            mod.T_w = bufs['T_w'].to(device=mod.weight.device)
            if mod.spec.clip:
                if 'fq_wclip' not in bufs:
                    raise ValueError(f'{name}: _clip kernel but the entry has no clip ratios '
                                     f'(keys {sorted(bufs)})')
                mod.set_clip(bufs['fq_wclip'], bufs['fq_aclip'])
            restored += 1
        else:
            log.warning(f'No WaloLinear named {name!r} to restore WUSH transforms into.')
    log.info(f'Restored WUSH transforms for {restored} layers.')
    return restored


def save_sidecar(directory, transforms: Transforms) -> Optional[str]:
    """Write pre-collected transforms next to an HF checkpoint (no-op when
    nothing is calibrated)."""
    if not transforms:
        return None
    path = sidecar_path(directory)
    torch.save(transforms, path)
    log.info(f'Saved WUSH transforms for {len(transforms)} layers to {path}')
    return path


def load_sidecar(directory) -> Optional[Transforms]:
    """The sidecar's contents, or None when the file doesn't exist."""
    path = sidecar_path(directory)
    if not os.path.exists(path):
        return None
    return torch.load(path, map_location='cpu')


def load_and_restore_sidecar(module: torch.nn.Module, directory) -> int:
    """The one entry point checkpoint consumers should use: load the sidecar,
    validate its coverage against the module's fixed-transform layers (see
    validate_sidecar_coverage — skipping this is exactly the silent
    wrong-basis failure it prevents), and install the transforms. Returns the
    number of layers restored."""
    transforms = load_sidecar(directory)
    validate_sidecar_coverage(module, transforms, sidecar_path(directory))
    return restore_transforms(module, transforms or {})


def restore_sidecar_for_init(module: torch.nn.Module, directory) -> int:
    """Sidecar handling when an HF directory is used as a *starting point*
    (train.py load_path), where the checkpoint's kernel may differ from the
    live one. Strict validation only makes sense when the checkpoint itself
    was trained with a transform-caching kernel (its hadamard_config.json
    says so): then its basis must be restored exactly. Otherwise there is no
    trained basis to protect — fixed layers calibrate on the first training
    microbatch, and a stray sidecar is ignored with a warning.

    (checkpointer.wrap_from_pretrained — the eval path — re-wraps with the
    *saved* config, so it keeps using the strict load_and_restore_sidecar.)"""
    from .walo_linear import parse_kernel_name

    saved_config = load_hadamard_config(directory)
    kernel = saved_config.get('kernel') if saved_config else None
    ckpt_caches = bool(kernel) and str(kernel).startswith('fwdwalo') \
        and parse_kernel_name(kernel).needs_sidecar
    live_fixed = any(isinstance(m, WaloLinear) and m.spec.needs_sidecar
                     for m in module.modules())

    transforms = load_sidecar(directory)
    if ckpt_caches and live_fixed:
        validate_sidecar_coverage(module, transforms, sidecar_path(directory))
        return restore_transforms(module, transforms or {})
    if transforms:
        log.warning(
            f'Ignoring {sidecar_path(directory)}: checkpoint kernel {kernel!r} / live model '
            f'fixed-transform layers={live_fixed}; transforms are only restored when both '
            f'cache them.')
    elif live_fixed:
        log.info(
            f'No calibrated transforms in {directory} (checkpoint kernel {kernel!r}); '
            f'fixed-transform layers will calibrate on the first training microbatch.')
    return 0
