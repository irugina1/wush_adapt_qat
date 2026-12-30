"""Sequential calibration of `_fixed` WUSH transforms before training.

The WUSH PTQ pipeline calibrates block by block on the inputs produced by the
already-quantized preceding blocks ("true-sequential"); this module does the
same for online training, over a configurable number of training sequences:

  1. One passthrough forward (every WALO layer runs as a plain bf16 linear)
     discovers the *groups*: WaloLinears that receive the very same input
     tensor (Llama: q/k/v, gate/up) form one group; groups are ordered by call
     order. No model-specific names are needed.
  2. For each group in order, the group's layers ACCUMULATE the block gram
     X^T X of their input (padding excluded through the token mask) while the
     calibration microbatches stream through the model; already-pinned layers
     run QUANTIZED with their transforms, not-yet-reached layers run as plain
     linears. Each forward is cut short right after the group.
  3. T_x/T_w are computed from the accumulated gram and the current weights,
     pinned on the modules, and the next group follows.

Weight-only (`wwush`) layers need no activations and are pinned up front.
After the pass every `_fixed` WUSH layer is calibrated, so step 1 of training
sees the final transforms everywhere (the sidecar/resume logic is unchanged).

Traversal (QLLMT_CALIB_CACHED): the default 'prefix' mode re-runs the model
from the embedding for every group and cuts the forward short right after it,
so a group at depth d costs d blocks and the pass is quadratic in depth (~3 h
for Qwen3-4B at 2048 sequences of 18432 tokens on 8 B200s). 'cached' mode
computes the hidden state entering each block once and advances it block by
block, so a group re-runs only its own block: ~5 block-forwards per block
instead of a whole prefix per group, ~15x less compute for the same
statistics. It needs the block boundaries (a ModuleList owning every layer)
and a `ctx` factory to rebuild the autocast/token-mask context per block call,
and falls back to 'prefix' when either is unavailable or the model is already
FSDP-wrapped. Default stays 'prefix' until a campaign's WUSH arms have all
been calibrated one way (mixing the two inside one comparison would put an
asterisk on it); the paths agree to fp summation order, see
tests/test_walo_calibration.py.

Multi-GPU: train.py runs this BEFORE the FSDP wrap, on a full bf16 replica of
the model per rank (data-parallel calibration): each rank streams its share of
the calibration sequences, the grams are sum-reduced at pin time and every
rank takes rank 0's basis. Plain modules allow the early exit below, so a
group's forward stops right after the group. Calibrating an already
FSDP-wrapped model still works (no early exit, weights summoned per unit) but
is ~10x slower; it is kept for the resume path.
"""
import logging
import os
import time
from contextlib import ExitStack, nullcontext
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..distributed import all_reduce_sum_, broadcast_pair_, is_distributed
from .walo_linear import WaloLinear
from .wush_online import wush_transform_calc_online

log = logging.getLogger(__name__)


class _StopForward(Exception):
    """Raised from a forward hook to end a calibration forward early."""


def is_fsdp_wrapped(model: torch.nn.Module) -> bool:
    """True if any submodule is an FSDP unit (the calibration then must not
    cut forwards short and must summon weights before reading them)."""
    try:
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    except ImportError:  # pragma: no cover
        return False
    return any(isinstance(m, FSDP) for m in model.modules())


def _unsharded_weights(model: torch.nn.Module, modules: Sequence[WaloLinear]):
    """Context in which _pin may read `modules`' full weights. Outside a
    forward, FSDP (FULL_SHARD, use_orig_params=True) exposes each parameter as
    its 1-D local shard — wush_transform_calc_online on that view would fail
    (or, for a coincidentally divisible shard, silently solve per-rank
    garbage). Summons only the FSDP unit(s) owning `modules` (one transformer
    layer, ~0.5 GB — a whole-model summon per group would all-gather the full
    model O(groups) times). No-op when the model is not FSDP-wrapped
    (single process, or the pre-wrap replica calibration)."""
    if not is_fsdp_wrapped(model):
        return nullcontext()
    from contextlib import ExitStack
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
    units: List[torch.nn.Module] = []
    for target in modules:
        owner = None
        for mod in model.modules():
            # modules() is DFS pre-order (ancestors first), so the last FSDP
            # instance containing target is the innermost — the one whose flat
            # param actually holds target's weight.
            if isinstance(mod, FSDP) and any(sm is target for sm in mod.modules()):
                owner = mod
        if owner is None:
            raise RuntimeError(
                f'distributed calibration: no FSDP unit owns {type(target).__name__}; '
                'was the model wrapped with wrap_model_with_fsdp?')
        if all(owner is not u for u in units):
            units.append(owner)
    stack = ExitStack()
    for unit in units:
        stack.enter_context(FSDP.summon_full_params(unit, writeback=False))
    return stack


def fixed_wush_modules(model: torch.nn.Module) -> List[Tuple[str, WaloLinear]]:
    """(name, module) of every `_fixed` WUSH/WWUSH layer, in module order."""
    return [(n, m) for n, m in model.named_modules()
            if isinstance(m, WaloLinear) and m.spec.caches_transforms]


def uncalibrated_fixed_wush_modules(model: torch.nn.Module) -> List[Tuple[str, WaloLinear]]:
    return [(n, m) for n, m in fixed_wush_modules(model) if m.T_x is None or m.T_w is None]


def _pin(name: str, m: WaloLinear, gram_activation):
    T_x, T_w = wush_transform_calc_online(
        m.weight, gram_activation, m.spec.block_size(m.in_features),
        log_str=name, had_fallback=m.spec.had_fallback)
    # Under torchrun the inputs to the solve are identical across ranks (grams
    # are sum-reduced by the caller, weights are synced by FSDP), but the
    # eigendecomposition and its damping-retry paths are not guaranteed
    # bit-reproducible across heterogeneous GPUs or library builds: every
    # rank takes rank 0's basis. A failed solve raises identically on every
    # rank (same inputs), so no rank is left parked in the collective.
    if is_distributed():
        T_x, T_w = broadcast_pair_(T_x, T_w)
    m.T_x, m.T_w = T_x, T_w


@torch.no_grad()
def discover_groups(model: torch.nn.Module, forward: Callable[[Dict], object], microbatch: Dict,
                    modules: Sequence[Tuple[str, WaloLinear]]) -> List[List[Tuple[str, WaloLinear]]]:
    """Groups of layers sharing one input tensor, in forward-call order.

    Grouping compares each layer's input against the *previous* layer's by
    identity, and the hook keeps that previous input referenced until the
    comparison — so a freed buffer cannot be recycled and alias it (identity,
    not data_ptr). Only the last input is held, not one per layer: pinning
    every input for the whole forward would cost O(layers) activation memory.
    """
    groups: List[List[Tuple[str, WaloLinear]]] = []
    last_input = [None]  # one-element box: the previous layer's input tensor

    def _record(mod, args, name):
        inp = args[0]
        if groups and inp is last_input[0]:
            groups[-1].append((name, mod))
        else:
            groups.append([(name, mod)])
        last_input[0] = inp

    hooks = [m.register_forward_pre_hook(
        lambda mod, args, name=name: _record(mod, args, name))
        for name, m in modules]
    modes = {m: m._calib_mode for _, m in modules}
    try:
        for _, m in modules:
            m._calib_mode = 'passthrough'
        forward(microbatch)
    finally:
        for h in hooks:
            h.remove()
        for m, mode in modes.items():
            m._calib_mode = mode
        last_input[0] = None
    seen = {id(m) for group in groups for _, m in group}
    missing = [name for name, m in modules if id(m) not in seen]
    if missing:
        raise RuntimeError(f'calibration forward never reached {len(missing)} WALO layers, e.g. {missing[:3]}')
    return groups


def find_block_list(model: torch.nn.Module,
                    modules: Sequence[Tuple[str, WaloLinear]]) -> Optional[torch.nn.ModuleList]:
    """The repeated-block ModuleList (transformer layers) owning every module
    in `modules`, or None. Model-agnostic: it asks which ModuleList contains
    the layers, not what the architecture calls itself. The deepest match
    wins, so a wrapper holding one ModuleList of ModuleLists cannot shadow the
    real block list."""
    targets = [m for _, m in modules]
    if not targets:
        return None
    best: Optional[Tuple[str, torch.nn.ModuleList]] = None
    for name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.ModuleList) or len(mod) < 2:
            continue
        owned = set()
        for blk in mod:
            ids = {id(sm) for sm in blk.modules()}
            owned |= {id(t) for t in targets if id(t) in ids}
        if len(owned) == len(targets) and (best is None or len(name) > len(best[0])):
            best = (name, mod)
    return best[1] if best else None


def _replace_hidden(args: tuple, kwargs: dict, hidden) -> Tuple[tuple, dict]:
    """The block's hidden-state argument, wherever the caller put it."""
    if args:
        return (hidden,) + tuple(args[1:]), kwargs
    if 'hidden_states' not in kwargs:
        raise RuntimeError('cached calibration: block called with neither a positional '
                           'hidden state nor hidden_states=')
    kw = dict(kwargs)
    kw['hidden_states'] = hidden
    return args, kw


@torch.no_grad()
def _calibrate_cached(model: torch.nn.Module, microbatches: Sequence[Dict],
                      forward: Callable[[Dict], object], ctx: Callable[[Dict], Any],
                      groups: List[List[Tuple[str, WaloLinear]]],
                      blocks: torch.nn.ModuleList,
                      pin_group: Callable[[int, List[Tuple[str, WaloLinear]]], None]) -> None:
    """Cached-boundary traversal (see the module docstring). Same statistics as
    the prefix traversal: a group still sees inputs produced by the quantized
    layers before it — they are simply carried forward instead of recomputed."""
    # The input of the first block, once per microbatch. Nothing upstream of it
    # is a WALO layer, so quantization cannot change it.
    cache: List[Tuple[tuple, dict]] = []

    def _catch(mod, args, kwargs):
        cache.append((args, kwargs))
        raise _StopForward()

    handle = blocks[0].register_forward_pre_hook(_catch, with_kwargs=True)
    try:
        for mb in microbatches:
            try:
                forward(mb)
            except _StopForward:
                pass
    finally:
        handle.remove()
    if len(cache) != len(microbatches):
        raise RuntimeError(f'cached calibration: captured {len(cache)} block inputs for '
                           f'{len(microbatches)} microbatches')

    block_of: Dict[int, int] = {}
    for bi, blk in enumerate(blocks):
        for sm in blk.modules():
            block_of[id(sm)] = bi
    by_block: Dict[int, List[List[Tuple[str, WaloLinear]]]] = {}
    for g in groups:
        bi = block_of.get(id(g[0][1]))
        if bi is None:
            raise RuntimeError(f'cached calibration: {g[0][0]} is outside the block list')
        by_block.setdefault(bi, []).append(g)
    last_block = max(by_block)

    gi = 0
    for bi, blk in enumerate(blocks):
        for group in by_block.get(bi, []):
            for _, m in group:
                m._calib_mode = 'accumulate'
                m._calib_gram, m._calib_rows = None, None
            # stop right after the group: the rest of the block is not needed
            # for its statistics (same early exit as the prefix traversal,
            # and equally safe — plain modules, no FSDP unit to leave dirty)
            stop = group[-1][1].register_forward_hook(
                lambda *_: (_ for _ in ()).throw(_StopForward()))
            try:
                for i, (args, kwargs) in enumerate(cache):
                    with ctx(microbatches[i]):
                        try:
                            blk(*args, **kwargs)
                        except _StopForward:
                            pass
            finally:
                stop.remove()
            pin_group(gi, group)
            gi += 1
        if bi >= last_block:
            break
        # advance the cached hidden state through the block just pinned, so the
        # next block sees quantized inputs. In place: holding both the old and
        # the new cache would double the ~24 GB of activations per rank.
        for i, (args, kwargs) in enumerate(cache):
            with ctx(microbatches[i]):
                out = blk(*args, **kwargs)
            hidden = out[0] if isinstance(out, tuple) else out
            cache[i] = _replace_hidden(args, kwargs, hidden)


@torch.no_grad()
def calibrate_fixed_wush(model: torch.nn.Module, microbatches: Sequence[Dict],
                         forward: Callable[[Dict], object],
                         ctx: Optional[Callable[[Dict], Any]] = None) -> int:
    """Run the sequential calibration described in the module docstring.

    microbatches: the calibration microbatches (already on the device);
    forward(microbatch) must run the model under the same autocast/token-mask
    context as training (the token mask is what excludes padding from the
    statistics). ctx(microbatch) must return that context as a context manager
    — the cached traversal calls blocks directly and has to rebuild it; without
    it the traversal falls back to prefix. Returns the number of layers
    calibrated.
    """
    if not microbatches:
        raise ValueError('calibration needs at least one microbatch')
    todo = uncalibrated_fixed_wush_modules(model)
    if not todo:
        return 0
    t0 = time.time()
    # Weight-only transforms need no activations: pin them first so they run
    # quantized for everything downstream, like an already-calibrated layer.
    for name, m in todo:
        if m.spec.transformation == 'wwush':
            with _unsharded_weights(model, [m]):
                _pin(name, m, None)
    todo = [(n, m) for n, m in todo if m.T_x is None]
    if not todo:
        return 0

    # Diagnostic: QLLMT_CALIB_DUMP=<path> saves the first
    # QLLMT_CALIB_DUMP_LIMIT (default 8) layers' *reduced* calibration
    # statistics (global gram + token count) on rank 0 — the cross-world-size
    # equivalence check: NPROC=2 c32/rank must reproduce NPROC=1 c64's
    # first-group gram up to fp summation order, and its token counts exactly.
    calib_dump = os.environ.get('QLLMT_CALIB_DUMP')
    calib_dump_limit = int(os.environ.get('QLLMT_CALIB_DUMP_LIMIT', '8'))
    dumped: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    fsdp = is_fsdp_wrapped(model)
    groups = discover_groups(model, forward, microbatches[0], todo)
    n_seq = sum(int(next(iter(mb.values())).shape[0]) for mb in microbatches)
    # Traversal: cached needs block boundaries, a ctx factory and an unwrapped
    # model; anything missing falls back to prefix rather than failing a run
    # that is already hours into its allocation.
    want_cached = os.environ.get('QLLMT_CALIB_CACHED', '0').lower() in ('1', 'true', 'yes')
    blocks = find_block_list(model, todo) if (want_cached and not fsdp and ctx is not None) else None
    if want_cached and blocks is None:
        why = 'fsdp-wrapped' if fsdp else ('no ctx given' if ctx is None else 'no block ModuleList found')
        log.warning(f'QLLMT_CALIB_CACHED is set but the cached traversal is unavailable ({why}); '
                    f'falling back to prefix')
    traversal = 'cached' if blocks is not None else 'prefix'
    log.info(f'WUSH calibration: {len(todo)} layers in {len(groups)} groups, '
             f'{n_seq} sequences / {len(microbatches)} microbatches, {traversal} traversal'
             f'{f" over {len(blocks)} blocks" if blocks is not None else ""}, '
             f'{"fsdp (no early exit)" if fsdp else "replica (early exit)"}')

    def pin_group(gi: int, group: List[Tuple[str, WaloLinear]]) -> None:
        with _unsharded_weights(model, [m for _, m in group]):
            for name, m in group:
                if m._calib_gram is None:
                    raise RuntimeError(f'{name}: no activations accumulated during calibration')
                # Under torchrun each rank accumulated its own loader
                # shard's sequences: sum the (gram, row-count) pairs across
                # ranks before normalizing — the ratio of global sums is
                # the exact global masked mean (a mean of rank means would
                # bias when ranks hold different numbers of real tokens).
                all_reduce_sum_(m._calib_gram)
                all_reduce_sum_(m._calib_rows)
                if calib_dump and len(dumped) < calib_dump_limit:
                    dumped[name] = (m._calib_gram.detach().float().cpu().clone(),
                                    m._calib_rows.detach().float().cpu().clone())
                _pin(name, m, m._calib_gram / m._calib_rows.clamp_min(1.0))
                m._calib_mode = 'normal'
                m._calib_gram, m._calib_rows = None, None
        if gi == 0 or (gi + 1) % 16 == 0 or gi + 1 == len(groups):
            log.info(f'WUSH calibration: group {gi + 1}/{len(groups)} pinned '
                     f'({group[0][0]}{" +%d" % (len(group) - 1) if len(group) > 1 else ""}), '
                     f'{time.time() - t0:.0f}s')

    for _, m in todo:
        m._calib_mode = 'passthrough'
    try:
        if traversal == 'cached':
            _calibrate_cached(model, microbatches, forward, ctx, groups, blocks, pin_group)
        else:
            for gi, group in enumerate(groups):
                for _, m in group:
                    m._calib_mode = 'accumulate'
                    m._calib_gram, m._calib_rows = None, None
                # Cutting the forward short via the exception is only safe on
                # plain modules: FSDP1's forward has no try/finally, so an
                # exception raised from a hook skips _post_forward (reshard +
                # training-state reset) for every unit already entered, leaving
                # unsharded flat params and a dirty state machine behind. On an
                # FSDP-wrapped model the calibration forwards run to completion
                # instead (later layers are in passthrough mode, so the statistics
                # are identical — it only costs compute). Under torchrun every
                # rank stops at the same group, so the collectives below stay
                # aligned.
                stop = None
                if not fsdp:
                    stop = group[-1][1].register_forward_hook(
                        lambda *_: (_ for _ in ()).throw(_StopForward()))
                try:
                    for mb in microbatches:
                        try:
                            forward(mb)
                        except _StopForward:
                            pass
                finally:
                    if stop is not None:
                        stop.remove()
                pin_group(gi, group)
    finally:
        for _, m in todo:
            m._calib_mode = 'normal'
            m._calib_gram, m._calib_rows = None, None
    left = uncalibrated_fixed_wush_modules(model)
    if left:
        raise RuntimeError(f'{len(left)} layers still uncalibrated after the pass, e.g. {left[0][0]}')
    if calib_dump and dumped and int(os.environ.get('RANK', '0')) == 0:
        os.makedirs(os.path.dirname(calib_dump) or '.', exist_ok=True)
        torch.save(dumped, calib_dump)
        log.info(f'Dumped reduced calibration statistics for {len(dumped)} layers to {calib_dump}')
    log.info(f'WUSH calibration done ({traversal}): {len(todo)} layers in {time.time() - t0:.0f}s')
    return len(todo)
