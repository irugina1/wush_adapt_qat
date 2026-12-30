import collections.abc
import inspect
import contextlib
import copy
import gc
import json
import logging
import math
import os
import re
import sys
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from omegaconf import DictConfig, ListConfig
from omegaconf import OmegaConf as om
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from checkpointer import find_hadamard_config
from dataloader_utils import build_dataloader
from llmfoundry_utils import (
    build_optimizer,
    build_tokenizer,
    configure_sdpa_backend,
    dtype_from_str,
    pop_config,
    update_batch_size_info,
)
from qllmt.distributed import (
    barrier,
    env_local_rank,
    env_world_size,
    init_distributed,
    is_distributed,
    is_main_process,
    load_hf_tokenizer_distributed,
    local_device,
    log_main,
    reduce_mean,
    reduce_sum_pair,
    shutdown_distributed,
)
from qllmt.fsdp_wrap import canonicalize_fsdp_key, reshard_fsdp_root_after_forward, wrap_model_with_fsdp
from qllmt.nn import wrap_model
from qllmt.nn.walo_context import token_mask
from qllmt.nn.roste_selection import select_roste_rotations, unselected_roste_modules
from qllmt.nn.walo_calibration import calibrate_fixed_wush, uncalibrated_fixed_wush_modules
from qllmt.nn.linear import SimulatedTwistFormerLinear
from qllmt.nn.walo_linear import WaloLinear, parse_kernel_name
from qllmt.nn.walo_sidecar import (
    collect_transforms,
    restore_sidecar_for_init,
    restore_transforms,
    save_hadamard_config,
    save_sidecar,
    validate_sidecar_coverage,
)

from rich.traceback import install
install()

log = logging.getLogger(__name__)


def validate_config(cfg: DictConfig):
    if 'eval_loader' in cfg:
        eval_loader = cfg.eval_loader
        if isinstance(eval_loader, ListConfig):
            for loader in eval_loader:
                if loader.label is None:
                    raise ValueError(
                        'When specifying multiple evaluation datasets, each one must include the `label` attribute.',
                    )

    if cfg.model.get('load_in_8bit', False):
        raise ValueError('`load_in_8bit` is only supported for evaluation rather than training.')



def build_model(
    model_config: DictConfig,
    tokenizer: PreTrainedTokenizerBase,
    peft_config: Optional[Dict[str, Any]] = None,
    quant_config: Optional[Dict[str, Any]] = None,
) -> torch.nn.Module:

    dtype = dtype_from_str(model_config.get('dtype', None))

    model = _load_hf_causal_lm(model_config.pretrained_model_name_or_path, dtype)

    if peft_config is not None and 'lora' in peft_config:
        if quant_config is not None:
            raise ValueError(
                'Both peft_config.lora and quant_config are set, but quantized '
                'LoRA (the old use_hqt path) is no longer supported: the run '
                'would silently train full-precision LoRA. Remove one of the two.',
            )
        from peft import LoraConfig, get_peft_model
        lora_config_dict = peft_config['lora']
        lora_config = LoraConfig(
            r=lora_config_dict.get('r', 16),
            lora_alpha=lora_config_dict.get('alpha', 8),
            lora_dropout=lora_config_dict.get('dropout', 0.1),
            target_modules=lora_config_dict.get('target_modules', 'all-linear'),
            task_type='CAUSAL_LM',
        )
        model = get_peft_model(model, lora_config)
    elif quant_config is not None:
        wrap_model(model, quant_config)

    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    return model



def _load_hf_causal_lm(path: str, dtype: Optional[torch.dtype]) -> torch.nn.Module:
    """The one HF loader both student and teacher go through — identical
    kwargs, so the two sides of distillation cannot silently diverge (e.g. a
    future attn_implementation change applying to one but not the other)."""
    return AutoModelForCausalLM.from_pretrained(
        path,
        device_map='cpu',
        torch_dtype=dtype,
        trust_remote_code=True,
        use_cache=False,
        attn_implementation='sdpa',
    )


def build_teacher(
    teacher_path: str,
    dtype: Optional[torch.dtype],
) -> torch.nn.Module:
    if not teacher_path:
        raise ValueError('distill_config.teacher_path must be set when enabled=true')
    # Either a local stage-A checkpoint directory, or an HF hub id (org/name) —
    # the latter is the QAD "healing" setup, where the off-the-shelf
    # full-precision model teaches its own quantized copy.
    is_local = os.path.isdir(teacher_path)
    if not is_local and not re.fullmatch(r'[\w.\-]+/[\w.\-]+', teacher_path):
        raise ValueError(
            f'distill_config.teacher_path={teacher_path!r} is neither a local '
            'checkpoint directory nor an HF hub id (org/name). Produce a local '
            'teacher with stage-A finetuning (e.g. RUN_PREFIX=teacher '
            'KERNEL_TYPE=base bash scripts/fft_walo.sh), or pass the hub id of '
            'the full-precision model for healing.',
        )

    if is_local and os.path.exists(os.path.join(teacher_path, 'adapter_config.json')):
        raise ValueError(
            f'distill_config.teacher_path={teacher_path!r} is a PEFT adapter '
            'checkpoint; LoRA teachers are not supported. Merge the adapter '
            'into the base model first (PeftModel.merge_and_unload).',
        )

    log.info(f'Building frozen teacher from {teacher_path}')
    teacher = _load_hf_causal_lm(teacher_path, dtype)
    if is_local:
        # A stage-A checkpoint trained with a walo kernel loads with zero
        # errors as plain nn.Linear (same state-dict keys) but would produce
        # wrong logits; re-wrap from its hadamard_config.json (no-op for
        # kernel=base teachers). Hub teachers are unquantized by definition.
        from checkpointer import wrap_from_pretrained
        wrap_from_pretrained(teacher, teacher_path)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher



def _parse_time_to_batches(
    value: Union[int, str],
    steps_per_epoch: int,
    total_steps: Optional[int] = None,
) -> int:
    """composer-style time strings -> optimizer steps. No clamping: '0ba' is 0
    (a zero warmup is legitimate; callers validate where 0 makes no sense)."""
    if isinstance(value, int):
        result = value
    else:
        text = str(value).strip()
        if text.isdigit():
            result = int(text)
        elif text.endswith('ba'):
            result = int(float(text[:-2]))
        elif text.endswith('ep'):
            result = int(math.ceil(float(text[:-2]) * steps_per_epoch))
        elif text.endswith('dur'):
            if total_steps is None:
                raise ValueError('dur-based interval requires total_steps to be known')
            result = int(math.ceil(total_steps * float(text[:-3])))
        else:
            raise ValueError(f'Unsupported duration format: {value}')
    if result < 0:
        raise ValueError(f'Negative duration: {value}')
    return result



def _disable_frozen_weight_cache(module: torch.nn.Module) -> None:
    """Turn off WaloLinear's eval-mode cache of the quantized weight (qwH).

    Under FSDP the cache is filled during the periodic eval with the
    *unsharded* weight and survives the reshard (it's a plain attribute, not a
    parameter), so every rank would hold a full bf16 copy of every wrapped
    weight for the rest of training — defeating the sharding. It's only a
    speed-up for repeated eval forwards on frozen weights; the final task eval
    runs on the unwrapped HF checkpoint where the cache stays enabled."""
    for mod in module.modules():
        if hasattr(mod, '_qwH_cache_enabled'):
            mod._qwH_cache_enabled = False
            mod._frozen_qwH_cache = None


def _autocast_context(precision: str, device: torch.device):
    if device.type != 'cuda':
        return nullcontext()

    precision = precision.lower()
    if 'bf16' in precision:
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    if 'fp16' in precision or precision == 'amp':
        return torch.autocast(device_type='cuda', dtype=torch.float16)
    return nullcontext()



def _move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=True)
    # Use Mapping, not dict: BatchEncoding (what the HF tokenizer/dataloader
    # returns) is a UserDict subclass and not a dict, so an isinstance(dict)
    # check silently fell through and left the batch on CPU.
    if isinstance(batch, collections.abc.Mapping):
        # sequence_id is a composer-ism no HF model accepts; drop it here so
        # every consumer (train loop, eval loop) gets a clean batch.
        return {k: _move_batch_to_device(v, device) for k, v in batch.items()
                if k != 'sequence_id'}
    if isinstance(batch, list):
        return [_move_batch_to_device(v, device) for v in batch]
    if isinstance(batch, tuple):
        return tuple(_move_batch_to_device(v, device) for v in batch)
    return batch



def _batch_size_from_batch(batch: Dict[str, Any]) -> int:
    for key in ('input_ids', 'labels', 'attention_mask'):
        tensor = batch.get(key, None)
        if isinstance(tensor, torch.Tensor):
            return int(tensor.shape[0])
    for value in batch.values():
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            return int(value.shape[0])
    raise ValueError('Could not infer batch size from batch payload')



def _slice_batch(batch: Dict[str, Any], start: int, end: int) -> Dict[str, Any]:
    micro = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.ndim > 0:
            micro[k] = v[start:end]
        else:
            micro[k] = v
    return micro



def _iter_microbatches(batch: Dict[str, Any], microbatch_size: int) -> Iterable[Dict[str, Any]]:
    batch_size = _batch_size_from_batch(batch)
    if microbatch_size >= batch_size:
        yield batch
        return

    for start in range(0, batch_size, microbatch_size):
        end = min(start + microbatch_size, batch_size)
        yield _slice_batch(batch, start, end)



def _microbatch_weights(microbatches: List[Dict[str, Any]]) -> List[float]:
    """Per-microbatch loss weights for gradient accumulation: each microbatch's
    share of the step's samples (composer's rule). Equal to 1/len(microbatches)
    when the step batch divides evenly; when it doesn't (last partial batch
    under drop_last=False, or a device batch that isn't a multiple of the
    microbatch size), a plain 1/N would over-weight the small trailing chunk."""
    sizes = [_batch_size_from_batch(m) for m in microbatches]
    total = sum(sizes)
    return [size / total for size in sizes]


def _merge_microbatches(micros: List[Dict[str, Any]], pad_token_id: Optional[int]) -> Dict[str, Any]:
    """Concatenate loader microbatches along the batch dim, padding every
    (B, L, ...) tensor to the longest L on the side the batches are already
    padded on (labels with -100, attention_mask with 0, input_ids with the pad
    id). Only used by the WUSH calibration, where padding is masked out of
    the statistics, so the merge cannot change the result."""
    if len(micros) == 1:
        return micros[0]
    masks = [m.get('attention_mask') for m in micros]
    left = (all(isinstance(x, torch.Tensor) and x.ndim == 2 for x in masks)
            and any(bool((x[:, 0] == 0).any()) for x in masks)
            and all(bool((x[:, -1] == 1).all()) for x in masks))
    fill = {'labels': -100, 'attention_mask': 0, 'input_ids': pad_token_id if pad_token_id is not None else 0}
    out: Dict[str, Any] = {}
    for k in micros[0]:
        vals = [m[k] for m in micros]
        if isinstance(vals[0], torch.Tensor) and vals[0].ndim >= 2:
            L = max(v.shape[1] for v in vals)
            padded = []
            for v in vals:
                if v.shape[1] < L:
                    pad = v.new_full((v.shape[0], L - v.shape[1]) + tuple(v.shape[2:]), fill.get(k, 0))
                    v = torch.cat([pad, v], dim=1) if left else torch.cat([v, pad], dim=1)
                padded.append(v)
            out[k] = torch.cat(padded, dim=0)
        elif isinstance(vals[0], torch.Tensor) and vals[0].ndim == 1:
            out[k] = torch.cat(vals, dim=0)
        else:
            out[k] = vals[0]
    return out


def _trim_to_real_span(micro: Dict[str, Any]) -> Dict[str, Any]:
    """Microbatch cut to the columns between the first and last real token of
    any of its rows (per attention_mask); tensors without a sequence dim pass
    through. Left- and right-padded batches both reduce to the same span.
    All-padding columns are masked out of attention and loss, so dropping
    them changes nothing for the real tokens (RoPE is relative, so the
    position shift of a left-padded row is immaterial); it saves their
    compute and, for a single-row microbatch, leaves an all-ones mask that
    HF turns into the unmasked is_causal SDPA path (several x faster than
    the explicit-mask kernels)."""
    mask = micro.get('attention_mask')
    if not isinstance(mask, torch.Tensor) or mask.ndim != 2:
        return micro
    nz = torch.nonzero(mask.any(dim=0), as_tuple=False)
    if nz.numel() == 0 or (int(nz[0]) == 0 and int(nz[-1]) + 1 == mask.shape[1]):
        return micro
    lo, hi = int(nz[0]), int(nz[-1]) + 1
    return {k: (v[:, lo:hi] if isinstance(v, torch.Tensor) and v.ndim >= 2 and v.shape[1] == mask.shape[1] else v)
            for k, v in micro.items()}


def _rebatch_by_length(micros: List[Dict[str, Any]], size: int, pad_token_id: Optional[int]) -> List[Dict[str, Any]]:
    """Split loader microbatches into sequences, trim each to its real span,
    sort by length and pack `size` at a time (padded to the bucket's longest).
    The set of sequences is unchanged, so the masked statistics are too (up to
    fp order); only the padding done per forward changes."""
    seqs = [_trim_to_real_span(_slice_batch(m, i, i + 1)) for m in micros for i in range(_batch_size_from_batch(m))]
    seqs.sort(key=lambda m: int(m['attention_mask'].sum()) if isinstance(m.get('attention_mask'), torch.Tensor)
              else int(m['input_ids'].shape[1]))
    return [_merge_microbatches(seqs[i:i + size], pad_token_id) for i in range(0, len(seqs), size)]


def _load_flatquant(model: torch.nn.Module, quant_config: Optional[Dict[str, Any]]) -> None:
    """Install quant_config.flatquant_path (a flatquant_calibrate.py output, in
    the walo_transforms.pt sidecar format) into every FLATQUANT layer that has
    no transform yet (none has one on a fresh start). For `_clip` WUSH kernels
    the file (flatquant_calibrate.py --fixed_transforms) carries the fixed
    T_x/T_w AND the learned clip ratios, so the WUSH calibration is skipped."""
    todo = [n for n, m in model.named_modules()
            if isinstance(m, WaloLinear) and ((m.spec.is_flatquant and not m.fq_loaded)
                                              or (m.spec.clip and not m.clip_loaded))]
    if not todo:
        return
    path = (quant_config or {}).get('flatquant_path')
    if not path:
        raise ValueError(
            f'kernel={quant_config.get("kernel")!r} needs calibrated FlatQuant transforms / clip ratios: pass '
            'quant_config.flatquant_path=<output of flatquant_calibrate.py>')
    transforms = torch.load(path, map_location='cpu')
    meta = transforms.pop('__meta__', None)
    # the clipping ratios (and the transforms) are fitted for one quantizer:
    # refuse a file calibrated for another precision / activation setting
    spec = parse_kernel_name(quant_config['kernel'])
    if meta is not None and (meta.get('precision') != spec.precision
                             or bool(meta.get('weight_only')) != spec.weight_only):
        raise ValueError(
            f'{path} was calibrated for precision={meta.get("precision")!r} '
            f'weight_only={meta.get("weight_only")}, but the kernel is {quant_config["kernel"]!r}')
    validate_sidecar_coverage(model, transforms, path)
    n = restore_transforms(model, transforms)
    log_main(log.info, f'FlatQuant: installed transforms for {n} layers from {path} (calibration: {meta})')


def _calibrate_fixed_wush(
    model: torch.nn.Module,
    train_loader: Any,
    quant_config: Optional[Dict[str, Any]],
    microbatch_size: int,
    device_train_batch_size: int,
    device: torch.device,
    precision: str,
    start_epoch: int,
    pad_token_id: Optional[int] = None,
) -> None:
    """Sequential WUSH calibration over the first training sequences (see
    qllmt/nn/walo_calibration.py). `model` must be on `device`. The pass runs
    in eval mode: layers still being calibrated bypass the quantized path
    (their _calib_mode), and already-pinned layers then serve their quantized
    weight from the eval-mode cache instead of re-transforming and
    re-quantizing it on every forward (that recompute, plus train mode's
    per-layer rank sync, dominated the calibration time). The previous mode is
    restored afterwards, which also evicts the cache."""
    calib_sequences = (quant_config or {}).get('calib_sequences')
    if not calib_sequences or int(calib_sequences) < 1:
        raise ValueError(
            f'kernel={quant_config.get("kernel")!r} has fixed WUSH transforms or RoSTE rotation '
            'choices that must be calibrated before training: pass '
            'quant_config.calib_sequences=<N> (number of training sequences to accumulate the '
            'activation statistics over, e.g. 32; RoSTE used 128).')
    calib_sequences = int(calib_sequences)
    # Calibration is a no-grad pass before training (no optimizer state, no
    # activation storage), so it can use far larger forwards than training.
    # Default stays the training microbatch size (bit-compatible with the
    # existing runs). Padding is masked out of the grams, so the result is
    # invariant to the slicing/merging (up to fp summation order).
    calib_mbs = int((quant_config or {}).get('calib_microbatch_size') or microbatch_size)
    calib_mbs = max(1, calib_mbs)
    # Slices never cross a loader batch; a calib_mbs above the loader
    # batch is reached by merging consecutive loader batches (padded to
    # the longest sequence — padding is masked out of the grams).
    piece = min(calib_mbs, device_train_batch_size)
    merge = -(-calib_mbs // device_train_batch_size) if calib_mbs > device_train_batch_size else 1
    length_sort = bool((quant_config or {}).get('calib_length_sort', False))
    if calib_mbs != microbatch_size or length_sort:
        log.info(f'Calibration microbatch size: {calib_mbs} (training uses {microbatch_size}'
                 f'{f"; {merge} loader batches merged per microbatch" if merge > 1 else ""}'
                 f'{"; length-sorted buckets" if length_sort else ""})')
    # calib_sequences is a GLOBAL count: under torchrun each rank draws its
    # share from its own loader shard and the grams are sum-reduced in
    # calibrate_fixed_wush, so "calibrated on N sequences" means the same
    # thing at any world size. Ceil keeps the per-rank target identical on
    # every rank (equal shard batch shapes -> equal microbatch counts ->
    # the calibration collectives stay aligned); a non-divisible N
    # calibrates on slightly more than N in total.
    world_size = env_world_size()
    rank_sequences = -(-calib_sequences // world_size)
    if world_size > 1:
        log_main(log.info,
                 f'calib_sequences={calib_sequences} (global) -> '
                 f'{rank_sequences} per rank x {world_size} ranks')
    # The same shuffled order the first epoch will use, so calibration
    # sees exactly the sequences training starts with.
    _set_sampler_epoch(train_loader, start_epoch)
    calib_microbatches = []
    n_seq = 0
    for batch in train_loader:
        batch = _move_batch_to_device(batch, device)
        for micro in _iter_microbatches(batch, piece):
            room = rank_sequences - n_seq
            if int(micro['input_ids'].shape[0]) > room:  # exact budget: trim the last microbatch
                micro = _slice_batch(micro, 0, room)
            calib_microbatches.append(micro)
            n_seq += int(micro['input_ids'].shape[0])
            if n_seq >= rank_sequences:
                break
        if n_seq >= rank_sequences:
            break
    dump = os.environ.get('QLLMT_DUMP_CALIB_SEQS')
    if dump:
        # Save this rank's calibration sequences (real tokens only, in draw
        # order) for an offline calibration on the exact same data
        # (flatquant_calibrate.py --seq_dir), then stop the run.
        seqs = []
        for m in calib_microbatches:
            ids = m['input_ids']
            mask = m['attention_mask'].bool() if 'attention_mask' in m else torch.ones_like(ids, dtype=torch.bool)
            seqs += [row[mk].cpu() for row, mk in zip(ids, mask)]
        os.makedirs(dump, exist_ok=True)
        rank = int(os.environ.get('RANK', 0))
        stale = [f for f in os.listdir(dump) if f.startswith('rank') and f != f'rank{rank}.pt'
                 and int(f[4:].split('.')[0]) >= world_size]
        if stale:   # files from a dump at a larger world size would be loaded alongside
            raise RuntimeError(f'QLLMT_DUMP_CALIB_SEQS={dump} holds stale files {stale}; use an empty directory')
        torch.save(seqs, os.path.join(dump, f'rank{rank}.pt'))
        log.info(f'QLLMT_DUMP_CALIB_SEQS: wrote {len(seqs)} sequences ({sum(len(s) for s in seqs)} real tokens) '
                 f'to {dump}/rank{rank}.pt; stopping')
        if torch.distributed.is_initialized():
            torch.distributed.barrier()
        raise SystemExit(3)   # non-zero on purpose: stops fft_walo.sh before training/eval (no retries are configured)
    if merge > 1 or length_sort:
        # Re-batch the drawn pool by length: each sequence trimmed to its real
        # span, sorted by length, packed into calib_mbs-sized microbatches and
        # padded only to the longest in its bucket. Loader batches are padded
        # to their longest sequence (~3x the real tokens on chat data), and
        # that padding — not the real compute — dominated the calibration
        # time; narrow buckets (calib_mbs 16-32 with calib_length_sort=true)
        # bring it to ~1.1x. The statistics only change at fp-summation level
        # (padding is masked out), but a fixed WUSH solve is not
        # bit-reproducible under such perturbations (eigh basis choice), so
        # the default stays off for bit-compatibility with earlier runs.
        calib_microbatches = _rebatch_by_length(calib_microbatches, calib_mbs, pad_token_id)
    if n_seq < rank_sequences:
        log.warning(f'calib_sequences needs {rank_sequences} sequences on this rank '
                    f'but its loader shard only has {n_seq}')

    # The statistics come from the linear layers' inputs, so the LM head and
    # the loss are dead weight: drop `labels` (HF would otherwise upcast the
    # full (B, L, vocab) logits to fp32 for the loss — 250 GB at 128 x 4096 x
    # 128k) and keep only the last position's logits where the model allows.
    fwd_params = inspect.signature(model.forward).parameters
    logits_kw = next((k for k in ('logits_to_keep', 'num_logits_to_keep') if k in fwd_params), None)

    def _calib_ctx(micro):
        """The autocast + token-mask context a calibration forward runs under.
        The cached traversal calls transformer blocks directly rather than the
        model, so it needs to rebuild this per block call — without the token
        mask, padding would enter the activation grams."""
        stack = contextlib.ExitStack()
        stack.enter_context(_autocast_context(precision, device))
        stack.enter_context(token_mask(micro.get('attention_mask')))
        return stack

    def _calib_forward(micro):
        inputs = {k: v for k, v in micro.items() if k != 'labels'}
        if logits_kw:
            inputs[logits_kw] = 1
        with _calib_ctx(micro):
            model(**inputs)

    n_tokens = int(sum(m['attention_mask'].sum() if 'attention_mask' in m else m['input_ids'].numel()
                       for m in calib_microbatches))
    n_padded = int(sum(m['input_ids'].numel() for m in calib_microbatches))
    log.info(f'Calibrating fixed WUSH transforms / RoSTE rotations on {n_seq} training sequences on this rank '
             f'({n_tokens} real tokens, {n_padded} padded positions in {len(calib_microbatches)} microbatches)')
    was_training = model.training
    model.eval()
    # No eval-mode weight cache while calibrating: every layer pinned so far
    # would keep a full quantized weight copy until model.train() below, which
    # adds up to a second copy of the model per rank (OOM'd Qwen3-32B's
    # per-rank replica half-way through; identical numerics without it).
    cache_flags = [(m, m._qwH_cache_enabled) for m in model.modules()
                   if hasattr(m, '_qwH_cache_enabled')]
    for m, _ in cache_flags:
        m._qwH_cache_enabled = False
        m._frozen_qwH_cache = None
    try:
        if uncalibrated_fixed_wush_modules(model):
            calibrate_fixed_wush(model, calib_microbatches, _calib_forward, ctx=_calib_ctx)
        if unselected_roste_modules(model):
            select_roste_rotations(model, calib_microbatches, _calib_forward)
    finally:
        for m, flag in cache_flags:
            m._qwH_cache_enabled = flag
        model.train(was_training)
    del calib_microbatches


def _set_sampler_epoch(loader: Any, epoch: int) -> None:
    """The finetuning dataloader shuffles through a DistributedSampler even at
    WORLD_SIZE=1; without set_epoch every epoch replays the same order
    (composer's Trainer called this at every epoch start). Also used before
    WUSH calibration so it sees exactly the order epoch 0 will train on."""
    sampler = getattr(loader, 'sampler', None)
    if sampler is not None and hasattr(sampler, 'set_epoch'):
        sampler.set_epoch(epoch)


def _distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    # Shift so the prediction at position t aligns with the label at t+1,
    # matching HF's internal CE shift for causal LMs. Everything stays 3D:
    # flattening the non-contiguous [..., :-1, :] slices would reshape-copy
    # both full-vocab logit tensors (~1 GB each per microbatch at 128k vocab).
    s = student_logits[..., :-1, :]
    t = teacher_logits[..., :-1, :]
    mask = labels[..., 1:] != -100

    if temperature != 1.0:  # base.yaml default is 1.0: skip two full-size divisions
        s = s / temperature
        t = t / temperature
    # dtype=fp32 fuses the upcast into the softmax kernels instead of
    # materializing fp32 [N, vocab] copies of the logits first.
    log_s = F.log_softmax(s, dim=-1, dtype=torch.float32)
    p_t = F.softmax(t, dim=-1, dtype=torch.float32)
    # Per-token KL over all positions with the ignored ones zeroed by `where`,
    # rather than boolean indexing: `s[mask]` costs two host syncs (nonzero)
    # and a zero-filled full-vocab index-backward buffer per microbatch.
    per_tok = F.kl_div(log_s, p_t, reduction='none').sum(dim=-1)
    # sum / n_kept == batchmean, but stays graph-connected (and zero) for a
    # fully-masked microbatch instead of NaN — the loop's unconditional
    # backward() needs that — and avoids a mask.any() host sync per microbatch.
    n_kept = mask.sum().clamp_min(1)
    loss = torch.where(mask, per_tok, torch.zeros_like(per_tok)).sum() / n_kept
    # Return fp32: casting back to the (bf16/fp16) logits dtype would make the
    # loss, its accumulation and the backward seed low precision — under fp16
    # the cast's backward overflows the GradScaler's scaled grad to inf.
    return loss * (temperature * temperature)


def _extract_loss(outputs: Any) -> torch.Tensor:
    if hasattr(outputs, 'loss') and outputs.loss is not None:
        return outputs.loss
    if isinstance(outputs, dict) and 'loss' in outputs:
        return outputs['loss']
    if isinstance(outputs, (list, tuple)) and len(outputs) > 0:
        if isinstance(outputs[0], torch.Tensor):
            return outputs[0]
    raise ValueError('Model outputs do not contain a loss tensor')


def _max_linear_grad_norm(model: torch.nn.Module) -> float:
    # Single .item() at the end: one per-layer .item() each would force a
    # GPU sync per Linear (~100+ per call).
    norms = [
        module.weight.grad.detach().norm(2)
        for module in model.modules()
        if isinstance(module, torch.nn.Linear)
        and getattr(module, 'weight', None) is not None
        and module.weight.grad is not None
    ]
    if not norms:
        return 0.0
    return float(torch.stack(norms).max().item())



def _run_eval(
    model: torch.nn.Module,
    eval_loaders: List[Tuple[str, Iterable]],
    device: torch.device,
    precision: str,
    eval_subset_num_batches: int,
) -> Dict[str, float]:
    model.eval()
    results: Dict[str, float] = {}

    with torch.no_grad():
        for label, eval_loader in eval_loaders:
            total_loss: Optional[torch.Tensor] = None
            total_tokens: Optional[torch.Tensor] = None
            for idx, batch in enumerate(eval_loader):
                if eval_subset_num_batches > 0 and idx >= eval_subset_num_batches:
                    break
                batch = _move_batch_to_device(batch, device)
                with _autocast_context(precision, device):
                    with token_mask(batch.get('attention_mask')):
                        outputs = model(**batch)
                    loss = _extract_loss(outputs)
                # HF's loss is a mean over the batch's valid (shifted) label
                # positions; weight by that count so short/padded batches don't
                # count as much as full ones (matches composer's token-weighted
                # LanguageCrossEntropy). Accumulate on-device; a per-batch
                # .item() would sync the GPU once per eval batch.
                labels = batch.get('labels')
                if isinstance(labels, torch.Tensor):
                    n_tokens = (labels[..., 1:] != -100).sum().float()
                else:
                    n_tokens = torch.ones((), device=device)
                weighted = loss.detach().float() * n_tokens
                total_loss = weighted if total_loss is None else total_loss + weighted
                total_tokens = n_tokens if total_tokens is None else total_tokens + n_tokens

            # One host sync per loader, then sum (weighted loss, token count)
            # across ranks in one collective; ratio-of-sums is exact when ranks
            # hold different numbers of real tokens. Per-rank *batch counts*
            # must be equal (the llm-foundry DistributedSampler pads shards to
            # equal length): the FSDP forward itself issues collectives per
            # batch, so a rank with fewer batches would hang NCCL before ever
            # reaching this reduce.
            loss_sum = float(total_loss.item()) if total_loss is not None else 0.0
            token_sum = float(total_tokens.item()) if total_tokens is not None else 0.0
            loss_sum, token_sum = reduce_sum_pair(loss_sum, token_sum)
            if token_sum == 0:
                results[f'{label}/loss'] = float('nan')
                results[f'{label}/perplexity'] = float('nan')
            else:
                avg_loss = loss_sum / token_sum
                results[f'{label}/loss'] = avg_loss
                results[f'{label}/perplexity'] = float(math.exp(min(avg_loss, 20.0)))

    model.train()
    return results



def _write_hf_checkpoint(
    state: Dict[str, torch.Tensor],
    hf_config,
    tokenizer: PreTrainedTokenizerBase,
    target: Path,
    precision_dtype: Optional[str],
    hadamard_config,
    walo_transforms=None,
):
    """Materialize `state` into a fresh HF model on the meta device and write
    the checkpoint (+ tokenizer, hadamard_config.json, WUSH sidecar). The
    state uses plain HF keys (WaloLinear's state_dict matches nn.Linear's;
    T_x/T_w are non-persistent), so the clone needs no wrapping. Shared by the single-process and FSDP
    save paths — only how the state dict is acquired differs. Mirrors HALO's
    HadHFCheckpointer, which also wrote a copy and never touched the live model."""
    from accelerate import init_empty_weights

    target.mkdir(parents=True, exist_ok=True)
    # Meta-device init avoids materializing fresh FP32 weights on CPU; we
    # overwrite them via assign=True from the given state.
    with init_empty_weights():
        clone = AutoModelForCausalLM.from_config(hf_config)
    incompat = clone.load_state_dict(state, strict=False, assign=True)
    if incompat.missing_keys or incompat.unexpected_keys:
        log.warning(f'Incompatible keys while cloning model for HF save: {incompat}')

    if precision_dtype is not None:
        clone = clone.to(dtype=dtype_from_str(precision_dtype))
    clone.save_pretrained(str(target))
    del clone

    tokenizer.save_pretrained(str(target))

    if hadamard_config is not None:
        save_hadamard_config(target, hadamard_config)

    if walo_transforms:
        save_sidecar(target, walo_transforms)


def _save_hf_checkpoint(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    save_dir: str,
    precision_dtype: Optional[str] = None,
):
    if is_distributed():
        _save_hf_checkpoint_fsdp(model, tokenizer, save_dir, precision_dtype)
        return

    target = Path(save_dir)
    module = model.module if hasattr(model, 'module') else model
    hadamard_config = find_hadamard_config(module)

    if hasattr(module, 'peft_config'):
        # PEFT models: save_pretrained writes only the adapter, so the clone
        # writer does not apply. No in-place dtype cast of the live model.
        if precision_dtype is not None:
            log.warning('precision_dtype is ignored for PEFT adapter checkpoints.')
        target.mkdir(parents=True, exist_ok=True)
        module.save_pretrained(str(target))
        tokenizer.save_pretrained(str(target))
        if hadamard_config is not None:
            save_hadamard_config(target, hadamard_config)
        return

    # Never mutate the live module: an in-place dtype cast or unwrap/re-wrap
    # would swap its Parameters out from under the optimizer and scheduler
    # (every wrapped weight would silently stop training after the first
    # mid-run save). Both wrapped and plain models go through the clone writer.
    _write_hf_checkpoint(
        state={k: v.detach().cpu() for k, v in module.state_dict().items()},
        hf_config=module.config,
        tokenizer=tokenizer,
        target=target,
        precision_dtype=precision_dtype,
        hadamard_config=hadamard_config,
        walo_transforms=collect_transforms(module),
    )



def _save_hf_checkpoint_fsdp(
    fsdp_model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    save_dir: str,
    precision_dtype: Optional[str] = None,
):
    """Gather a FULL_STATE_DICT to rank 0 and write the HF checkpoint there.
    Non-rank-0 ranks still enter the gather context (required) but do not
    touch the filesystem."""
    from torch.distributed.fsdp import (
        FullStateDictConfig,
        FullyShardedDataParallel as FSDP,
        StateDictType,
    )

    target = Path(save_dir)
    hadamard_config = find_hadamard_config(fsdp_model)

    # WUSH T_x/T_w are non-FSDP-managed buffers, replicated across ranks
    # (we mean-reduce the activation gram and broadcast the transforms).
    # Read from rank 0 only.
    walo_transforms = (
        collect_transforms(fsdp_model, key_fn=canonicalize_fsdp_key)
        if is_main_process() else {}
    )

    save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, save_policy):
        full_state = fsdp_model.state_dict()

    # try/finally: if rank 0 dies mid-save (disk full, host OOM materializing
    # the clone, ...) the other ranks must not be left hanging in barrier()
    # until the NCCL watchdog kills them and buries the real traceback.
    try:
        if is_main_process():
            _write_hf_checkpoint(
                state={canonicalize_fsdp_key(k): v for k, v in full_state.items()},
                hf_config=fsdp_model.config,
                tokenizer=tokenizer,
                target=target,
                precision_dtype=precision_dtype,
                hadamard_config=hadamard_config,
                walo_transforms=walo_transforms,
            )
        del full_state
    finally:
        barrier()



def _save_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler_state: Dict[str, Any],
    epoch: int,
    global_step: int,
    save_path: str,
):
    if is_distributed():
        raise NotImplementedError(
            'Full-state-dict optimizer save/resume is not wired under FSDP. '
            'Use the HF checkpointer (callbacks.had_hf_checkpointer.save_folder) '
            'and re-launch from the resulting directory.',
        )
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state': scheduler_state,
            'epoch': epoch,
            'global_step': global_step,
            # T_x/T_w are non-persistent buffers (not in model_state_dict);
            # without this, resuming a '_fixed' run would re-calibrate under a
            # different transform basis than the optimizer state was trained on.
            'walo_transforms': collect_transforms(model),
        },
        save_path,
    )



def _load_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    load_path: str,
    strict_model_weights: bool,
    weights_only: bool = False,
) -> Tuple[int, int, Dict[str, Any]]:
    if is_distributed():
        raise NotImplementedError(
            'Resume (load_path) is not supported under FSDP. Either resume on '
            'a single GPU, or start a fresh multi-GPU run from the saved HF '
            'checkpoint by pointing model.pretrained_model_name_or_path at the '
            'checkpoint directory (optimizer state is not recoverable).',
        )
    if os.path.isdir(load_path):
        log.info(f'Loading HF checkpoint from {load_path}')
        loaded_model = AutoModelForCausalLM.from_pretrained(load_path, trust_remote_code=True)
        incompat = model.load_state_dict(loaded_model.state_dict(), strict=strict_model_weights)
        if incompat.missing_keys or incompat.unexpected_keys:
            log.warning(f'Incompatible keys while loading model: {incompat}')
        # The directory is a starting point whose kernel may differ from the
        # live one; strict sidecar validation only when both cache transforms.
        restore_sidecar_for_init(model, load_path)
        return 0, 0, {}

    if not os.path.isfile(load_path):
        raise FileNotFoundError(f'load_path not found: {load_path}')

    log.info(f'Loading training state from {load_path}')
    state = torch.load(load_path, map_location='cpu')
    model.load_state_dict(state['model_state_dict'], strict=strict_model_weights)
    saved_transforms = state.get('walo_transforms') or None
    if not weights_only:
        # A full resume continues the optimizer state trained in the saved
        # basis: every fixed-transform layer must get exactly its transforms
        # (shape-checked against the live kernel by restore_transforms).
        validate_sidecar_coverage(model, saved_transforms, f'{load_path} (walo_transforms)')
    restore_transforms(model, saved_transforms or {})
    if weights_only:
        # load_weights_only: start a fresh run from the checkpoint's weights,
        # discarding optimizer/scheduler state and the step counters.
        return 0, 0, {}
    if 'optimizer_state_dict' in state:
        optimizer.load_state_dict(state['optimizer_state_dict'])

    epoch = int(state.get('epoch', 0))
    global_step = int(state.get('global_step', 0))
    scheduler_state = state.get('scheduler_state', {})
    return epoch, global_step, scheduler_state


def _resume_position(start_epoch: int, global_step: int, steps_per_epoch: int) -> Tuple[int, int]:
    """(epoch to enter the training loop with, loader batches of that epoch to
    skip) for a resumed run.

    A checkpoint saves (epoch, global_step) possibly mid-epoch; the sampler
    replays the same shuffled order for a given epoch, so skipping the
    already-consumed batches resumes exactly where the run left off. A save at
    an epoch's last step records the *old* epoch number with the whole epoch
    consumed -- normalized here to (epoch + 1, 0). Restarting the epoch from
    batch 0 instead would retrain its head in the identical order and starve
    its tail before total_steps is reached."""
    done = global_step - start_epoch * steps_per_epoch
    if not 0 <= done <= steps_per_epoch:
        raise ValueError(
            f'Inconsistent training state: epoch={start_epoch}, global_step={global_step} '
            f'imply {done} batches into the epoch, but an epoch has {steps_per_epoch}.')
    if done == steps_per_epoch and global_step > 0:
        return start_epoch + 1, 0
    return start_epoch, done



def _build_lr_scheduler_lambda(
    scheduler_name: str,
    scheduler_config: Dict[str, Any],
    total_steps: int,
    steps_per_epoch: int,
):
    scheduler_name = scheduler_name.lower()

    if scheduler_name != 'linear_decay_with_warmup':
        raise ValueError(
            f'Unsupported scheduler for pure PyTorch loop: {scheduler_name}. Only linear_decay_with_warmup is currently supported.',
        )

    t_warmup = scheduler_config.get('t_warmup', '0ba')
    alpha_f = float(scheduler_config.get('alpha_f', 0.0))
    warmup_steps = _parse_time_to_batches(
        t_warmup,
        steps_per_epoch=steps_per_epoch,
        total_steps=total_steps,
    )
    warmup_steps = min(warmup_steps, total_steps)

    def lr_lambda(current_step: int) -> float:
        # composer's LinearWithWarmupScheduler evaluated at the number of
        # completed batches: factor 0 on the very first step, 1 at the end of
        # warmup, alpha_f reached only *after* the last step. Step-for-step
        # identical to the composer runs (no +1 shift).
        step = current_step
        if warmup_steps > 0 and step < warmup_steps:
            return float(step) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        decay_progress = (step - warmup_steps) / float(total_steps - warmup_steps)
        decay_progress = min(max(decay_progress, 0.0), 1.0)
        return alpha_f + (1.0 - alpha_f) * (1.0 - decay_progress)

    return lr_lambda



def _build_eval_loaders(
    eval_loader_config: Optional[Union[DictConfig, ListConfig]],
    tokenizer: PreTrainedTokenizerBase,
    device_eval_batch_size: int,
) -> List[Tuple[str, Iterable]]:
    if eval_loader_config is None:
        return []
    if not isinstance(eval_loader_config, ListConfig):
        eval_loader_config = [eval_loader_config]
    return [
        (
            loader_cfg.get('label', f'eval_{idx}'),
            build_dataloader(loader_cfg, tokenizer, device_eval_batch_size),
        )
        for idx, loader_cfg in enumerate(eval_loader_config)
    ]



def main(cfg: DictConfig) -> Dict[str, Any]:
    # Stand up the process group before anything touches CUDA, files, or
    # the HF hub cache — all of which can race across torchrun workers.
    init_distributed()

    warnings.filterwarnings(
        action='ignore',
        category=UserWarning,
        message='torch.distributed.*_base is a private function and will be deprecated.*',
    )

    validate_config(cfg)
    om.resolve(cfg)
    logged_cfg: DictConfig = copy.deepcopy(cfg)

    seed: int = pop_config(cfg, 'seed', must_exist=True)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    python_log_level: Optional[str] = pop_config(
        cfg,
        'python_log_level',
        must_exist=False,
        default_value='info',
    )
    if python_log_level is not None:
        logging.basicConfig(format='%(asctime)s: %(levelname)s: %(name)s: %(message)s')
        logging.getLogger(__name__).setLevel(python_log_level.upper())
        # the calibration's per-group progress/timing lines live in qllmt.nn.walo_calibration
        logging.getLogger('qllmt.nn.walo_calibration').setLevel(python_log_level.upper())
        logging.getLogger('qllmt.nn.roste_selection').setLevel(python_log_level.upper())

    configure_sdpa_backend(log)
    cfg = update_batch_size_info(cfg)
    logged_cfg.update(cfg, merge=True)

    model_config: DictConfig = pop_config(cfg, 'model', must_exist=True)
    tokenizer_config: Dict[str, Any] = pop_config(cfg, 'tokenizer', must_exist=True, convert=True)
    optimizer_config: Dict[str, Any] = pop_config(cfg, 'optimizer', must_exist=True, convert=True)
    scheduler_config: Dict[str, Any] = pop_config(cfg, 'scheduler', must_exist=True, convert=True)
    train_loader_config: DictConfig = pop_config(cfg, 'train_loader', must_exist=True)

    fsdp_config: Optional[Dict[str, Any]] = pop_config(
        cfg,
        'fsdp_config',
        must_exist=False,
        default_value=None,
        convert=True,
    )
    if is_distributed():
        if fsdp_config is None:
            raise ValueError(
                f'WORLD_SIZE={env_world_size()} but no fsdp_config provided. '
                'Add fsdp_config: { sharding_strategy, mixed_precision, ... } to your yaml.',
            )
        if cfg.get('save_folder', None):
            log_main(
                log.warning,
                'save_folder is set but raw training-state (optimizer/scheduler) '
                'checkpoints are NOT written under FSDP — only the HF checkpointer '
                '(callbacks.had_hf_checkpointer.save_folder) runs, and resume is '
                'not supported. A crashed run can only be restarted from the HF '
                'checkpoint weights.',
            )
    elif fsdp_config is not None:
        log_main(log.info, 'Ignoring fsdp_config: single-process run (WORLD_SIZE=1).')
        fsdp_config = None

    eval_loader_config: Optional[Union[DictConfig, ListConfig]] = pop_config(
        cfg,
        'eval_loader',
        must_exist=False,
        default_value=None,
    )


    logger_configs: Optional[DictConfig] = pop_config(
        cfg,
        'loggers',
        must_exist=False,
        default_value=None,
        convert=True,
    )
    callback_configs: Optional[DictConfig] = pop_config(
        cfg,
        'callbacks',
        must_exist=False,
        default_value=None,
        convert=True,
    )


    distill_config: Optional[Dict[str, Any]] = pop_config(
        cfg,
        'distill_config',
        must_exist=False,
        default_value=None,
        convert=True,
    )

    device_train_batch_size: int = pop_config(cfg, 'device_train_batch_size', must_exist=True)
    device_eval_batch_size: int = pop_config(cfg, 'device_eval_batch_size', must_exist=True)
    max_duration: Union[int, str] = pop_config(cfg, 'max_duration', must_exist=True)
    eval_interval: Union[int, str] = pop_config(cfg, 'eval_interval', default_value=1, must_exist=False)
    precision: str = pop_config(cfg, 'precision', must_exist=True)
    pop_config(cfg, 'max_seq_len', must_exist=True)

    run_name: str = pop_config(
        cfg,
        'run_name',
        must_exist=False,
        default_value=os.environ.get('RUN_NAME', 'llm'),
    )
    save_folder: Optional[str] = pop_config(cfg, 'save_folder', must_exist=False, default_value=None)
    save_filename: str = pop_config(
        cfg,
        'save_filename',
        must_exist=False,
        default_value='ep{epoch}-ba{batch}.pt',
    )
    save_latest_filename: str = pop_config(
        cfg,
        'save_latest_filename',
        must_exist=False,
        default_value='latest.pt',
    )
    save_interval: Union[str, int] = pop_config(
        cfg,
        'save_interval',
        must_exist=False,
        default_value='1000ba',
    )
    save_overwrite: bool = pop_config(cfg, 'save_overwrite', must_exist=False, default_value=False)

    log_to_console: bool = pop_config(cfg, 'log_to_console', must_exist=False, default_value=True)
    console_log_interval: Union[int, str] = pop_config(
        cfg,
        'console_log_interval',
        must_exist=False,
        default_value='1ba',
    )

    device_train_microbatch_size = pop_config(cfg, 'device_train_microbatch_size', must_exist=True)
    if isinstance(device_train_microbatch_size, str) or int(device_train_microbatch_size) < 1:
        # composer's 'auto' binary-searched the largest microbatch that fits in
        # memory; this loop does not, so accepting the string would silently
        # mean "one microbatch per step" (and likely OOM).
        raise ValueError(
            f"device_train_microbatch_size={device_train_microbatch_size!r} is not supported; "
            "pass a positive integer (composer-style 'auto' is not implemented).")
    device_train_microbatch_size = int(device_train_microbatch_size)
    train_subset_num_batches: int = pop_config(
        cfg,
        'train_subset_num_batches',
        must_exist=False,
        default_value=-1,
    )
    eval_subset_num_batches: int = pop_config(
        cfg,
        'eval_subset_num_batches',
        must_exist=False,
        default_value=-1,
    )
    eval_first: bool = pop_config(cfg, 'eval_first', must_exist=False, default_value=False)
    grad_clip_norm: Optional[float] = pop_config(
        cfg,
        'grad_clip_norm',
        must_exist=False,
        default_value=None,
    )

    load_path: Optional[str] = pop_config(cfg, 'load_path', must_exist=False, default_value=None)
    load_weights_only: bool = pop_config(cfg, 'load_weights_only', must_exist=False, default_value=False)
    load_strict_model_weights: bool = pop_config(
        cfg,
        'load_strict_model_weights',
        must_exist=False,
        default_value=True,
    )


    quant_config: Optional[Dict[str, Any]] = pop_config(
        cfg,
        'quant_config',
        must_exist=False,
        default_value=None,
        convert=True,
    )
    peft_config: Optional[Dict[str, Any]] = pop_config(
        cfg,
        'peft_config',
        must_exist=False,
        default_value=None,
        convert=True,
    )

    grad_ckpt: bool = model_config.get('gradient_checkpointing', False)
    # One knob at any world size: model.gradient_checkpointing drives FSDP's
    # activation checkpointing too (single-GPU runs use HF's
    # gradient_checkpointing_enable; FSDP wraps the layers itself). The YAML
    # can still force it on independently via fsdp_config.
    if grad_ckpt and is_distributed() and fsdp_config is not None:
        fsdp_config['activation_checkpointing'] = True
    fsdp_act_ckpt: bool = bool(
        is_distributed() and (fsdp_config or {}).get('activation_checkpointing', False),
    )
    if grad_ckpt or fsdp_act_ckpt:
        kernel = (quant_config or {}).get('kernel', 'base')
        spec = parse_kernel_name(kernel) if kernel.startswith('fwdwalo') else None
        if spec is not None and spec.is_wush and not spec.fixed:
            raise ValueError(
                f'gradient_checkpointing=True is incompatible with kernel={kernel!r}: '
                'non-"_fixed" WUSH/WWUSH kernels recompute T_x/T_w every forward, '
                'which diverges across gradient-checkpointing\'s forward recomputation '
                '(this applies equally to fsdp_config.activation_checkpointing). '
                'Use a "_fixed" kernel (e.g. fwdwalo_WUSHG16_fixed_nvfp) or disable '
                'activation/gradient checkpointing.',
            )

    pop_config(cfg, 'model_name_or_path', must_exist=False)
    pop_config(cfg, 'global_seed', must_exist=False)
    pop_config(cfg, 'global_train_batch_size', must_exist=False)

    for key in cfg:
        warnings.warn(f'Unused parameter {key} found in cfg.')

    use_wandb = bool(logger_configs and 'wandb' in logger_configs) and is_main_process()
    wandb_run = None
    if use_wandb:
        try:
            import wandb

            wandb_cfg = logger_configs.get('wandb', {}) if logger_configs else {}
            wandb_run = wandb.init(name=run_name, config=om.to_container(logged_cfg, resolve=True), **wandb_cfg)
        except Exception as exc:
            log.warning(f'Failed to initialize wandb logger, continuing without wandb: {exc}')

    tokenizer_name = tokenizer_config['name']
    tokenizer_kwargs = tokenizer_config.get('kwargs', {})
    if is_distributed():
        # Rank-0-first load avoids llmfoundry's signal-file race under torchrun.
        tokenizer = load_hf_tokenizer_distributed(tokenizer_name, tokenizer_kwargs)
    else:
        tokenizer = build_tokenizer(tokenizer_name, tokenizer_kwargs)

    log_main(log.info, 'Building train loader...')
    train_loader = build_dataloader(train_loader_config, tokenizer, device_train_batch_size, seed=seed)

    log_main(log.info, 'Building eval loaders...')
    eval_loaders = _build_eval_loaders(eval_loader_config, tokenizer, device_eval_batch_size)

    log_main(log.info, 'Building model...')
    model = build_model(
        model_config=model_config,
        tokenizer=tokenizer,
        peft_config=peft_config,
        quant_config=quant_config,
    )
    device = local_device()
    cfg_dtype = dtype_from_str(model_config.get('dtype', None))

    teacher: Optional[torch.nn.Module] = None
    distill_temperature: float = 1.0
    if distill_config is not None and distill_config.get('enabled', False):
        teacher = build_teacher(
            teacher_path=distill_config.get('teacher_path', None),
            dtype=cfg_dtype,
        )
        student_vocab = getattr(getattr(model, 'config', None), 'vocab_size', None)
        teacher_vocab = getattr(getattr(teacher, 'config', None), 'vocab_size', None)
        if student_vocab is not None and teacher_vocab is not None and student_vocab != teacher_vocab:
            raise ValueError(
                f'Teacher vocab_size={teacher_vocab} does not match student vocab_size={student_vocab}. '
                'Teacher and student must share a tokenizer.',
            )
        distill_temperature = float(distill_config.get('temperature', 1.0))
        if distill_temperature <= 0:
            raise ValueError(
                f'distill_config.temperature must be > 0, got {distill_temperature} '
                '(it divides the logits; 0 would silently produce NaN losses).',
            )
        if distill_config.get('freeze_non_quantized', False):
            # QAD recipe from QUASAR (arXiv 2608.13966): train only the
            # quantized linears; embeddings, lm_head, and norms stay frozen to
            # prevent student drift. Must run before the FSDP wrap so the flat
            # params record the requires_grad split (use_orig_params=True).
            trainable = 0
            for p in model.parameters():
                p.requires_grad_(False)
            for m in model.modules():
                if isinstance(m, (WaloLinear, SimulatedTwistFormerLinear)):
                    m.weight.requires_grad_(True)
                    trainable += 1
            if trainable == 0:
                raise ValueError(
                    'distill_config.freeze_non_quantized=true but the model has '
                    'no quantized (WaloLinear) layers — nothing would train. '
                    'Use a fwdwalo/simulated quant_config.kernel, or drop the flag.',
                )
            log_main(log.info, f'freeze_non_quantized: training only {trainable} quantized linears')

    # FlatQuant baseline: the transforms + clipping ratios are calibrated
    # offline (flatquant_calibrate.py) and installed here, before the FSDP
    # wrap (every rank loads the same file), then stay fixed.
    _load_flatquant(model, quant_config)

    if is_distributed():
        if peft_config is not None:
            # The FSDP HF-checkpoint writer gathers the PEFT-prefixed state
            # dict (base_model.model....lora_A....) and would match ~zero keys
            # against the plain clone it saves from — the run's only
            # checkpoint would be meta-tensor garbage. Refuse up front.
            raise ValueError(
                'peft_config is not supported with multi-GPU (FSDP) training: '
                'PEFT checkpoints cannot be saved from an FSDP-wrapped model yet. '
                'Run PEFT training on a single GPU, or drop peft_config.',
            )
        if uncalibrated_fixed_wush_modules(model) or unselected_roste_modules(model):
            # Data-parallel WUSH calibration (or RoSTE selection) on full per-rank replicas, BEFORE
            # the FSDP wrap (plain modules: early exit per group, no per-forward
            # all-gathers, microbatches merged beyond the loader batch) — ~10x
            # faster than calibrating the sharded model. The bf16 replica fits
            # comfortably next to the shards FSDP builds from it; resume
            # (load_path) is not supported under FSDP, so start_epoch is 0.
            model.to(device)
            _calibrate_fixed_wush(
                model, train_loader, quant_config, device_train_microbatch_size,
                device_train_batch_size, device, precision, 0, pad_token_id=tokenizer.pad_token_id)
            model.train()   # (re)evicts the eval-mode weight cache before the wrap
        log_main(log.info, f'FSDP wrap on world size {env_world_size()}...')
        model_dtype = cfg_dtype or torch.bfloat16
        model = wrap_model_with_fsdp(
            model,
            fsdp_config=fsdp_config,
            local_rank=env_local_rank(),
            model_dtype=model_dtype,
        )
        _disable_frozen_weight_cache(model)
        if teacher is not None:
            # inference_only: no activation checkpointing (no backward to
            # save) and a sharding strategy that reshards after forward — see
            # qllmt.fsdp_wrap._INFERENCE_SHARDING_STRATEGY.
            teacher = wrap_model_with_fsdp(
                teacher,
                fsdp_config=fsdp_config,
                local_rank=env_local_rank(),
                model_dtype=model_dtype,
                inference_only=True,
            )
        log_main(log.info, 'FSDP wrap complete.')
    else:
        model.to(device)
        if teacher is not None:
            teacher.to(device)

    teacher_is_fsdp = teacher is not None and is_distributed()
    if teacher is not None:
        # Permanently-eval teacher: the cache would hold a dequantized bf16 copy
        # of every wrapped weight forever (~1x its linear-weight footprint on a
        # single GPU, the *unsharded* weight per rank under FSDP).
        _disable_frozen_weight_cache(teacher)

    if grad_ckpt and not is_distributed():
        # Under FSDP, grad_ckpt was folded into fsdp_config.activation_checkpointing
        # above and applied by wrap_model_with_fsdp.
        log.info('Enabling gradient checkpointing (use_reentrant=False)')
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={'use_reentrant': False},
        )

    optimizer_name: str = optimizer_config.pop('name')
    optimizer = build_optimizer(model, optimizer_name, optimizer_config)

    try:
        steps_per_epoch = len(train_loader)
    except TypeError as exc:
        raise ValueError('Train loader must be finite and implement __len__ for this simple loop.') from exc
    if steps_per_epoch == 0:
        raise ValueError(
            'Train loader is empty (0 batches). Check the dataset split and that '
            'global_train_batch_size does not exceed the dataset size (drop_last '
            'discards a final partial batch).')
    if train_subset_num_batches > 0:
        # As in composer, an epoch is the batches actually consumed.
        steps_per_epoch = min(steps_per_epoch, train_subset_num_batches)

    total_steps = _parse_time_to_batches(max_duration, steps_per_epoch=steps_per_epoch)
    if total_steps < 1:
        raise ValueError(f'max_duration={max_duration!r} resolves to {total_steps} optimizer steps')

    def _interval(value):
        # 0 / sub-step intervals mean "every step"; an interval of 0 would be a
        # modulo-by-zero below.
        return max(1, _parse_time_to_batches(value, steps_per_epoch=steps_per_epoch, total_steps=total_steps))

    eval_every = _interval(eval_interval)
    save_every = _interval(save_interval)
    log_every = _interval(console_log_interval)

    scheduler_name = scheduler_config.pop('name')
    lr_lambda = _build_lr_scheduler_lambda(
        scheduler_name,
        scheduler_config,
        total_steps=total_steps,
        steps_per_epoch=steps_per_epoch,
    )
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    had_hf_cfg = callback_configs.get('had_hf_checkpointer', {}) if callback_configs else {}
    had_hf_save_folder = had_hf_cfg.get('save_folder', None)
    had_hf_precision = had_hf_cfg.get('precision', None)
    had_hf_interval = had_hf_cfg.get('save_interval', '1dur')
    had_hf_every = _interval(had_hf_interval)

    start_epoch = 0
    global_step = 0
    resume_skip_batches = 0
    scheduler_state: Dict[str, Any] = {}
    if load_path:
        start_epoch, global_step, scheduler_state = _load_training_state(
            model,
            optimizer,
            load_path,
            strict_model_weights=load_strict_model_weights,
            weights_only=load_weights_only,
        )
        if scheduler_state:
            lr_scheduler.load_state_dict(scheduler_state)
        start_epoch, resume_skip_batches = _resume_position(start_epoch, global_step, steps_per_epoch)
        if resume_skip_batches:
            log.info(f'Resuming mid-epoch: skipping the first {resume_skip_batches} '
                     f'batches of epoch {start_epoch} (same sampler order)')

    model.train()
    microbatch_size = device_train_microbatch_size
    # default on: pure efficiency (see _trim_to_real_span); off reproduces the
    # exact kernel path of runs before 2026-09-16
    trim_microbatch_padding = bool(pop_config(cfg, 'trim_microbatch_padding', must_exist=False, default_value=True))
    if trim_microbatch_padding:
        log_main(log.info, 'trim_microbatch_padding=true: each microbatch is cut to its rows\' real span before the forward')

    # Sequential WUSH calibration over the first training sequences (see
    # qllmt/nn/walo_calibration.py). Required whenever a `_fixed` WUSH layer is
    # still uncalibrated, i.e. not on resume with restored transforms. Under
    # torchrun this already ran on the pre-wrap replicas (see the FSDP branch
    # above), so it is a no-op here.
    if uncalibrated_fixed_wush_modules(model) or unselected_roste_modules(model):
        _calibrate_fixed_wush(
            model, train_loader, quant_config, microbatch_size, device_train_batch_size,
            device, precision, start_epoch, pad_token_id=tokenizer.pad_token_id)

    if eval_first and eval_loaders and global_step == 0:
        eval_metrics = _run_eval(model, eval_loaders, device, precision, eval_subset_num_batches)
        if log_to_console and is_main_process():
            log.info(f'[eval@start] {eval_metrics}')
        if wandb_run is not None:
            wandb_run.log({**eval_metrics, 'step': global_step})

    # 'amp' autocasts to fp16 (see _autocast_context), so it needs loss scaling too.
    scaler_enabled = device.type == 'cuda' and ('fp16' in precision.lower() or precision.lower() == 'amp')
    if is_distributed():
        # The plain GradScaler checks found_inf per rank with no all-reduce:
        # under FSDP one rank can skip optimizer.step() while the others step,
        # silently desyncing parameters. ShardedGradScaler adds the sync.
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
        scaler = ShardedGradScaler(enabled=scaler_enabled)
    else:
        scaler = torch.amp.GradScaler(enabled=scaler_enabled)

    start_time = time.time()
    epoch = start_epoch

    while global_step < total_steps:
        _set_sampler_epoch(train_loader, epoch)
        for batch_idx, batch in enumerate(train_loader):
            if train_subset_num_batches > 0 and batch_idx >= train_subset_num_batches:
                break
            if global_step >= total_steps:
                break
            if resume_skip_batches > 0:
                # Mid-epoch resume: consume the already-trained batches of this
                # epoch without training (same sampler epoch -> same order).
                resume_skip_batches -= 1
                continue

            optimizer.zero_grad(set_to_none=True)
            # One H2D copy per step: slicing microbatches off the device tensor
            # yields free views, while per-microbatch copies of unpinned CPU
            # slices are synchronous transfers.
            batch = _move_batch_to_device(batch, device)
            microbatches = list(_iter_microbatches(batch, microbatch_size))
            if trim_microbatch_padding:
                # the loader trims to the longest sequence of the device batch;
                # each microbatch is trimmed again to its own longest row
                microbatches = [_trim_to_real_span(m) for m in microbatches]
            micro_weights = _microbatch_weights(microbatches)

            # Accumulate the loss on-device; a per-microbatch .item() would sync
            # the GPU before backward is even queued.
            # Under FSDP every microbatch backward reduce-scatters gradients
            # (no model.no_sync() around the non-final microbatches). This is
            # deliberate: no_sync accumulates *unsharded* gradients on every
            # rank, trading N_microbatch x gradient communication for a full
            # gradient copy per rank — the wrong trade at 8B on 80 GB cards.
            step_loss_t: Optional[torch.Tensor] = None
            for micro, micro_weight in zip(microbatches, micro_weights):
                # WUSH calibration (student and teacher) excludes padding via the token mask.
                with _autocast_context(precision, device), token_mask(micro.get('attention_mask')):
                    if teacher is not None:
                        # Drop labels from the forward: HF would compute a CE
                        # loss on them, but distillation uses only logits.
                        labels = micro['labels']
                        fwd_inputs = {k: v for k, v in micro.items() if k != 'labels'}
                        # Teacher first: run its FSDP-allgathered forward while
                        # only the microbatch is live, not alongside the
                        # student's full autograd activation stash + logits —
                        # several GB lower peak per rank, same math.
                        with torch.no_grad():
                            teacher_logits = teacher(**fwd_inputs).logits
                        if teacher_is_fsdp:
                            reshard_fsdp_root_after_forward(teacher)
                        outputs = model(**fwd_inputs)
                        loss = _distillation_loss(
                            outputs.logits,
                            teacher_logits,
                            labels,
                            temperature=distill_temperature,
                        ) * micro_weight
                        # Free the full-vocab [B, T, V] logits before backward;
                        # keeping them referenced inflates backward's peak
                        # memory (~GBs per microbatch at 128k vocab).
                        del outputs, teacher_logits
                    else:
                        outputs = model(**micro)
                        loss = _extract_loss(outputs) * micro_weight
                        # Same as the distillation branch: release the [B, T, V]
                        # logits before backward. At seq 18432 and Qwen3's 152k
                        # vocab they are ~5 GiB of bf16 that backward never reads,
                        # the margin a 46 GB card was short by.
                        del outputs

                step_loss_t = loss.detach() if step_loss_t is None else step_loss_t + loss.detach()
                if scaler_enabled:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

            is_log_step = ((global_step + 1) % log_every == 0) or (global_step == 0)

            if scaler_enabled:
                # Unscale before reading grad stats so values are in true units.
                scaler.unscale_(optimizer)

            # Grad stats and the loss sync are only paid on log steps.
            max_linear_grad_norm = _max_linear_grad_norm(model) if is_log_step else 0.0
            step_loss = float(step_loss_t.item()) if (is_log_step and step_loss_t is not None) else 0.0

            if grad_clip_norm is not None:
                if is_distributed():
                    # FSDP shards parameters, so torch.nn.utils.clip_grad_norm_
                    # would clip against each rank's local-shard norm; FSDP's
                    # own method all-reduces the global norm first.
                    model.clip_grad_norm_(float(grad_clip_norm))
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))

            lr = float(optimizer.param_groups[0]['lr'])  # the LR this step used
            if scaler_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            lr_scheduler.step()
            global_step += 1

            # Only pay the loss all-reduce on log steps; max_linear_grad_norm
            # stays rank-local (FSDP shards weights so it's a local-shard view).
            logged_loss = reduce_mean(step_loss) if is_log_step and is_distributed() else step_loss

            if log_to_console and is_log_step and is_main_process():
                elapsed = time.time() - start_time
                msg = (
                    f'step={global_step}/{total_steps} '
                    f'epoch={epoch} '
                    f'loss={logged_loss:.6f} '
                    f'max_linear_grad_norm={max_linear_grad_norm:.6f} '
                    f'lr={lr:.8e} '
                    f'elapsed={elapsed:.1f}s'
                )
                log.info(msg)

            if wandb_run is not None and is_log_step:
                # KL·T² and CE are different objectives; keep them under
                # distinct keys so cross-run wandb comparisons stay honest.
                train_loss_key = 'train/distill_kl' if teacher is not None else 'train/loss'
                wandb_run.log(
                    {
                        train_loss_key: logged_loss,
                        'train/lr': lr,
                        'train/max_linear_grad_norm': max_linear_grad_norm,
                        'step': global_step,
                    },
                    step=global_step,
                )

            if eval_loaders and (global_step % eval_every == 0 or global_step == total_steps):
                eval_metrics = _run_eval(model, eval_loaders, device, precision, eval_subset_num_batches)
                if log_to_console and is_main_process():
                    log.info(f'[eval@{global_step}] {eval_metrics}')
                if wandb_run is not None:
                    wandb_run.log({**eval_metrics, 'step': global_step}, step=global_step)

            should_save = (global_step % save_every == 0) or (global_step == total_steps)
            # Under FSDP we only support the HF (had_hf_checkpointer) path; the
            # raw training-state save would need FSDP optimizer-state gather.
            if save_folder and should_save and not is_distributed():
                Path(save_folder).mkdir(parents=True, exist_ok=True)
                if save_overwrite:
                    checkpoint_name = save_latest_filename
                else:
                    checkpoint_name = save_filename.format(epoch=epoch, batch=global_step)
                ckpt_path = str(Path(save_folder) / checkpoint_name)
                _save_training_state(
                    model,
                    optimizer,
                    lr_scheduler.state_dict(),
                    epoch=epoch,
                    global_step=global_step,
                    save_path=ckpt_path,
                )

            should_save_hf = had_hf_save_folder and (
                (global_step % had_hf_every == 0) or (global_step == total_steps)
            )
            if should_save_hf:
                save_dir = str(Path(had_hf_save_folder) / f'step_{global_step}')
                _save_hf_checkpoint(
                    model=model,
                    tokenizer=tokenizer,
                    save_dir=save_dir,
                    precision_dtype=had_hf_precision,
                )

        epoch += 1

    if wandb_run is not None:
        wandb_run.finish()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    log_main(log.info, 'Done.')
    shutdown_distributed()
    return {
        'run_name': run_name,
        'global_step': global_step,
        'total_steps': total_steps,
    }


def dist_env_world_size_for_exit() -> int:
    """WORLD_SIZE as torchrun set it (the process group is gone by exit time)."""
    try:
        return int(os.environ.get('WORLD_SIZE', '1'))
    except ValueError:
        return 1


if __name__ == '__main__':
    # Any number of leading yaml files (merged left to right, later files win)
    # followed by dotted key=value overrides.
    args = sys.argv[1:]
    yaml_paths = []
    while args and args[0].endswith(('.yaml', '.yml')):
        yaml_paths.append(args.pop(0))
    if not yaml_paths:
        raise SystemExit('usage: train.py <config.yaml> [more.yaml ...] [key=value ...]')

    om.clear_resolver('oc.env')

    cfg = om.merge(*[om.load(p) for p in yaml_paths], om.from_cli(args))
    om.resolve(cfg)
    assert isinstance(cfg, DictConfig)
    main(cfg)
    # Skip interpreter teardown under torchrun: one rank of a finished run
    # (1761620_3, 2026-09-23) segfaulted in the CUDA/NCCL destructors AFTER
    # 'Done.', torchrun returned non-zero, and the launcher's set -e dropped a
    # complete 7.5 h checkpoint. Everything is saved and the process group is
    # already destroyed by this point; there is nothing left to tear down.
    if dist_env_world_size_for_exit() > 1:
        logging.shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)
