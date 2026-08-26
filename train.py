import collections.abc
import copy
import gc
import json
import logging
import math
import os
import sys
import time
import warnings
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import torch
from omegaconf import DictConfig, ListConfig
from omegaconf import OmegaConf as om
from transformers import AutoModelForCausalLM, PreTrainedTokenizerBase

from checkpointer import find_hadamard_config
from dataloader_utils import build_dataloader
from llmfoundry_utils import (
    build_optimizer,
    build_tokenizer,
    dtype_from_str,
    pop_config,
    update_batch_size_info,
)
from qllmt.nn import wrap_model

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

    model = AutoModelForCausalLM.from_pretrained(
        model_config.pretrained_model_name_or_path,
        device_map='cpu',
        torch_dtype=dtype,
        trust_remote_code=True,
        use_cache=False,
        attn_implementation='sdpa',
    )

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
        kernel = quant_config['kernel']
        log.info(f'Wrapping model with kernel={kernel}')
        wrap_model(model, quant_config)

    tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    return model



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
                    outputs = model(**batch)
                    loss = _extract_loss(outputs)
                # HF's loss is a mean over the batch's valid (shifted) label
                # positions; weight by that count so short/padded batches don't
                # count as much as full ones (matches composer's token-weighted
                # LanguageCrossEntropy). Accumulate on-device; a per-batch
                # .item() would sync the GPU once per eval batch.
                labels = batch.get('labels') if isinstance(batch, dict) else None
                if isinstance(labels, torch.Tensor):
                    n_tokens = (labels[..., 1:] != -100).sum().float()
                else:
                    n_tokens = torch.ones((), device=device)
                weighted = loss.detach().float() * n_tokens
                total_loss = weighted if total_loss is None else total_loss + weighted
                total_tokens = n_tokens if total_tokens is None else total_tokens + n_tokens

            if total_loss is None:
                results[f'{label}/loss'] = float('nan')
                results[f'{label}/perplexity'] = float('nan')
            else:
                # One host sync per loader.
                avg_loss = float(total_loss.item()) / max(float(total_tokens.item()), 1.0)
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
):
    """Materialize `state` into a fresh HF model on the meta device and write
    the checkpoint (+ tokenizer, hadamard_config.json). The state uses plain
    HF keys (the wrapped linears' state_dict matches nn.Linear's), so the
    clone needs no wrapping. Mirrors HALO's HadHFCheckpointer, which also
    wrote a copy and never touched the live model."""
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
        with open(target / 'hadamard_config.json', 'w') as f:
            json.dump(hadamard_config, f)


def _save_hf_checkpoint(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    save_dir: str,
    precision_dtype: Optional[str] = None,
):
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
            with open(target / 'hadamard_config.json', 'w') as f:
                json.dump(hadamard_config, f)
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
    )


def _save_training_state(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler_state: Dict[str, Any],
    epoch: int,
    global_step: int,
    save_path: str,
):
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state': scheduler_state,
            'epoch': epoch,
            'global_step': global_step,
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
    if os.path.isdir(load_path):
        log.info(f'Loading HF checkpoint from {load_path}')
        loaded_model = AutoModelForCausalLM.from_pretrained(load_path, trust_remote_code=True)
        incompat = model.load_state_dict(loaded_model.state_dict(), strict=strict_model_weights)
        if incompat.missing_keys or incompat.unexpected_keys:
            log.warning(f'Incompatible keys while loading model: {incompat}')
        return 0, 0, {}

    if not os.path.isfile(load_path):
        raise FileNotFoundError(f'load_path not found: {load_path}')

    log.info(f'Loading training state from {load_path}')
    state = torch.load(load_path, map_location='cpu')
    model.load_state_dict(state['model_state_dict'], strict=strict_model_weights)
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
    if fsdp_config is not None:
        warnings.warn('Ignoring fsdp_config: running single-process PyTorch training loop (no DDP/FSDP).')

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

    pop_config(cfg, 'model_name_or_path', must_exist=False)
    pop_config(cfg, 'global_seed', must_exist=False)
    pop_config(cfg, 'global_train_batch_size', must_exist=False)

    for key in cfg:
        warnings.warn(f'Unused parameter {key} found in cfg.')

    use_wandb = bool(logger_configs and 'wandb' in logger_configs)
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
    tokenizer = build_tokenizer(tokenizer_name, tokenizer_kwargs)

    log.info('Building train loader...')
    train_loader = build_dataloader(train_loader_config, tokenizer, device_train_batch_size, seed=seed)

    log.info('Building eval loaders...')
    eval_loaders = _build_eval_loaders(eval_loader_config, tokenizer, device_eval_batch_size)

    log.info('Building model...')
    model = build_model(
        model_config=model_config,
        tokenizer=tokenizer,
        peft_config=peft_config,
        quant_config=quant_config,
    )
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)

    if grad_ckpt:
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

    if eval_first and eval_loaders and global_step == 0:
        eval_metrics = _run_eval(model, eval_loaders, device, precision, eval_subset_num_batches)
        if log_to_console:
            log.info(f'[eval@start] {eval_metrics}')
        if wandb_run is not None:
            wandb_run.log({**eval_metrics, 'step': global_step})

    # 'amp' autocasts to fp16 (see _autocast_context), so it needs loss scaling too.
    scaler_enabled = device.type == 'cuda' and ('fp16' in precision.lower() or precision.lower() == 'amp')
    scaler = torch.amp.GradScaler(enabled=scaler_enabled)

    microbatch_size = device_train_microbatch_size

    start_time = time.time()
    epoch = start_epoch

    while global_step < total_steps:
        # The finetuning dataloader shuffles through a DistributedSampler even
        # at WORLD_SIZE=1; without set_epoch every epoch replays the same order
        # (composer's Trainer called this at every epoch start).
        sampler = getattr(train_loader, 'sampler', None)
        if sampler is not None and hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)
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
            micro_weights = _microbatch_weights(microbatches)

            # Accumulate the loss on-device; a per-microbatch .item() would sync
            # the GPU before backward is even queued.
            step_loss_t: Optional[torch.Tensor] = None
            for micro, micro_weight in zip(microbatches, micro_weights):
                with _autocast_context(precision, device):
                    outputs = model(**micro)
                    loss = _extract_loss(outputs) * micro_weight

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

            lr = float(optimizer.param_groups[0]['lr'])  # the LR this step used
            if scaler_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            lr_scheduler.step()
            global_step += 1

            if log_to_console and is_log_step:
                elapsed = time.time() - start_time
                msg = (
                    f'step={global_step}/{total_steps} '
                    f'epoch={epoch} '
                    f'loss={step_loss:.6f} '
                    f'max_linear_grad_norm={max_linear_grad_norm:.6f} '
                    f'lr={lr:.8e} '
                    f'elapsed={elapsed:.1f}s'
                )
                log.info(msg)

            if wandb_run is not None and is_log_step:
                wandb_run.log(
                    {
                        'train/loss': step_loss,
                        'train/lr': lr,
                        'train/max_linear_grad_norm': max_linear_grad_norm,
                        'step': global_step,
                    },
                    step=global_step,
                )

            if eval_loaders and (global_step % eval_every == 0 or global_step == total_steps):
                eval_metrics = _run_eval(model, eval_loaders, device, precision, eval_subset_num_batches)
                if log_to_console:
                    log.info(f'[eval@{global_step}] {eval_metrics}')
                if wandb_run is not None:
                    wandb_run.log({**eval_metrics, 'step': global_step}, step=global_step)

            should_save = (global_step % save_every == 0) or (global_step == total_steps)
            if save_folder and should_save:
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

    log.info('Done.')
    return {
        'run_name': run_name,
        'global_step': global_step,
        'total_steps': total_steps,
    }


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
