# Helpers vendored (and simplified) from llm-foundry/composer so train.py does
# not depend on either at import time.

import logging
import os
from typing import Any, Dict, List, Tuple, Union

import torch
from omegaconf import DictConfig, ListConfig
from omegaconf import OmegaConf as om
from transformers import AutoTokenizer, PreTrainedTokenizerBase

log = logging.getLogger(__name__)

_DTYPE_ALIASES = {'bf16': 'bfloat16', 'fp16': 'float16', 'fp32': 'float32'}


def configure_sdpa_backend(log: logging.Logger) -> None:
    """Optionally override torch's scaled_dot_product_attention backend.
    WALO_SDPA=stock (default) | cudnn | flash. 'auto' is accepted as 'stock'.

    Probed 2026-09-16 on B200 (torch 2.10+cu128): the isolated SDPA op runs
    3x faster under cuDNN than the stock flash pick, but inside the HF
    Qwen3 forward the cuDNN backend rejects the call and torch falls to the
    unfused math kernel — 7x slower and twice the memory (an 18k-token rank
    OOMed). So the default leaves the dispatcher alone; the env knob is kept
    for controlled experiments. What does matter on this GPU is avoiding an
    explicit padding mask (2.5x per sequence): see train.py's
    trim_microbatch_padding."""
    mode = os.environ.get('WALO_SDPA', 'stock').lower()
    if mode == 'auto':
        mode = 'stock'
    if not torch.cuda.is_available() or mode == 'stock':
        return
    cuda = torch.backends.cuda
    if mode == 'cudnn':
        cuda.enable_flash_sdp(False); cuda.enable_mem_efficient_sdp(False); cuda.enable_cudnn_sdp(True)
    elif mode == 'flash':
        cuda.enable_cudnn_sdp(False); cuda.enable_mem_efficient_sdp(False); cuda.enable_flash_sdp(True)
    else:
        raise ValueError(f'WALO_SDPA={mode!r}: expected stock|cudnn|flash')
    cap = torch.cuda.get_device_capability()
    log.info(f'SDPA backend forced: {mode} (WALO_SDPA={os.environ.get("WALO_SDPA")}, sm_{cap[0]}{cap[1]})')


def dtype_from_str(dtype_name):
    """'bfloat16'/'bf16'/... -> torch dtype (None passes through). Shared by
    train.py and eval.py so both accept the same precision vocabulary (a
    silent fp32 fallback here would corrupt quantization-eval comparisons)."""
    if dtype_name is None:
        return None
    dtype_name = _DTYPE_ALIASES.get(dtype_name, dtype_name)
    resolved = getattr(torch, dtype_name, None)
    if not isinstance(resolved, torch.dtype):
        raise ValueError(f'Invalid dtype: {dtype_name}')
    return resolved



from qllmt.distributed import env_world_size as get_world_size


def calculate_batch_size_info(
    global_batch_size: int,
    device_microbatch_size: int,
) -> Tuple[int, int]:
    world_size = get_world_size()
    if global_batch_size is None:
        raise ValueError(
            'global_train_batch_size is not set. configs/base.yaml leaves it '
            'blank on purpose; pass it explicitly, e.g. global_train_batch_size=128.',
        )
    if global_batch_size % world_size != 0:
        raise ValueError(
            f'Global batch size {global_batch_size} is not divisible by {world_size} '
            'as a result, the batch size would be truncated, please adjust `global_batch_size` '
            f'to be divisible by world size, {world_size}.',
        )
    device_batch_size = global_batch_size // world_size
    if isinstance(device_microbatch_size, int) and device_microbatch_size > device_batch_size:
        log.warning(
            f'device_microbatch_size > device_batch_size, '
            f'will be reduced from {device_microbatch_size} -> {device_batch_size}.',
        )
        device_microbatch_size = device_batch_size

    return device_batch_size, device_microbatch_size


def update_batch_size_info(cfg: DictConfig) -> DictConfig:
    device_train_batch_size, device_train_microbatch_size = calculate_batch_size_info(
        cfg.global_train_batch_size,
        cfg.device_train_microbatch_size,
    )
    cfg.device_train_batch_size = device_train_batch_size
    cfg.device_train_microbatch_size = device_train_microbatch_size
    # Safely set `device_eval_batch_size` if not provided by user
    if 'device_eval_batch_size' not in cfg:
        cfg.device_eval_batch_size = cfg.device_train_microbatch_size
    return cfg


def pop_config(
    cfg: DictConfig,
    key: str,
    must_exist: bool = True,
    default_value: Any = None,
    convert: bool = False,
) -> Any:
    """Pop a value from the main config file and return it.

    If the key does not exist, return the default_value or raise a RuntimeError
    depending on the must_exist flag. If the convert flag is set to True, then
    we will convert the value to a python object using OmegaConf.to_container.
    """
    value = cfg.pop(key, None)
    if value is not None and convert:
        if not isinstance(value,
                          DictConfig) and not isinstance(value, ListConfig):
            raise ValueError(
                f'The key {key} has a value of type {type(value)} that cannot be \
                            converted to a dict or list. Please check your yaml.',
            )
        return om.to_container(value)
    elif value is not None:
        return value
    elif must_exist:
        raise NameError(
            f'The {key} parameter is missing and must exist for execution. Please check your yaml.',
        )
    else:
        return default_value


def build_tokenizer(
    tokenizer_name: str,
    tokenizer_kwargs: Dict[str, Any],
) -> PreTrainedTokenizerBase:
    os.environ['TRANSFORMERS_NO_ADVISORY_WARNINGS'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'

    if tokenizer_name.startswith('tiktoken'):
        from llmfoundry.tokenizers.tiktoken import TiktokenTokenizerWrapper
        tokenizer = TiktokenTokenizerWrapper(**tokenizer_kwargs)
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            **tokenizer_kwargs,
        )

        # HuggingFace does not respect the model_max_length kwarg, and overrides it with
        # min(kwargs['model_max_length'], original_config['model_max_length']), so we
        # explicitly set it here
        tokenizer.model_max_length = tokenizer_kwargs.get(
            'model_max_length',
            int(1e30),
        )

    if not hasattr(tokenizer, 'eos_token') or tokenizer.eos_token is None:
        raise ValueError(
            f'The tokenizer {tokenizer_name} must have an eos_token.',
        )

    return tokenizer


class DecoupledAdamW(torch.optim.AdamW):
    """composer.optim.DecoupledAdamW semantics (what HALO's configs mean by
    `decoupled_adamw`): weight decay is applied as
        p *= 1 - (lr / initial_lr) * weight_decay
    i.e. scaled only by the LR *schedule*, not by the LR magnitude. torch's
    AdamW uses p *= 1 - lr * weight_decay, which at lr=1e-5 is five orders of
    magnitude weaker regularisation under the same config value. Adam moments
    are torch's (fp32 state)."""

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0):
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=0.0)
        for group in self.param_groups:
            group['decoupled_weight_decay'] = float(weight_decay)
            group.setdefault('initial_lr', group['lr'])

    @torch.no_grad()
    def step(self, closure=None):
        for group in self.param_groups:
            weight_decay = group.get('decoupled_weight_decay', 0.0)
            if weight_decay == 0.0:
                continue
            initial_lr = group.get('initial_lr', None)
            decay_factor = (group['lr'] / initial_lr) if initial_lr else 1.0
            for p in group['params']:
                if p.grad is not None:
                    p.mul_(1.0 - decay_factor * weight_decay)
        return super().step(closure)


def build_optimizer(
    model: torch.nn.Module,
    optimizer_name: str,
    optimizer_config: Dict[str, Any],
) -> torch.optim.Optimizer:
    name = optimizer_name.lower().replace('-', '_')
    cfg = dict(optimizer_config)

    if 'lr' not in cfg:
        raise ValueError('Optimizer config must include `lr`.')

    lr = float(cfg.pop('lr'))
    betas = tuple(cfg.pop('betas', (0.9, 0.999)))
    eps = float(cfg.pop('eps', 1e-8))
    weight_decay = float(cfg.pop('weight_decay', 0.0))

    # llm-foundry's build_optimizer passed model.parameters() as one group:
    # every parameter (norms and biases included) is decayed.
    if name == 'decoupled_adamw':
        optimizer = DecoupledAdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
    elif name in {'adamw', 'torch_adamw'}:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
    elif name in {'decoupled_adamw_8bit', 'decoupled_adamw8bit', 'adamw_8bit', 'adamw8bit'}:
        # Opt-in memory saver (block-wise 8-bit Adam moments for tensors with
        # numel >= min_8bit_size). Not what the HALO paper used; its weight
        # decay is torch-style (scaled by lr), not composer-decoupled.
        try:
            import bitsandbytes as bnb
        except ImportError as e:
            raise ImportError(
                f'Optimizer `{optimizer_name}` requires bitsandbytes. '
                'Install it with `pip install bitsandbytes`.'
            ) from e

        min_8bit_size = int(cfg.pop('min_8bit_size', 4096))
        percentile_clipping = float(cfg.pop('percentile_clipping', 100.0))
        block_wise = bool(cfg.pop('block_wise', True))

        optimizer = bnb.optim.AdamW8bit(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
            min_8bit_size=min_8bit_size,
            percentile_clipping=percentile_clipping,
            block_wise=block_wise,
        )
    elif name == 'adam':
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
    elif name == 'sgd':
        momentum = float(cfg.pop('momentum', 0.0))
        nesterov = bool(cfg.pop('nesterov', False))
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
        )
    else:
        raise ValueError(
            f'Unsupported optimizer: {optimizer_name}. '
            'Supported optimizers are: decoupled_adamw, decoupled_adamw_8bit, adamw, adam, sgd.',
        )

    if cfg:
        log.warning(f'Unused optimizer config keys for {optimizer_name}: {sorted(cfg.keys())}')

    return optimizer
