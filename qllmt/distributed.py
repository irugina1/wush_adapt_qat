"""Distributed helpers for the train.py custom loop.
Every helper is a no-op when WORLD_SIZE == 1."""

import os
from typing import Any

import torch
import torch.distributed as dist


def env_world_size() -> int:
    return int(os.environ.get('WORLD_SIZE', '1'))


def env_local_rank() -> int:
    return int(os.environ.get('LOCAL_RANK', '0'))


def env_global_rank() -> int:
    return int(os.environ.get('RANK', '0'))


def is_distributed() -> bool:
    return env_world_size() > 1


def init_distributed(backend: str = 'nccl') -> None:
    """Init the default process group under torchrun. No-op single-process."""
    if not is_distributed():
        return
    # torchrun exports GROUP_RANK but not NODE_RANK; composer's dist helpers
    # (hit inside llmfoundry's dataloader build) hard-fail on a missing
    # NODE_RANK once torch.distributed is initialized.
    os.environ.setdefault('NODE_RANK', os.environ.get('GROUP_RANK', '0'))
    if dist.is_initialized():
        return
    # Generous timeout: the default (10 min) can kill healthy runs during a
    # multi-GB rank-0 checkpoint write or the rank-0-only final eval, both of
    # which keep the other ranks parked in a barrier. Override via DIST_TIMEOUT_S.
    from datetime import timedelta
    timeout_s = int(os.environ.get('DIST_TIMEOUT_S', 7200))
    dist.init_process_group(backend=backend, timeout=timedelta(seconds=timeout_s))
    torch.cuda.set_device(env_local_rank())


def shutdown_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def local_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device(f'cuda:{env_local_rank()}')
    return torch.device('cpu')


def is_main_process() -> bool:
    return env_global_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def reduce_mean(value: float) -> float:
    """Average a Python scalar across all ranks. Returns the input unchanged
    in single-process mode."""
    if not dist.is_initialized():
        return value
    t = torch.tensor([value], dtype=torch.float64, device=local_device())
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t.item()) / float(dist.get_world_size())


def reduce_sum_pair(a: float, b: float) -> tuple[float, float]:
    """Sum a pair across ranks in one all-reduce; for ratio-of-sums aggregations
    where mean-of-means would bias if per-rank counts differ."""
    if not dist.is_initialized():
        return a, b
    t = torch.tensor([a, b], dtype=torch.float64, device=local_device())
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t[0].item()), float(t[1].item())


def all_reduce_sum_(tensor: torch.Tensor) -> torch.Tensor:
    """In-place sum of a tensor across ranks. No-op when not under torchrun.
    The accumulable form for statistics carried as (weighted sum, count)
    pairs — summing both keeps the global mean exact when per-rank counts
    differ (e.g. token-masked calibration grams)."""
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    if dist.get_world_size() == 1:
        return tensor
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor


def broadcast_pair_(a: torch.Tensor, b: torch.Tensor, src: int = 0):
    """Broadcast two same-shaped tensors from `src` in ONE collective (used
    for T_x/T_w, which always share a shape). No-op when not under torchrun."""
    if not dist.is_available() or not dist.is_initialized() or dist.get_world_size() == 1:
        return a, b
    stacked = torch.stack((a, b))
    dist.broadcast(stacked, src=src)
    return stacked[0], stacked[1]


def broadcast_(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """In-place broadcast of a tensor from `src`. No-op when not under torchrun."""
    if not dist.is_available() or not dist.is_initialized():
        return tensor
    if dist.get_world_size() == 1:
        return tensor
    dist.broadcast(tensor, src=src)
    return tensor


def log_main(log_fn, msg: str, *args, **kwargs) -> None:
    """Call `log_fn(msg, ...)` only on global-rank-0."""
    if is_main_process():
        log_fn(msg, *args, **kwargs)


def load_hf_tokenizer_distributed(name: str, kwargs: dict) -> Any:
    """Rank-0-first tokenizer load: rank 0 populates the HF cache alone, the
    barrier fences it, then the other ranks read the warm cache. Delegates to
    the single-GPU build_tokenizer so multi-GPU runs get an identically
    configured tokenizer (same model_max_length default, same tiktoken
    branch) — this only sequences the download, it doesn't reimplement it."""
    from llmfoundry_utils import build_tokenizer  # lazy: llmfoundry_utils imports this module

    if is_main_process():
        tokenizer = build_tokenizer(name, kwargs)
    barrier()
    if not is_main_process():
        tokenizer = build_tokenizer(name, kwargs)
    return tokenizer
