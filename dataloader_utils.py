"""Dataloader builder: resolves llm-foundry's registered dataloaders
(e.g. `name: finetuning`) via their catalogue entry points, without importing
llmfoundry at module scope."""

import logging
from typing import Union

import catalogue
from omegaconf import DictConfig
from transformers import PreTrainedTokenizerBase

log = logging.getLogger(__name__)

dataloaders = catalogue.Registry(('llmfoundry', 'dataloaders'), entry_points=True)


def build_dataloader(
    cfg: DictConfig,
    tokenizer: PreTrainedTokenizerBase,
    device_batch_size: Union[int, float],
    seed=None,
):
    """Build the dataloader named by ``cfg.name`` and return a plain
    iterable dataloader (llm-foundry's builders return a composer DataSpec;
    unwrap it here so callers never see one)."""
    # llm-foundry registers its dataloaders as an import side effect and ships
    # no 'llmfoundry_dataloaders' entry-points group, so the registry stays
    # empty until something imports llmfoundry.data.
    import llmfoundry.data  # noqa: F401

    spec = dataloaders.get(cfg.name)(
        cfg=cfg,
        tokenizer=tokenizer,
        device_batch_size=device_batch_size,
    )
    loader = spec.dataloader if hasattr(spec, 'dataloader') else spec
    if seed is not None:
        # The finetuning dataloader shuffles via a DistributedSampler whose
        # default seed is 0 and which ignores torch.manual_seed; without this,
        # changing the run seed would not change the data order.
        sampler = getattr(loader, 'sampler', None)
        if sampler is not None and hasattr(sampler, 'seed'):
            sampler.seed = seed
        else:
            log.warning(
                f'build_dataloader: seed={seed} requested but dataloader '
                f'{cfg.name!r} has no seedable sampler; data order will not '
                'follow the run seed.',
            )
    return loader
