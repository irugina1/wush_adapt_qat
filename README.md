# WALO

Low-precision LLM finetuning with data-aware block transforms.

This repository started from [HALO](https://github.com/IST-DASLab/HALO) (Hadamard-Assisted
Lower-Precision Optimization, arXiv:2501.02625) and was cleaned up to be a pure-PyTorch,
simulated-quantization codebase:

- **No compiled kernels.** The in-tree CUDA extension (`qllmt/kernels`), the `gemm-int8` /
  `gemm-fp8` submodules, CUTLASS, and the Jetfire/SwitchBack baselines are gone. The
  Hadamard transform comes from the `fast-hadamard-transform` pip package.
- **No composer.** `train.py` is a plain PyTorch training loop driven by the same
  llm-foundry-style YAML configs. The only remaining llm-foundry usage is its
  `finetuning` dataloader (via the registry entry point in `dataloader_utils.py`).
- **No vendored PEFT fork.** Plain LoRA works through upstream `peft`; the HQT path was
  dropped.

## Layout

| Path | Purpose |
|---|---|
| `train.py` | Training entrypoint: `python train.py configs/base.yaml configs/fft_gsm8k.yaml key=value ...` |
| `eval.py` | Task eval (gsm8k / viggo / sql) |
| `preprocessing.py` | Dataset formatting functions referenced from the YAMLs |
| `checkpointer.py` | `hadamard_config.json` round-trip for saved HF checkpoints |
| `dataloader_utils.py`, `llmfoundry_utils.py` | Vendored llm-foundry helpers (registry, batch-size math, tokenizer, optimizer) |
| `qllmt/` | The quantization package: model wrapping + simulated quantizers + transforms |
| `configs/`, `scripts/` | `base.yaml` + per-dataset overlays, and launchers |

## Install

```bash
pip install -r requirements.txt
pip install -e .
```

## Run

```bash
cd scripts
bash fft_walo.sh DATASET=sql LR=3e-5 KERNEL_TYPE=simulated FWD_X_QUANT=global FWD_W_QUANT=global
```

The launcher's defaults reproduce HALO's `train_fft.sh` recipe:
`Meta-Llama-3-8B-Instruct`, `decoupled_adamw` (composer's decoupled weight
decay, fp32 Adam state), 1 epoch, 20 warmup batches, batch size 32, linear
decay to 0, bf16 autocast, no gradient clipping. Paper learning rates: (sql,
3e-5), (viggo, 4e-5), (gsm8k, 6e-6). `KERNEL_TYPE=simulated` with the
`FWD_*`/`BWD1_*`/`BWD2_*` knobs (all `none` by default) is HALO's fake-quant
grid; `OPTIMIZER=decoupled_adamw_8bit` opts into 8-bit Adam moments.

After training the script promotes the last `step_<N>` checkpoint to the run
directory and runs `eval.py` on it, exactly like HALO did.

Plain `KEY=VAL` arguments set the launcher's env knobs; dotted keys are passed
straight through to `train.py` as OmegaConf overrides. Configs are layered:
`configs/base.yaml` holds everything shared, `configs/fft_<dataset>.yaml` adds
the dataset's loader (later files win, CLI overrides win over both).

`quant_config.kernel` selects the quantization mode; `base` trains unmodified BF16,
`simulated` uses the configurable fake-quant grid in `quant_config` (fwd/bwd1/bwd2 blocks).

Checkpoints are saved in HF format together with `hadamard_config.json`, so
`eval.py --model_path <dir> --dataset gsm8k` can re-wrap the model exactly as trained.

Every eval reports two accuracies: `acc_original` uses HALO's scoring verbatim
(exact string match on the `####` answer / viggo attributes / SQL) and is the
number comparable to the HALO paper; `acc_lenient` extracts the last number for
gsm8k, parses viggo attributes without splitting inside `[...]`, and compares
case/whitespace-normalized SQL. Both land in `eval.txt`, the per-sample
`eval.jsonl` (`correct_original` / `correct_lenient`), and wandb.
