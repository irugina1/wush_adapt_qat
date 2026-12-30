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
| `eval.py` | Task eval (gsm8k / viggo / sql / math500), single- or multi-GPU (`torchrun`) |
| `eval_kl.py` | Held-out teacher-student fidelity (forward KL, top-1 agreement) for QAD runs |
| `flatquant_calibrate.py` | Offline calibration for the FlatQuant baseline |
| `omr_prepare.py`, `openpb_clean.py` | One-time dataset builds (OpenMathReasoning SFT subset, cleaned open-perfectblend) |
| `downstream/` | Downstream benchmark harnesses for finished checkpoints (`nothink/`, `thinking/`) |
| `preprocessing.py` | Dataset formatting functions referenced from the YAMLs |
| `checkpointer.py` | `hadamard_config.json` round-trip for saved HF checkpoints |
| `dataloader_utils.py`, `llmfoundry_utils.py` | Vendored llm-foundry helpers (registry, batch-size math, tokenizer, optimizer) |
| `qllmt/` | The quantization package: model wrapping + simulated quantizers + transforms |
| `configs/`, `scripts/` | `base.yaml` + per-dataset overlays, and launchers (`fft_walo.sh`, `qad.sh`) |
| `tests/` | CPU-friendly unit tests |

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

This branch holds code only. Results, run logs, paper figures and the
per-cluster SLURM scripts (`infra/`) live on `main`.

The launcher's defaults reproduce HALO's `train_fft.sh` recipe:
`Meta-Llama-3-8B-Instruct`, `decoupled_adamw` (composer's decoupled weight
decay, fp32 Adam state), 1 epoch, 20 warmup batches, batch size 32, linear
decay to 0, bf16 autocast, no gradient clipping. Paper learning rates: (sql,
3e-5), (viggo, 4e-5), (gsm8k, 6e-6). `KERNEL_TYPE=simulated` with the
`FWD_*`/`BWD1_*`/`BWD2_*` knobs (all `none` by default) is HALO's fake-quant
grid.

After training the script promotes the last `step_<N>` checkpoint to the run
directory and runs `eval.py` on it, exactly like HALO did.

Plain `KEY=VAL` arguments set the launcher's env knobs; dotted keys are passed
straight through to `train.py` as OmegaConf overrides. Configs are layered:
`configs/base.yaml` holds everything shared, `configs/fft_<dataset>.yaml` adds
the dataset's loader (later files win, CLI overrides win over both).

`quant_config.kernel` selects the quantization mode; `base` trains unmodified BF16,
`simulated` uses the configurable fake-quant grid in `quant_config` (fwd/bwd1/bwd2 blocks).

## WALO kernels (WUSH transforms)

`fwdwalo_*` kernel specs quantize **only the forward matmul** after a
per-layer block transform (the name says so on purpose: HALO's `halo0/1/2`
numbering counts Hadamard coverage while quantizing all three GEMMs — a
different axis, so WALO uses a word instead of a number). The spec string
encodes everything:

```
fwdwalo_<TRANSFORM>[_fixed][_weightonly][_had-fallback]_<PRECISION>
```

- `TRANSFORM`: `H` (full-dim Hadamard) · `HG<N>` (group-wise Hadamard) ·
  `WUSH` / `WUSHG<N>` (data-aware WUSH transform, full-dim or block-diagonal) ·
  `WWUSHG<N>` (weight-only WUSH: identity activation statistics) · `I` (none).
  Full-dim `H`/`WUSH` work for every size the Hadamard kernels support —
  powers of two and the Kronecker sizes `2^k × K` (Llama-3 `down_proj`
  14336 = 512 × 28, Llama-3.2-3B 3072 = 256 × 12; `qllmt/functional/hadamard.py`).
  Group sizes `N` must be powers of two.
- `PRECISION`: `int8` · `int4` · `nvfp` · `nvfp_four_over_six` · `nvfp_triton` · `mxfp`.
  `int4` is tensor-wise symmetric absmax with 15 levels (codes in [-7, 7]) and the same exact
  integer-GEMM arithmetic as `int8` (unusable in practice: 12-step loss 7-12).
  `int4g<N>` is group-wise INT4: an fp32 absmax scale per N contiguous channels, quantize-dequantize
  like the fp4 formats (per-group scales along the contraction dim cannot be one exact scaled
  integer GEMM); `int4g32` is scale-group-comparable with `mxfp`. `int3g<N>` is the same
  scheme with codes in [-3, 3] (7 levels).
  `int8` is tensor-wise symmetric absmax with the exact integer-GEMM
  arithmetic of the HALO simulated kernels (fp32-accumulated products of the
  codes, one fp32 scale epilogue), so `fwdwalo_H_int8` is exactly the forward
  GEMM shared by HALO-1 and HALO-2 (the levels differ only in backward-side
  rotations, which don't exist here) with the two backward GEMMs left in bf16.
- `_fixed`: calibrate `T_x`/`T_w` once and reuse them (required with gradient
  checkpointing; also what checkpoint round-tripping expects). Without it the
  transform is recomputed from every microbatch. In `train.py` fixed WUSH
  kernels are calibrated **sequentially on the first `quant_config.calib_sequences`
  training sequences** before step 1 (required argument, no default): layers
  that share an input (q/k/v, gate/up) form a group, groups are calibrated in
  forward order with every preceding group already quantized — the WUSH PTQ
  recipe — and the block gram of each group's input is accumulated over all
  calibration sequences with padding excluded (`qllmt/nn/walo_calibration.py`).
  Pass it as `quant_config.calib_sequences=32`.
- `_weightonly`: transform activations but only quantize the weights.
- `_had-fallback` (WUSH only): if a block's WUSH solve is ill-conditioned (or
  fails after the damping retries), use a plain Hadamard for that block (or
  layer) instead of raising. Off by default so a bad calibration fails loudly.

The backward reuses the quantized forward operands mapped through the
inverse transform — exactly what autograd would produce for the quantized
forward under a straight-through estimate of the quantizer. The backward
GEMMs are not quantized.

Example: `KERNEL_TYPE=fwdwalo_WUSHG16_fixed_nvfp`.

### Memory

Memory on one 94 GB H100 with the 8B recipe (peak ≈ 78 GiB without
transforms): a WUSH layer stores two fp32 `(in/G, G, G)` transforms, i.e.
≈ 10 MB × G over the whole model — `G=256` 2.5 GB, `G=1024` 10 GB (the
practical ceiling), full-dim 78 GB (does not fit; use Llama-3.2-3B, where
full-dim costs 28 GB — not a practical setting).

The WUSH math (`qllmt/nn/wush_online.py`) is ported from the
[WUSH](https://github.com/IST-DASLab/WUSH) release (v2): per block,
`T = H @ diag(eig^-1/4) @ U.t() @ L_w.t()` computed from the *diagonal blocks*
of the weight and activation grams, batched over all blocks — no full-matrix
Cholesky. For online single-microbatch statistics it is wrapped in a robust
retry with escalating damping; the per-block Hadamard fallback for
ill-conditioned blocks is opt-in via `_had-fallback`. `T_x`/`T_w` are fp32
buffers saved to `walo_transforms.pt` next to each HF checkpoint and restored
by `checkpointer.wrap_from_pretrained`.

### Baselines

Two more transform tokens share the `fwdwalo_*` machinery:

- `ROSTE` / `ROSTEG<N>` — RoSTE (arXiv 2502.09003): a per-layer choice between
  a Hadamard rotation and none, selected once on the calibration sequences
  before step 1 (`qllmt/nn/roste_selection.py`). No `_fixed` flag.
- `FLATQUANT` — FlatQuant: learned Kronecker affine transforms plus clipping
  ratios, calibrated offline and fixed during QAT (`qllmt/nn/flatquant.py`).
  `int<B>g<N>` precisions only. Calibrate first, then point the run at the file:

  ```bash
  QLLMT_ENABLE_THINKING=1 torchrun --nproc_per_node=4 flatquant_calibrate.py \
      --model Qwen/Qwen3-4B-Base --data <dataset dir> --precision int3g128 --out fq.pt
  bash scripts/fft_walo.sh KERNEL_TYPE=fwdwalo_FLATQUANT_int3g128 quant_config.flatquant_path=$PWD/fq.pt
  ```

  `scripts/dump_calib_sequences.py` replays a finished run's WUSH calibration
  draw so FlatQuant can be calibrated on exactly the same sequences.

`_clip` on a fixed WUSH kernel with an `int<B>g<N>` precision adds learned
clipping ratios on top of the fixed transforms.

## Multi-GPU (FSDP)

```bash
cd scripts
NPROC=4 bash fft_walo.sh DATASET=gsm8k KERNEL_TYPE=fwdwalo_WUSHG16_fixed_nvfp
```

`NPROC>1` launches `torchrun` and wraps the model with FSDP per the YAML's
`fsdp_config` (sharding strategy, mixed precision, activation checkpointing,
prefetch, CPU offload — see `qllmt/fsdp_wrap.py`). Notes:

- WUSH transforms are rank-synced on both paths: the sequential calibration
  of `_fixed` kernels sum-reduces each group's per-rank (gram, row-count)
  pairs before solving and broadcasts the pinned `T_x`/`T_w` from rank 0
  (`walo_calibration.py`), and online kernels do the same per forward
  (`fwdwalo_fns.py`) — so the transforms are bit-identical across ranks by
  construction (`sync_module_states=True` covers the initial weights).
  `quant_config.calib_sequences` is a *global* count at any world size: each
  rank draws `ceil(N / WORLD_SIZE)` sequences from its own loader shard and
  the summed grams cover N sequences in total, so `_c32` means the same
  calibration budget on 1 GPU or 8. Non-`_fixed`
  WUSH kernels pay the sync collectives on every forward — prefer `_fixed`
  kernels under FSDP (they are also required with activation checkpointing).
- Checkpointing under FSDP gathers a rank-0 `FULL_STATE_DICT` and writes a
  normal HF checkpoint (+ `walo_transforms.pt`); the raw optimizer-state
  save/resume path is single-GPU only — a crashed FSDP run can only be
  restarted from the HF checkpoint weights.
- After training, `fft_walo.sh` runs `eval.py` on the promoted HF checkpoint
  (sharded over the same GPUs via `torchrun` when `NPROC>1`), so the reported
  accuracy is always that of the artifact on disk.
- `grad_clip_norm` (optional YAML key) clips with FSDP's all-reduced global
  norm under torchrun.
- `fsdp_config.mixed_precision` uses composer's names: `FULL` (default) means
  no FSDP-level casting — a bf16 model communicates in bf16; `DEFAULT` reduces
  gradients in fp32 at 2x the gradient traffic; `PURE` is explicit bf16. T_x/T_w
  buffers are kept fp32 under all of them.
- WaloLinear's eval-mode quantized-weight cache is disabled on the FSDP-wrapped
  model (it would pin an unsharded copy of every weight on every rank after
  the first eval); it stays on for the unwrapped final task eval.
- `eval.py` itself can also shard evaluation: `torchrun --nproc_per_node=N
  eval.py --model_path ... --dataset gsm8k`.

## Quantization-aware distillation (QAD)

Instead of the CE loss on labels, the (quantized) student can match a frozen
full-precision teacher's logits via temperature-scaled KL:

```bash
# Stage A: finetune a full-precision teacher
cd scripts
RUN_PREFIX=teacher KERNEL_TYPE=base bash fft_walo.sh DATASET=gsm8k

# Stage B: distill into a quantized student
TEACHER_PATH=/abs/path/to/teacher KERNEL_TYPE=fwdwalo_WUSHG16_fixed_nvfp bash qad.sh
```

For QAD *healing* (QUASAR, arXiv 2608.13966) there is no stage A: the teacher
is the off-the-shelf full-precision model, so `teacher_path` also accepts an
HF hub id (e.g. `TEACHER_PATH=Qwen/Qwen3-4B-Thinking-2507`), and
`distill_config.freeze_non_quantized: true` (`DISTILL_FREEZE=true`) trains
only the quantized linears — embeddings, lm_head and norms stay frozen. The
held-out fidelity metrics (forward KL and top-1 agreement vs the teacher) come
from `eval_kl.py --student_path <ckpt> --teacher <hub id or dir>`.

Configured by the `distill_config: {enabled, teacher_path, temperature,
freeze_non_quantized}` YAML block. The teacher must share the student's
tokenizer (vocab sizes are checked) and be a full checkpoint — LoRA teachers
are not supported (merge the adapter first). Under FSDP the teacher is sharded with the same config
except that activation checkpointing is off and the strategy is forced to a
resharding one (`shard_grad_op` → `full_shard`): FSDP1 only reshards the
other strategies — and the root unit under any strategy — after a backward,
which the teacher never runs, so its root is explicitly resharded after each
forward (`qllmt.fsdp_wrap.reshard_fsdp_root_after_forward`).

## Downstream evals

`downstream/` holds the benchmark harnesses run on finished checkpoints (or on
`--model_path=teacher`). They need `lm-eval` in addition to `requirements.txt`.

- `downstream/nothink/` — non-thinking models (Llama-3.1-8B-Instruct by
  default; `QAD_TEACHER=Qwen/Qwen3-32B QAD_NO_THINK=1` for hybrid Qwen3):
  `run_downstream.py` (lm-eval loglikelihood suite + greedy GSM8K),
  `run_gen_evals.py` (MATH-500, MMLU-Pro, GPQA-Diamond), `run_lm_extras.py`
  (arc_easy, truthfulqa_mc2, ifeval, few-shot GSM8K, BBH, HumanEval).
- `downstream/thinking/` — thinking models (Qwen3-4B-Thinking by default):
  `run_downstream.py`, `run_gen_evals.py`, sampled decoding with the answer
  parsed after `</think>`.

```bash
python downstream/nothink/run_downstream.py --model_path=<ckpt dir> --tag=<name>
```

Results are written to `results/downstream/<nothink|thinking>/` (git-ignored);
set `QAD_DOWNSTREAM_OUT` to write elsewhere.

## Tests

```bash
pytest tests/            # CPU-friendly; CUDA-only Hadamard kernels are skipped
```

## Known limitations

- **WUSH calibration statistics exclude padding only when a token mask is
  set.** `train.py` wraps every forward in `qllmt.nn.walo_context.token_mask`
  (the batch's attention mask), so padded sql/viggo batches calibrate on
  real tokens. Other callers of a WUSH-wrapped model (custom scripts) must
  do the same or accept pad-token states in the gram.
- **`nvfp` (torch) and `nvfp_triton` both compute in fp32** but are separate
  implementations (rounding-tie and zero-scale handling can differ on rare
  elements) with no cross-check; prefer one per experiment series. The
  triton kernel also recompiles per distinct tensor numel. `mxfp` uses a true
  e8m0 block scale with the 4/3 grid stretch, matching the WUSH release.
- **No optimizer-state resume under FSDP** (HF weights-only restart).
- **Online (non-`_fixed`) WUSH kernels are pathological under `generate`**:
  every decode step recomputes the per-layer transform from a one-token
  activation gram. Use `_fixed` kernels for anything that generates
  (`eval.py`, the final task eval).
- **WUSH transforms are applied to the bf16 operands with a bf16 batched
  matmul** (fp32 accumulation; the transforms themselves are computed and
  stored in fp32). Measured error vs fp64 is 2.4e-3 relative against a floor of
  1.66e-3 from rounding the exact result to bf16 — far below the INT8 noise —
  and it is 3.5–8× faster than the fp32 einsum, which otherwise dominates the
  step (8 microbatches × forward + recompute + 2 backward untransforms × 224
  layers). `QLLMT_WUSH_APPLY=tf32` or `=fp32` restores the slower paths.
- Set `QLLMT_WUSH_DEBUG=1` for extra finiteness checks and ill-conditioned
  block warnings in the transform pipeline (off by default: each is a
  GPU-to-CPU sync on a per-layer, per-forward path).

Checkpoints are saved in HF format together with `hadamard_config.json`, so
`eval.py --model_path <dir> --dataset gsm8k` can re-wrap the model exactly as trained.

Every eval reports two accuracies: `acc_original` uses HALO's scoring verbatim
(exact string match on the `####` answer / viggo attributes / SQL) and is the
number comparable to the HALO paper; `acc_lenient` extracts the last number for
gsm8k, parses viggo attributes without splitting inside `[...]`, and compares
case/whitespace-normalized SQL. Both land in `eval.txt`, the per-sample
`eval.jsonl` (`correct_original` / `correct_lenient`), and wandb.
