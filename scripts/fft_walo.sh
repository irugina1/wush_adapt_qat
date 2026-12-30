#!/bin/bash

# Abort on the first failure; without this a crashed train.py still reached
# the checkpoint-promotion block below and the script exited 0 via the final
# echo, presenting a stale (or missing) checkpoint as the finished model.
set -eo pipefail

# Every path below (../train.py, ../configs, BASE_SAVE_PATH) is relative to
# this scripts/ directory; cd here so the script works from any cwd.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "${SCRIPT_DIR}"

# Defaults reproduce HALO's scripts/train_fft.sh (the paper recipe). Every
# knob honors an already-exported env var (e.g. via qad.sh) and can be overridden positionally
# with KEY=VAL arguments; arguments with a dotted KEY (e.g.
# optimizer.weight_decay=0.1) are passed straight through to train.py as
# OmegaConf overrides.
export WANDB_DISABLED=${WANDB_DISABLED:-True}
export WANDB_ENTITY=${WANDB_ENTITY:-""}
export WANDB_PROJECT=${WANDB_PROJECT:-""}
export WANDB_RUN_GROUP=${WANDB_RUN_GROUP:-""}

export MODEL=${MODEL:-meta-llama/Meta-Llama-3-8B-Instruct}
export MODEL_PRECISION=${MODEL_PRECISION:-bfloat16}
export COMPUTE_PRECISION=${COMPUTE_PRECISION:-amp_bf16}
export NUM_EPOCHS=${NUM_EPOCHS:-1}
export LR=${LR:-5e-5} # paper: 3e-5 sql, 4e-5 viggo, 6e-6 gsm8k (single epoch)
export WARMUP=${WARMUP:-20}
export BS=${BS:-32}
export PER_DEVICE_BS=${PER_DEVICE_BS:-16}
export SEED=${SEED:-42}
export DATASET=${DATASET:-sql}
# decoupled_adamw (composer semantics, fp32 state — the paper) | decoupled_adamw_8bit | adamw
export OPTIMIZER=${OPTIMIZER:-decoupled_adamw}

# base | simulated | fwdwalo_<TRANSFORM>[_fixed][_weightonly][_had-fallback]_<PRECISION>
# 'simulated' reads the fake-quant grid below (all-none == bf16 training).
export KERNEL_TYPE=${KERNEL_TYPE:-simulated}
export SIMULATE_QUANT=${SIMULATE_QUANT:-true}
# had options: none, left, right, both; quant options: none, global, row_wise, col_wise, block32
export FWD_X_HAD=${FWD_X_HAD:-none}
export FWD_W_HAD=${FWD_W_HAD:-none}
export BWD1_E_HAD=${BWD1_E_HAD:-none}
export BWD1_W_HAD=${BWD1_W_HAD:-none}
export BWD2_E_HAD=${BWD2_E_HAD:-none}
export BWD2_X_HAD=${BWD2_X_HAD:-none}
export FWD_X_QUANT=${FWD_X_QUANT:-none}
export FWD_W_QUANT=${FWD_W_QUANT:-none}
export BWD1_E_QUANT=${BWD1_E_QUANT:-none}
export BWD1_W_QUANT=${BWD1_W_QUANT:-none}
export BWD2_E_QUANT=${BWD2_E_QUANT:-none}
export BWD2_X_QUANT=${BWD2_X_QUANT:-none}

export GRAD_CKPT=${GRAD_CKPT:-false}
# Optional: override the dataset overlay's max_seq_len (paper: 512 for all three).
export MAX_SEQ_LEN=${MAX_SEQ_LEN:-}

export DISTILL_ENABLED=${DISTILL_ENABLED:-false}
export DISTILL_TEMP=${DISTILL_TEMP:-1.0}
export DISTILL_FREEZE=${DISTILL_FREEZE:-false} # true = train only quantized linears (QAD)
export TEACHER_PATH=${TEACHER_PATH:-null}
# false skips the task eval at the end (e.g. DATASET=openpb has no task eval;
# use eval_kl.py for teacher-student fidelity instead)
export RUN_TASK_EVAL=${RUN_TASK_EVAL:-true}
# The task eval defaults to the training dataset; omr trains on
# OpenMathReasoning but evals on math500.
export EVAL_DATASET=${EVAL_DATASET:-}
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-auto}

export BASE_SAVE_PATH="../checkpoints"

EXTRA_ARGS=()
for ARGUMENT in "$@"
do
    if [[ "$ARGUMENT" == *=* ]]; then
        KEY="${ARGUMENT%%=*}"
        if [[ "$KEY" == *.* ]]; then
            EXTRA_ARGS+=("$ARGUMENT")
        else
            export "$KEY"="${ARGUMENT#*=}"
        fi
    fi
done

# Validate the teacher AFTER the KEY=VAL loop so both the env-var and the
# positional TEACHER_PATH=... forms hit the same check, and abs-resolve it
# relative to the caller's cwd (this script cd'd into scripts/ above; OLDPWD
# is where the user launched from, and `cd` handles absolute paths too).
# Normalize first: OmegaConf would accept True/1, but the gate below compares
# literally — an unnormalized value would silently skip this validation while
# still enabling distillation in train.py.
DISTILL_ENABLED=$(echo "${DISTILL_ENABLED}" | tr '[:upper:]' '[:lower:]')
case "${DISTILL_ENABLED}" in 1|yes) DISTILL_ENABLED=true;; esac
export DISTILL_ENABLED
# same normalization for RUN_TASK_EVAL — 'True'/'1' must not silently skip
# the closing eval
RUN_TASK_EVAL=$(echo "${RUN_TASK_EVAL}" | tr '[:upper:]' '[:lower:]')
case "${RUN_TASK_EVAL}" in 1|yes) RUN_TASK_EVAL=true;; esac
export RUN_TASK_EVAL
if [ "${DISTILL_ENABLED}" = "true" ]; then
    # CDPATH= and -- keep an exported CDPATH from resolving the relative path
    # elsewhere (and echoing it into the substitution), and a leading-dash
    # path from being parsed as a cd option.
    RESOLVED_TEACHER="$(CDPATH= cd -- "${OLDPWD:-$PWD}" >/dev/null 2>&1 && CDPATH= cd -- "${TEACHER_PATH}" >/dev/null 2>&1 && pwd || true)"
    if [ -n "${RESOLVED_TEACHER}" ]; then
        export TEACHER_PATH="${RESOLVED_TEACHER}"
    elif [ "${TEACHER_PATH}" = "null" ] || [[ "${TEACHER_PATH}" != */* ]]; then
        # Not a directory and not an org/name HF hub id (healing teacher);
        # build_teacher in train.py does the authoritative validation.
        echo "ERROR: TEACHER_PATH must be an existing HF checkpoint directory or an HF hub id (got '${TEACHER_PATH}')." >&2
        echo "Produce a local teacher first, e.g.:" >&2
        echo "  RUN_PREFIX=teacher KERNEL_TYPE=base bash scripts/fft_walo.sh" >&2
        exit 1
    fi
elif [ "${TEACHER_PATH}" != "null" ]; then
    # A set TEACHER_PATH with distillation disabled would silently train
    # plain CE that the user believes was distilled (e.g. fft_walo.sh called
    # directly with TEACHER_PATH but without DISTILL_ENABLED=true).
    echo "ERROR: TEACHER_PATH='${TEACHER_PATH}' is set but DISTILL_ENABLED='${DISTILL_ENABLED}'." >&2
    echo "Pass DISTILL_ENABLED=true (or use scripts/qad.sh), or unset TEACHER_PATH." >&2
    exit 1
fi

export NPROC=${NPROC:-1} # >1 launches FSDP training via torchrun
if [ -z "${CUDA_VISIBLE_DEVICES}" ]; then
    # Default to the first NPROC GPUs; a bare "0" default would give all
    # torchrun workers a single visible device.
    export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((NPROC - 1)))
fi
NDEV=$(echo "${CUDA_VISIBLE_DEVICES}" | awk -F, '{print NF}')
if [ "${NPROC}" -gt "${NDEV}" ]; then
    # Fail fast: otherwise LOCAL_RANK >= NDEV dies with 'invalid device
    # ordinal' only after model download/startup.
    echo "NPROC=${NPROC} but CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}' has ${NDEV} device(s)" >&2
    exit 1
fi
if [ -n "${MAX_SEQ_LEN}" ]; then EXTRA_ARGS+=("max_seq_len=${MAX_SEQ_LEN}"); fi
# Optional global grad-norm clip (unset = no clipping, the HALO SFT recipe;
# QAD runs set 1.0 — unclipped STE noise made the identity kernel's loss
# rise mid-run).
if [ -n "${GRAD_CLIP}" ]; then EXTRA_ARGS+=("grad_clip_norm=${GRAD_CLIP}"); fi
export MAX_DURATION=${MAX_DURATION:-${NUM_EPOCHS}ep}
GRID_TAG=""
if [ "${KERNEL_TYPE}" = "simulated" ]; then
    GRID_TAG="-fwd_hx_${FWD_X_HAD:0:1}-fwd_hw_${FWD_W_HAD:0:1}-bwd1_he_${BWD1_E_HAD:0:1}-bwd1_hw_${BWD1_W_HAD:0:1}-bwd2_he_${BWD2_E_HAD:0:1}-bwd2_hx_${BWD2_X_HAD:0:1}-fwd_qx_${FWD_X_QUANT:0:3}-fwd_qw_${FWD_W_QUANT:0:3}-bwd1_qe_${BWD1_E_QUANT:0:3}-bwd1_qw_${BWD1_W_QUANT:0:3}-bwd2_qe_${BWD2_E_QUANT:0:3}-bwd2_qx_${BWD2_X_QUANT:0:3}"
fi
# RUN_TAG: optional suffix after the kernel name (e.g. _c32 = WUSH calibrated on 32 sequences)
# RUN_NAME_FIXED pins the name (multi-node: every node must agree on it, and
# $RANDOM differs per node).
export RUN_NAME="${RUN_NAME_FIXED:-${RUN_PREFIX:-fft}-${DATASET}-krn_${KERNEL_TYPE}${RUN_TAG:-}-seed${SEED}${GRID_TAG}-lr${LR}_$RANDOM}"

export RUN_SAVE_PATH=${BASE_SAVE_PATH}/${RUN_NAME}

# Multi-node (opt-in): NNODES>1 runs this script once per node, each with
# NPROC local GPUs, the same RDZV_ENDPOINT=<node0 host>:<port>, RDZV_ID,
# RUN_NAME_FIXED and a BASE_SAVE_PATH on storage every node sees, plus
# WALO_NODE_RANK=0..NNODES-1. Global rank 0 alone writes the checkpoint;
# node 0 alone promotes it, and the other nodes wait for that before the
# eval, whose rendezvous uses port+1.
export NNODES=${NNODES:-1}
# Single-node runs are always node 0 (an inherited WALO_NODE_RANK must not
# send them into the multi-node promotion wait below).
if [ "${NNODES}" -gt 1 ]; then
    export WALO_NODE_RANK=${WALO_NODE_RANK:-0}
else
    export WALO_NODE_RANK=0
fi
PROMOTED=${RUN_SAVE_PATH}/.promoted
if [ "${NNODES}" -gt 1 ]; then
    : "${RDZV_ENDPOINT:?NNODES>1 needs RDZV_ENDPOINT=<node0 host>:<port>}"
    : "${RDZV_ID:?NNODES>1 needs RDZV_ID (same on every node)}"
    : "${RUN_NAME_FIXED:?NNODES>1 needs RUN_NAME_FIXED (same on every node)}"
    # host:port with a numeric port (the eval rendezvous uses port+1)
    if ! [[ "${RDZV_ENDPOINT}" =~ ^([^:]+):([0-9]+)$ ]]; then
        echo "RDZV_ENDPOINT must be <host>:<numeric port> (got '${RDZV_ENDPOINT}')" >&2
        exit 1
    fi
    RDZV_HOST=${BASH_REMATCH[1]} RDZV_PORT=${BASH_REMATCH[2]}
    # A marker left by an earlier run under the same name would release the
    # other nodes into the eval before this run's checkpoint is promoted.
    if [ "${WALO_NODE_RANK}" = 0 ]; then rm -f "${PROMOTED}"; fi
fi

multinode_launcher() {  # $1 = rendezvous endpoint, $2 = rendezvous id
    echo "torchrun --nnodes=${NNODES} --nproc_per_node=${NPROC} --rdzv-backend=c10d --rdzv-endpoint=$1 --rdzv-id=$2"
}
if [ "${NNODES}" -gt 1 ]; then
    export NCCL_NTHREADS=${NCCL_NTHREADS:-64}
    LAUNCHER=$(multinode_launcher "${RDZV_HOST}:${RDZV_PORT}" "${RDZV_ID}")
    EVAL_LAUNCHER=$(multinode_launcher "${RDZV_HOST}:$((RDZV_PORT + 1))" "${RDZV_ID}-eval")
elif [ "${NPROC}" -gt 1 ]; then
    # Inherited RTX tuning (fewer CUDA threads per NCCL block); NCCL's own
    # default (512) is usually better on datacenter GPUs. Override with
    # NCCL_NTHREADS=... in the environment.
    export NCCL_NTHREADS=${NCCL_NTHREADS:-64}
    # localhost:0 = kernel-assigned free port: two torchrun jobs scheduled on
    # the same node would otherwise collide on the default port 29500
    # (EADDRINUSE at rendezvous).
    LAUNCHER="torchrun --nproc_per_node=${NPROC} --rdzv-backend=c10d --rdzv-endpoint=localhost:0"
else
    LAUNCHER="python3"
fi
EVAL_LAUNCHER=${EVAL_LAUNCHER:-${LAUNCHER}}

${LAUNCHER} ../train.py \
    ../configs/base.yaml \
    ../configs/fft_${DATASET}.yaml \
    model_name_or_path=${MODEL} \
    model.dtype=${MODEL_PRECISION} \
    model.gradient_checkpointing=${GRAD_CKPT} \
    "distill_config.enabled=${DISTILL_ENABLED}" \
    "distill_config.temperature=${DISTILL_TEMP}" \
    "distill_config.freeze_non_quantized=${DISTILL_FREEZE}" \
    "distill_config.teacher_path=${TEACHER_PATH}" \
    precision=${COMPUTE_PRECISION} \
    max_duration=${MAX_DURATION} \
    run_name=${RUN_NAME} \
    optimizer.name=${OPTIMIZER} optimizer.lr=${LR} \
    global_train_batch_size=${BS} \
    device_train_microbatch_size=${PER_DEVICE_BS} \
    device_eval_batch_size=${PER_DEVICE_BS} \
    scheduler.t_warmup=${WARMUP}ba \
    global_seed=${SEED} \
    seed=${SEED} \
    callbacks.had_hf_checkpointer.precision=${MODEL_PRECISION} \
    callbacks.had_hf_checkpointer.save_folder=${RUN_SAVE_PATH} \
    quant_config.kernel=${KERNEL_TYPE} \
    quant_config.simulate=${SIMULATE_QUANT} \
    quant_config.fwd.had_x=${FWD_X_HAD} \
    quant_config.fwd.had_w=${FWD_W_HAD} \
    quant_config.bwd1.had_e=${BWD1_E_HAD} \
    quant_config.bwd1.had_w=${BWD1_W_HAD} \
    quant_config.bwd2.had_e=${BWD2_E_HAD} \
    quant_config.bwd2.had_x=${BWD2_X_HAD} \
    quant_config.fwd.quant_x=${FWD_X_QUANT} \
    quant_config.fwd.quant_w=${FWD_W_QUANT} \
    quant_config.bwd1.quant_e=${BWD1_E_QUANT} \
    quant_config.bwd1.quant_w=${BWD1_W_QUANT} \
    quant_config.bwd2.quant_e=${BWD2_E_QUANT} \
    quant_config.bwd2.quant_x=${BWD2_X_QUANT} \
    "${EXTRA_ARGS[@]}"

# promote the last step_<N> checkpoint to the run directory (node 0 only)
if [ "${WALO_NODE_RANK}" != 0 ]; then
    # Wait for node 0's promotion (it may lag: its torchrun exits after ours).
    for _ in $(seq 1 360); do [ -f "${PROMOTED}" ] && break; sleep 10; done
    [ -f "${PROMOTED}" ] || { echo "timed out waiting for node 0 to promote ${RUN_SAVE_PATH}" >&2; exit 1; }
elif ls -d ${RUN_SAVE_PATH}/step_* &>/dev/null; then
    # Sort by the numeric step suffix; sorting on the 2nd '_'-field breaks when
    # the run name itself contains underscores (it always does).
    LAST_STEP_DIR=$(for d in ${RUN_SAVE_PATH}/step_*; do echo "${d##*step_} ${d}"; done | sort -n | tail -n1 | cut -d' ' -f2-)
    mv ${LAST_STEP_DIR}/* ${RUN_SAVE_PATH}
    rm -rf ${RUN_SAVE_PATH}/step_*
fi
# Release the other nodes only once a promoted checkpoint is actually there.
if [ "${NNODES}" -gt 1 ] && [ "${WALO_NODE_RANK}" = 0 ]; then
    if [ -f "${RUN_SAVE_PATH}/config.json" ]; then
        touch "${PROMOTED}"
    else
        echo "no checkpoint in ${RUN_SAVE_PATH} after training; not releasing the other nodes" >&2
        exit 1
    fi
fi

echo "find the model at ${RUN_SAVE_PATH}"

# Task eval on the saved checkpoint, as in HALO: writes eval.txt + eval.jsonl
# next to the weights (acc_original = paper scoring, acc_lenient = current).
# (sharded across the same GPUs when NPROC>1; eval.py supports torchrun)
if [ "${RUN_TASK_EVAL}" = "true" ]; then
    # EVAL_SUBSAMPLE=<n>: smoke-test the eval path on n problems only
    ${EVAL_LAUNCHER} ../eval.py --dataset=${EVAL_DATASET:-${DATASET}} --model_path=${RUN_SAVE_PATH} --precision=${MODEL_PRECISION} --batch_size=${EVAL_BATCH_SIZE} ${EVAL_SUBSAMPLE:+--subsample=${EVAL_SUBSAMPLE}}
fi
