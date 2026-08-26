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
# knob honors an already-exported env var and can be overridden positionally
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

# base | simulated | fwdwalo_<TRANSFORM>[_fixed][_weightonly]_<PRECISION>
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

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" # if not set, default to 0
if [ -n "${MAX_SEQ_LEN}" ]; then EXTRA_ARGS+=("max_seq_len=${MAX_SEQ_LEN}"); fi
export MAX_DURATION=${MAX_DURATION:-${NUM_EPOCHS}ep}
GRID_TAG=""
if [ "${KERNEL_TYPE}" = "simulated" ]; then
    GRID_TAG="-fwd_hx_${FWD_X_HAD:0:1}-fwd_hw_${FWD_W_HAD:0:1}-bwd1_he_${BWD1_E_HAD:0:1}-bwd1_hw_${BWD1_W_HAD:0:1}-bwd2_he_${BWD2_E_HAD:0:1}-bwd2_hx_${BWD2_X_HAD:0:1}-fwd_qx_${FWD_X_QUANT:0:3}-fwd_qw_${FWD_W_QUANT:0:3}-bwd1_qe_${BWD1_E_QUANT:0:3}-bwd1_qw_${BWD1_W_QUANT:0:3}-bwd2_qe_${BWD2_E_QUANT:0:3}-bwd2_qx_${BWD2_X_QUANT:0:3}"
fi
export RUN_NAME="fft-${DATASET}-krn_${KERNEL_TYPE}-seed${SEED}${GRID_TAG}-lr${LR}_$RANDOM"

export RUN_SAVE_PATH=${BASE_SAVE_PATH}/${RUN_NAME}

python3 ../train.py \
    ../configs/base.yaml \
    ../configs/fft_${DATASET}.yaml \
    model_name_or_path=${MODEL} \
    model.dtype=${MODEL_PRECISION} \
    model.gradient_checkpointing=${GRAD_CKPT} \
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

# promote the last step_<N> checkpoint to the run directory
if ls -d ${RUN_SAVE_PATH}/step_* &>/dev/null; then
    # Sort by the numeric step suffix; sorting on the 2nd '_'-field breaks when
    # the run name itself contains underscores (it always does).
    LAST_STEP_DIR=$(for d in ${RUN_SAVE_PATH}/step_*; do echo "${d##*step_} ${d}"; done | sort -n | tail -n1 | cut -d' ' -f2-)
    mv ${LAST_STEP_DIR}/* ${RUN_SAVE_PATH}
    rm -rf ${RUN_SAVE_PATH}/step_*
fi

echo "find the model at ${RUN_SAVE_PATH}"

# Task eval on the saved checkpoint, as in HALO: writes eval.txt + eval.jsonl
# next to the weights (acc_original = paper scoring, acc_lenient = current).
python3 ../eval.py --dataset=${DATASET} --model_path=${RUN_SAVE_PATH} --precision=${MODEL_PRECISION}
