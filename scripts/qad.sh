#!/bin/bash
# QAD launcher: distill from a pre-finetuned teacher into a (quantized) student.
# The teacher must already exist as an HF checkpoint directory — produce one
# with a plain FP finetune, e.g.:
#   RUN_PREFIX=teacher KERNEL_TYPE=base bash scripts/fft_walo.sh
#
# Usage:
#   TEACHER_PATH=/abs/path/to/teacher KERNEL_TYPE=fwdwalo_WUSHG16_fixed_nvfp \
#     bash scripts/qad.sh [KEY=VAL ...]

set -eo pipefail

# Pure env preset: fft_walo.sh validates and abs-resolves TEACHER_PATH itself
# (after its KEY=VAL loop, so both the env-var and positional forms are
# covered by the same check).
DISTILL_ENABLED=true \
RUN_PREFIX="${RUN_PREFIX:-qad}" \
    bash "$(dirname "$0")/fft_walo.sh" "$@"
