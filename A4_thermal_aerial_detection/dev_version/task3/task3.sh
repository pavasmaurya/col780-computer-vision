#!/usr/bin/env bash
# Task 3: Deformable DETR.
#
# Usage:
#   ./task3.sh pretrained evaluate  <input_dir>
#   ./task3.sh exp1       train     <input_dir>
#   ./task3.sh exp2       train     <input_dir>
#   ./task3.sh exp3       train     <input_dir>
#   ./task3.sh exp1       evaluate  <input_dir>
#   ./task3.sh all        evaluate  <input_dir>     # produce joint table
#   ./task3.sh exp1       visualize <input_dir>
#   ./task3.sh pretrained visualize <input_dir>
#
# Env overrides: OUTPUT_DIR, EPOCHS, BATCH, LR, LR_BACKBONE, DEVICE, TRAIN_SPLIT, TEST_SPLIT,
#                THRESHOLD (eval/viz), AMP=1

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
cd "${ROOT}"

EXP="${1:-}"
MODE="${2:-}"
INPUT_DIR="${3:-}"
if [[ -z "${EXP}" || -z "${MODE}" || -z "${INPUT_DIR}" ]]; then
    echo "Usage: $0 <pretrained|exp1|exp2|exp3|all> <train|evaluate|visualize> <input_dir>"
    exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/task3}"
EPOCHS="${EPOCHS:-15}"
BATCH="${BATCH:-2}"
LR="${LR:-2e-4}"
LR_BACKBONE="${LR_BACKBONE:-2e-5}"
DEVICE="${DEVICE:-cuda}"
TRAIN_SPLIT="${TRAIN_SPLIT:-TrainReal}"
TEST_SPLIT="${TEST_SPLIT:-TestReal}"
THRESHOLD="${THRESHOLD:-0.1}"
AMP_FLAG="${AMP:-}"
mkdir -p "${OUTPUT_DIR}"

case "${MODE}" in
    train)
        if [[ "${EXP}" == "pretrained" ]]; then
            echo "Pretrained does not require training; skipping."
            exit 0
        fi
        python -m task3.train \
            --experiment "${EXP}" \
            --input-dir "${INPUT_DIR}" --train-split "${TRAIN_SPLIT}" \
            --output-dir "${OUTPUT_DIR}" \
            --epochs "${EPOCHS}" --batch "${BATCH}" --lr "${LR}" --lr-backbone "${LR_BACKBONE}" \
            --device "${DEVICE}" ${AMP_FLAG:+--amp}
        ;;
    evaluate)
        ARGS=( --input-dir "${INPUT_DIR}" --test-split "${TEST_SPLIT}" \
               --output "${OUTPUT_DIR}" --device "${DEVICE}" --threshold "${THRESHOLD}" )
        if [[ "${EXP}" == "pretrained" || "${EXP}" == "all" ]]; then ARGS+=( --ckpt-pretrained "" ); fi
        if [[ "${EXP}" == "exp1" || "${EXP}" == "all" ]]; then ARGS+=( --ckpt-exp1 "${OUTPUT_DIR}/ddetr_exp1_best" ); fi
        if [[ "${EXP}" == "exp2" || "${EXP}" == "all" ]]; then ARGS+=( --ckpt-exp2 "${OUTPUT_DIR}/ddetr_exp2_best" ); fi
        if [[ "${EXP}" == "exp3" || "${EXP}" == "all" ]]; then ARGS+=( --ckpt-exp3 "${OUTPUT_DIR}/ddetr_exp3_best" ); fi
        python -m task3.evaluate "${ARGS[@]}"
        ;;
    visualize)
        if [[ "${EXP}" == "pretrained" ]]; then
            CKPT="SenseTime/deformable-detr"
        else
            CKPT="${OUTPUT_DIR}/ddetr_${EXP}_best"
        fi
        python -m task3.visualize \
            --input-dir "${INPUT_DIR}" --test-split "${TEST_SPLIT}" \
            --ckpt "${CKPT}" --output "${OUTPUT_DIR}/viz_${EXP}" \
            --device "${DEVICE}" --threshold "${THRESHOLD}"
        ;;
    *)
        echo "Unknown mode: ${MODE}"; exit 1 ;;
esac
