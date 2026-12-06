#!/usr/bin/env bash
# Task 2: Faster R-CNN + FPN (from-scratch).
#
# Usage:
#   ./task2.sh ce       train     <input_dir>
#   ./task2.sh focal    train     <input_dir>
#   ./task2.sh ce       evaluate  <input_dir>
#   ./task2.sh focal    evaluate  <input_dir>
#   ./task2.sh both     evaluate  <input_dir>     # joint table
#   ./task2.sh ce       visualize <input_dir>
#   ./task2.sh focal    visualize <input_dir>
#
# Env overrides:
#   OUTPUT_DIR  default ../outputs/task2
#   EPOCHS      default 20
#   BATCH       default 4
#   LR          default 0.005
#   MIN_SIZE    default 640    (training short side)
#   MAX_SIZE    default 1024
#   DEVICE      default cuda
#   TRAIN_SPLIT default TrainReal
#   TEST_SPLIT  default TestReal

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
cd "${ROOT}"

EXP="${1:-}"
MODE="${2:-}"
INPUT_DIR="${3:-}"
if [[ -z "${EXP}" || -z "${MODE}" || -z "${INPUT_DIR}" ]]; then
    echo "Usage: $0 <ce|focal|both> <train|evaluate|visualize> <input_dir>"
    exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/task2}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-4}"
LR="${LR:-0.005}"
MIN_SIZE="${MIN_SIZE:-640}"
MAX_SIZE="${MAX_SIZE:-1024}"
DEVICE="${DEVICE:-cuda}"
TRAIN_SPLIT="${TRAIN_SPLIT:-TrainReal}"
TEST_SPLIT="${TEST_SPLIT:-TestReal}"
AMP_FLAG="${AMP:-}"   # set AMP=1 to enable mixed precision
RESUME_FLAG=""
if [[ "${RESUME:-0}" == "1" ]]; then
    if [[ "${EXP}" != "both" ]]; then
        if [[ -f "${OUTPUT_DIR}/frcnn_${EXP}_last.pt" ]]; then
            RESUME_FLAG=( --resume "${OUTPUT_DIR}/frcnn_${EXP}_last.pt" )
        fi
    fi
fi

mkdir -p "${OUTPUT_DIR}"

case "${MODE}" in
    train)
        if [[ "${EXP}" == "both" ]]; then
            for v in ce focal; do
                python -m task2.train \
                    --experiment "${v}" \
                    --input-dir "${INPUT_DIR}" --train-split "${TRAIN_SPLIT}" \
                    --output-dir "${OUTPUT_DIR}" \
                    --epochs "${EPOCHS}" --batch "${BATCH}" --lr "${LR}" \
                    --min-size "${MIN_SIZE}" --max-size "${MAX_SIZE}" --device "${DEVICE}" \
                    ${AMP_FLAG:+--amp}
            done
        else
            python -m task2.train \
                --experiment "${EXP}" \
                --input-dir "${INPUT_DIR}" --train-split "${TRAIN_SPLIT}" \
                --output-dir "${OUTPUT_DIR}" \
                --epochs "${EPOCHS}" --batch "${BATCH}" --lr "${LR}" \
                --min-size "${MIN_SIZE}" --max-size "${MAX_SIZE}" --device "${DEVICE}" \
                ${AMP_FLAG:+--amp} "${RESUME_FLAG[@]:-}"
        fi
        ;;
    evaluate)
        CKPT_CE="${CKPT_CE:-${OUTPUT_DIR}/frcnn_ce_best.pt}"
        CKPT_FOCAL="${CKPT_FOCAL:-${OUTPUT_DIR}/frcnn_focal_best.pt}"
        ARGS=()
        if [[ "${EXP}" == "ce" || "${EXP}" == "both" ]]; then ARGS+=( --ckpt-ce "${CKPT_CE}" ); fi
        if [[ "${EXP}" == "focal" || "${EXP}" == "both" ]]; then ARGS+=( --ckpt-focal "${CKPT_FOCAL}" ); fi
        python -m task2.evaluate \
            --input-dir "${INPUT_DIR}" --test-split "${TEST_SPLIT}" \
            --output "${OUTPUT_DIR}" --device "${DEVICE}" \
            --min-size "${MIN_SIZE}" --max-size "${MAX_SIZE}" \
            "${ARGS[@]}"
        ;;
    visualize)
        CKPT="${OUTPUT_DIR}/frcnn_${EXP}_best.pt"
        python -m task2.visualize \
            --input-dir "${INPUT_DIR}" --test-split "${TEST_SPLIT}" \
            --ckpt "${CKPT}" --output "${OUTPUT_DIR}/viz_${EXP}" --device "${DEVICE}" \
            --min-size "${MIN_SIZE}" --max-size "${MAX_SIZE}"
        ;;
    *)
        echo "Unknown mode: ${MODE}"; exit 1 ;;
esac
