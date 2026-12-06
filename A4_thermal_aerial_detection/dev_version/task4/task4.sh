#!/usr/bin/env bash
# Task 4: Domain Adaptation (Syn -> Real).
#
# Usage:
#   ./task4.sh <model_type> <adaptation_method> <mode> <input_dir>
#
#   model_type        : yolo | frcnn | detr
#   adaptation_method : none | da
#   mode              : train | evaluate | visualize
#
# Examples:
#   ./task4.sh frcnn none train  /data/BIRDSAI
#   ./task4.sh frcnn da   train  /data/BIRDSAI
#   ./task4.sh frcnn da   evaluate /data/BIRDSAI
#   ./task4.sh frcnn da   visualize /data/BIRDSAI
#
# Env overrides: OUTPUT_DIR, EPOCHS, BATCH, DEVICE,
#                TRAIN_SYN, TRAIN_REAL, TEST_REAL,
#                BASELINE_CKPT, ADAPTED_CKPT (override evaluate/viz inputs)

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
cd "${ROOT}"

MODEL="${1:-}"
METHOD="${2:-}"
MODE="${3:-}"
INPUT_DIR="${4:-}"
if [[ -z "${MODEL}" || -z "${METHOD}" || -z "${MODE}" || -z "${INPUT_DIR}" ]]; then
    echo "Usage: $0 <yolo|frcnn|detr> <none|da> <train|evaluate|visualize> <input_dir>"
    exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/task4}"
BASE_DIR="${OUTPUT_DIR}/${MODEL}_baseline"
DA_DIR="${OUTPUT_DIR}/${MODEL}_da"
EPOCHS="${EPOCHS:-15}"
BATCH="${BATCH:-4}"
DEVICE="${DEVICE:-cuda}"
TRAIN_SYN="${TRAIN_SYN:-TrainSyn}"
TRAIN_REAL="${TRAIN_REAL:-TrainReal}"
TEST_REAL="${TEST_REAL:-TestReal}"
mkdir -p "${BASE_DIR}" "${DA_DIR}"

# Default paths the task4 train script writes to:
case "${MODEL}" in
    yolo)
        BASELINE_CKPT_DEFAULT="${BASE_DIR}/runs/yolo_syn_baseline/weights/best.pt"
        ADAPTED_CKPT_DEFAULT="${DA_DIR}/runs/yolo_syn_da/weights/best.pt"
        ;;
    frcnn)
        BASELINE_CKPT_DEFAULT="${BASE_DIR}/frcnn_ce_best.pt"
        ADAPTED_CKPT_DEFAULT="${DA_DIR}/da_frcnn_best.pt"
        ;;
    detr)
        BASELINE_CKPT_DEFAULT="${BASE_DIR}/ddetr_exp1_best"
        ADAPTED_CKPT_DEFAULT="${DA_DIR}/da_detr_best"
        ;;
esac
BASELINE_CKPT="${BASELINE_CKPT:-${BASELINE_CKPT_DEFAULT}}"
ADAPTED_CKPT="${ADAPTED_CKPT:-${ADAPTED_CKPT_DEFAULT}}"

case "${MODE}" in
    train)
        # baseline output goes to BASE_DIR; DA goes to DA_DIR
        if [[ "${METHOD}" == "none" ]]; then
            OUT="${BASE_DIR}"
        else
            OUT="${DA_DIR}"
        fi
        python -m task4.train \
            --model-type "${MODEL}" --adaptation "${METHOD}" \
            --input-dir "${INPUT_DIR}" \
            --train-split-syn "${TRAIN_SYN}" \
            --train-split-real "${TRAIN_REAL}" \
            --test-split-real "${TEST_REAL}" \
            --output-dir "${OUT}" \
            --epochs "${EPOCHS}" --batch "${BATCH}" --device "${DEVICE}"
        ;;
    evaluate)
        python -m task4.evaluate \
            --model-type "${MODEL}" --input-dir "${INPUT_DIR}" \
            --test-split "${TEST_REAL}" \
            --baseline-ckpt "${BASELINE_CKPT}" \
            --adapted-ckpt  "${ADAPTED_CKPT}" \
            --output "${OUTPUT_DIR}/${MODEL}_eval" --device "${DEVICE}"
        ;;
    visualize)
        python -m task4.visualize \
            --model-type "${MODEL}" --input-dir "${INPUT_DIR}" \
            --test-split "${TEST_REAL}" \
            --baseline-ckpt "${BASELINE_CKPT}" \
            --adapted-ckpt  "${ADAPTED_CKPT}" \
            --output "${OUTPUT_DIR}/${MODEL}_viz" --device "${DEVICE}"
        ;;
    *)
        echo "Unknown mode: ${MODE}"; exit 1 ;;
esac
