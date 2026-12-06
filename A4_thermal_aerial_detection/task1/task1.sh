#!/usr/bin/env bash
# Task 1: YOLO single-stage detection (Real -> Real).
#
# Usage:
#   ./task1.sh train     <input_dir>
#   ./task1.sh evaluate  <input_dir>
#   ./task1.sh visualize <input_dir>

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${HERE}/.." && pwd)"
cd "${ROOT}"

MODE="${1:-}"
INPUT_DIR="${2:-}"
if [[ -z "${MODE}" || -z "${INPUT_DIR}" ]]; then
    echo "Usage: $0 <train|evaluate|visualize> <input_dir>"
    exit 1
fi

OUTPUT_DIR="${OUTPUT_DIR:-${ROOT}/outputs/task1}"
WEIGHTS_INIT="${WEIGHTS_INIT:-yolov8m.pt}"
WEIGHTS="${WEIGHTS:-${OUTPUT_DIR}/best.pt}"
EPOCHS="${EPOCHS:-80}"
IMGSZ="${IMGSZ:-640}"
BATCH="${BATCH:-16}"
DEVICE="${DEVICE:-0}"
TRAIN_SPLIT="${TRAIN_SPLIT:-TrainReal}"
TEST_SPLIT="${TEST_SPLIT:-TestReal}"

mkdir -p "${OUTPUT_DIR}"

case "${MODE}" in
    train)
        python -m task1.train \
            --input-dir "${INPUT_DIR}" \
            --train-split "${TRAIN_SPLIT}" --test-split "${TEST_SPLIT}" \
            --output-dir "${OUTPUT_DIR}" \
            --weights "${WEIGHTS_INIT}" \
            --imgsz "${IMGSZ}" --epochs "${EPOCHS}" --batch "${BATCH}" --device "${DEVICE}" \
            --lr0 "${LR0:-0.005}" --weight-decay "${WD:-5e-4}" \
            --mosaic "${MOSAIC:-1.0}" --mixup "${MIXUP:-0.15}" --copy-paste "${COPY_PASTE:-0.3}" \
            --close-mosaic "${CLOSE_MOSAIC:-10}" --patience "${PATIENCE:-15}" \
            --name "${YOLO_RUN_NAME:-yolov8m_real}"
        ;;
    evaluate)
        python -m task1.evaluate \
            --input-dir "${INPUT_DIR}" --test-split "${TEST_SPLIT}" \
            --weights "${WEIGHTS}" --imgsz "${IMGSZ}" --device "${DEVICE}" \
            --output "${OUTPUT_DIR}"
        ;;
    visualize)
        python -m task1.visualize \
            --input-dir "${INPUT_DIR}" --test-split "${TEST_SPLIT}" \
            --weights "${WEIGHTS}" --imgsz "${IMGSZ}" --device "${DEVICE}" \
            --output "${OUTPUT_DIR}/viz"
        ;;
    *)
        echo "Unknown mode: ${MODE}"; exit 1 ;;
esac
