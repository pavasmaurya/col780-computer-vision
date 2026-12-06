#!/usr/bin/env bash
# Task 1: YOLO single-stage detection (Real -> Real).
#
# Usage:
#   ./task1.sh train    <input_dir>
#   ./task1.sh evaluate <input_dir>
#   ./task1.sh visualize <input_dir>
#
# Optional env overrides:
#   OUTPUT_DIR   default: ../outputs/task1
#   WEIGHTS_INIT default: yolov8m.pt
#   WEIGHTS      default: $OUTPUT_DIR/best.pt        (used by evaluate/visualize)
#   EPOCHS       default: 80
#   IMGSZ        default: 640
#   BATCH        default: 16
#   DEVICE       default: 0
#   TRAIN_SPLIT  default: TrainReal
#   TEST_SPLIT   default: TestReal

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
            --imgsz "${IMGSZ}" --epochs "${EPOCHS}" --batch "${BATCH}" --device "${DEVICE}"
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
