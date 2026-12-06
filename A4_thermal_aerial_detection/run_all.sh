#!/usr/bin/env bash
# Reproduce the full pipeline (train + evaluate + visualize) for all four tasks.
# Usage:  ./run_all.sh <BIRDSAI_root>

set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

INPUT_DIR="${1:-}"
if [[ -z "${INPUT_DIR}" ]]; then
    echo "Usage: $0 <BIRDSAI_root>"; exit 1
fi

# ---------------- Task 1: YOLO Real -> Real ----------------
echo "================ Task 1: YOLO ================"
bash task1/task1.sh train      "${INPUT_DIR}"
bash task1/task1.sh evaluate   "${INPUT_DIR}"
bash task1/task1.sh visualize  "${INPUT_DIR}"

# ---------------- Task 2: Faster R-CNN + FPN ----------------
echo "================ Task 2: Faster R-CNN ================"
AMP=1 bash task2/task2.sh ce    train     "${INPUT_DIR}"
AMP=1 bash task2/task2.sh focal train     "${INPUT_DIR}"
bash task2/task2.sh both        evaluate  "${INPUT_DIR}"
bash task2/task2.sh ce          visualize "${INPUT_DIR}"
bash task2/task2.sh focal       visualize "${INPUT_DIR}"

# ---------------- Task 3: Deformable DETR ----------------
echo "================ Task 3: Deformable DETR ================"
AMP=1 EPOCHS=15 BATCH=2 bash task3/task3.sh exp1 train    "${INPUT_DIR}"
AMP=1 EPOCHS=5  BATCH=2 bash task3/task3.sh exp2 train    "${INPUT_DIR}"
AMP=1 EPOCHS=5  BATCH=2 bash task3/task3.sh exp3 train    "${INPUT_DIR}"
bash task3/task3.sh all  evaluate  "${INPUT_DIR}"
bash task3/task3.sh exp1 visualize "${INPUT_DIR}"

# ---------------- Task 4: Domain Adaptation (Syn -> Real) ----------------
echo "================ Task 4: Domain Adaptation ================"
EPOCHS=15 bash task4/task4.sh yolo none train    "${INPUT_DIR}"
EPOCHS=15 bash task4/task4.sh yolo da   train    "${INPUT_DIR}"
bash task4/task4.sh yolo da evaluate  "${INPUT_DIR}"
bash task4/task4.sh yolo da visualize "${INPUT_DIR}"

# ---------------- Plots ----------------
python -m common.make_loss_plots --outputs "${HERE}/outputs"

echo "All tasks done. See outputs/ and report/."
