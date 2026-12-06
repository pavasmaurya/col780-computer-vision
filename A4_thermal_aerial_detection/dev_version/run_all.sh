#!/usr/bin/env bash
# Master runbook for Assignment 4. Usage:
#
#   tmux new -s a4
#   cd ~/scratch/code/Assignment4
#   ./run_all.sh ~/scratch/data/BIRDSAI 2>&1 | tee outputs/run_all.log
#
# Env knobs (defaults give the FAST preset, ~10-12 h on a single A5000):
#   FAST_MODE=1           use the time-optimized hyperparameters (default)
#   FULL_MODE=1           use the standard hyperparameters (~28 h)
#   TASKS="1 2 3 4"       which tasks to run (default: "1 2 3 4")
#   MODEL=frcnn|yolo|detr  which model gets domain-adapted in Task 4 (default: frcnn)
#   SKIP_DONE=1           skip a step if its result file already exists (default: 1)
#   AMP=1                 mixed precision for tasks 2/3/4 (default: 1)
#   DEVICE=cuda           torch device (default: cuda)
#
# Override individual hyperparameters by exporting EPOCHS_T1, BATCH_T2, etc.

set -u
DATA="${1:-}"
if [[ -z "${DATA}" ]]; then
    echo "Usage: $0 <BIRDSAI_root>"
    exit 1
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

# Cache pretrained weights under the repo so a re-run from a fresh shell does
# not re-download.  HuggingFace, torchvision, and Ultralytics each respect
# different env vars.
export HF_HOME="${HF_HOME:-${HERE}/.cache/hf}"
export TORCH_HOME="${TORCH_HOME:-${HERE}/.cache/torch}"
export YOLO_CONFIG_DIR="${YOLO_CONFIG_DIR:-${HERE}/.cache/yolo}"
mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${YOLO_CONFIG_DIR}"

# IIT-D proxy if first-time download is being blocked; harmless if not needed.
if [[ -n "${USE_IITD_PROXY:-}" ]]; then
    export http_proxy=http://proxy22.iitd.ac.in:3128
    export https_proxy=http://proxy22.iitd.ac.in:3128
    export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy
fi

TASKS="${TASKS:-1 2 3 4}"
MODEL="${MODEL:-frcnn}"
DEVICE="${DEVICE:-cuda}"
SKIP_DONE="${SKIP_DONE:-1}"
# default folder names match the LILA real-data archives + the Kaggle synthetic
# archive which extracts to 'TrainSimulation/'
export TRAIN_SPLIT="${TRAIN_SPLIT:-TrainReal}"
export TEST_SPLIT="${TEST_SPLIT:-TestReal}"
export TRAIN_SYN="${TRAIN_SYN:-TrainSimulation}"
export TRAIN_REAL="${TRAIN_REAL:-TrainReal}"
export TEST_REAL="${TEST_REAL:-TestReal}"

if [[ "${FULL_MODE:-0}" == "1" ]]; then
    : "${EPOCHS_T1:=80}"  : "${EPOCHS_T2:=20}"  : "${EPOCHS_T3:=15}"  : "${EPOCHS_T4:=15}"
    : "${BATCH_T1:=16}"   : "${BATCH_T2:=4}"    : "${BATCH_T3:=2}"    : "${BATCH_T4:=2}"
    : "${IMGSZ_T1:=640}"  : "${MIN_T2:=640}"    : "${MAX_T2:=1024}"
    : "${WEIGHTS_INIT:=yolov8m.pt}"
    : "${AMP:=0}"
else
    # FAST_MODE defaults (target: ~10-12 h end-to-end on a single GPU)
    : "${EPOCHS_T1:=50}"  : "${EPOCHS_T2:=10}"  : "${EPOCHS_T3:=8}"   : "${EPOCHS_T4:=8}"
    : "${BATCH_T1:=16}"   : "${BATCH_T2:=8}"    : "${BATCH_T3:=2}"    : "${BATCH_T4:=4}"
    : "${IMGSZ_T1:=640}"  : "${MIN_T2:=512}"    : "${MAX_T2:=832}"
    : "${WEIGHTS_INIT:=yolov8s.pt}"   # smaller YOLO -> 2x faster
    : "${AMP:=1}"
fi
export AMP DEVICE

mkdir -p outputs/plots
LOG="outputs/run_all.log"
TS() { date '+%Y-%m-%d %H:%M:%S'; }

want()    { [[ " ${TASKS} " == *" $1 "* ]]; }
have()    { [[ -f "$1" ]]; }
section() {
    echo
    echo "================================================================"
    echo "[$(TS)] $*"
    echo "================================================================"
}
run_step() {
    # run_step <skip-if-this-file-exists> <name> <cmd...>
    local sentinel="$1"; shift
    local name="$1"; shift
    if [[ "${SKIP_DONE}" == "1" && -n "${sentinel}" && -e "${sentinel}" ]]; then
        echo "[$(TS)] SKIP  ${name}  (already have ${sentinel})"
        return 0
    fi
    section "BEGIN ${name}"
    echo "  cmd: $*"
    if "$@"; then
        echo "[$(TS)] OK    ${name}"
    else
        echo "[$(TS)] FAIL  ${name} (continuing)"
    fi
}

# --------------------------- Task 1: YOLO ---------------------------
if want 1; then
    EPOCHS="${EPOCHS_T1}" BATCH="${BATCH_T1}" IMGSZ="${IMGSZ_T1}" \
        WEIGHTS_INIT="${WEIGHTS_INIT}" \
        run_step "outputs/task1/best.pt" "task1.train"     bash task1/task1.sh train     "${DATA}"
    run_step "outputs/task1/task1_results.json" "task1.evaluate" bash task1/task1.sh evaluate "${DATA}"
    run_step "" "task1.visualize" bash task1/task1.sh visualize "${DATA}"
fi

# --------------------------- Task 2: Faster R-CNN ---------------------------
if want 2; then
    EPOCHS="${EPOCHS_T2}" BATCH="${BATCH_T2}" MIN_SIZE="${MIN_T2}" MAX_SIZE="${MAX_T2}" \
        run_step "outputs/task2/frcnn_ce_best.pt" "task2.train.ce" \
            bash task2/task2.sh ce train "${DATA}"
    EPOCHS="${EPOCHS_T2}" BATCH="${BATCH_T2}" MIN_SIZE="${MIN_T2}" MAX_SIZE="${MAX_T2}" \
        run_step "outputs/task2/frcnn_focal_best.pt" "task2.train.focal" \
            bash task2/task2.sh focal train "${DATA}"
    MIN_SIZE="${MIN_T2}" MAX_SIZE="${MAX_T2}" \
        run_step "outputs/task2/task2_results.json" "task2.evaluate.both" \
            bash task2/task2.sh both evaluate "${DATA}"
    run_step "" "task2.viz.ce"    bash task2/task2.sh ce    visualize "${DATA}"
    run_step "" "task2.viz.focal" bash task2/task2.sh focal visualize "${DATA}"
fi

# --------------------------- Task 3: Deformable DETR ---------------------------
if want 3; then
    EPOCHS="${EPOCHS_T3}" BATCH="${BATCH_T3}" \
        run_step "" "task3.evaluate.pretrained" \
            bash task3/task3.sh pretrained evaluate "${DATA}"
    EPOCHS="${EPOCHS_T3}" BATCH="${BATCH_T3}" \
        run_step "outputs/task3/ddetr_exp1_best/config.json" "task3.train.exp1" \
            bash task3/task3.sh exp1 train "${DATA}"
    EPOCHS="${EPOCHS_T3}" BATCH="${BATCH_T3}" \
        run_step "outputs/task3/ddetr_exp2_best/config.json" "task3.train.exp2" \
            bash task3/task3.sh exp2 train "${DATA}"
    EPOCHS="${EPOCHS_T3}" BATCH="${BATCH_T3}" \
        run_step "outputs/task3/ddetr_exp3_best/config.json" "task3.train.exp3" \
            bash task3/task3.sh exp3 train "${DATA}"
    run_step "outputs/task3/task3_results.json" "task3.evaluate.all" \
        bash task3/task3.sh all evaluate "${DATA}"
    run_step "" "task3.viz.exp1" bash task3/task3.sh exp1 visualize "${DATA}"
fi

# --------------------------- Task 4: Domain Adaptation ---------------------------
if want 4; then
    EPOCHS="${EPOCHS_T4}" BATCH="${BATCH_T4}" \
        run_step "outputs/task4/${MODEL}_baseline" "task4.baseline.train" \
            bash task4/task4.sh "${MODEL}" none train "${DATA}"
    EPOCHS="${EPOCHS_T4}" BATCH="${BATCH_T4}" \
        run_step "outputs/task4/${MODEL}_da" "task4.adapted.train" \
            bash task4/task4.sh "${MODEL}" da train "${DATA}"
    run_step "outputs/task4/${MODEL}_eval/task4_results.json" "task4.evaluate" \
        bash task4/task4.sh "${MODEL}" da evaluate "${DATA}"
    run_step "" "task4.visualize" \
        bash task4/task4.sh "${MODEL}" da visualize "${DATA}"
fi

# --------------------------- Plots ---------------------------
section "Generating training-curve plots"
for f in outputs/task2/history_ce.json outputs/task2/history_focal.json \
         outputs/task3/history_exp1.json outputs/task3/history_exp2.json outputs/task3/history_exp3.json \
         outputs/task4/${MODEL}_da/history_da_frcnn.json outputs/task4/${MODEL}_da/history_da_detr.json; do
    if [[ -f "$f" ]]; then
        name=$(basename "$f" .json)
        python -m common.plot_history --history "$f" \
            --output "outputs/plots/${name}.png" --title "$name" || true
    fi
done

section "ALL DONE.  tables: outputs/<task>/task*_results.md   plots: outputs/plots/"
