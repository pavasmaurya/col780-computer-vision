#!/bin/bash

IMG_DIR="./A3_Dataset"
TRAIN_CSV="./A3_Dataset/train.csv"
VAL_CSV="./A3_Dataset/validation.csv"
COMMON_ARGS="--img_dir $IMG_DIR --train_csv $TRAIN_CSV --val_csv $VAL_CSV --epochs 10 --batch_size 32"

# Array of tasks
TASKS=("1.1" "1.2" "2.1" "2.2")
LOSSES=("CE" "Focal")

echo "Starting all 8 training jobs..."

for task in "${TASKS[@]}"; do
    for loss in "${LOSSES[@]}"; do
        echo "======================================================"
        echo "Running Task $task with $loss Loss"
        echo "======================================================"
        python main.py --task $task --loss $loss $COMMON_ARGS
        
        echo "Completed Task $task with $loss Loss."
        echo ""
    done
done

echo "All 8 models have finished training!"