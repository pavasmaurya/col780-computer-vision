#!/bin/bash

# Define data paths
IMG_DIR="./A3_Dataset"
TEST_CSV="./A3_Dataset/test.csv"
WEIGHTS_DIR="./outputs"
RESULTS_CSV="final_test_results.csv"

if [ -f "$RESULTS_CSV" ]; then
    echo "Removing old $RESULTS_CSV..."
    rm "$RESULTS_CSV"
fi

# Define combinations
TASKS=("1.1" "1.2" "2.1" "2.2")
LOSSES=("CE" "Focal")

echo "======================================================"
echo "Starting Batch Inference on Test Set..."
echo "======================================================"

for task in "${TASKS[@]}"; do
    for loss in "${LOSSES[@]}"; do

        python inference.py \
            --task $task \
            --loss $loss \
            --img_dir "$IMG_DIR" \
            --test_csv "$TEST_CSV" \
            --weights_dir "$WEIGHTS_DIR" \
            --results_csv "$RESULTS_CSV"
            
    done
done

echo "======================================================"
echo "All inference jobs completed! Check $RESULTS_CSV"
echo "======================================================"