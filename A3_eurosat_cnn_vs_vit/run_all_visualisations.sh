#!/bin/bash

IMG_DIR="./A3_Dataset"
TEST_CSV="./A3_Dataset/test.csv"
WEIGHTS_DIR="./outputs"
OUTPUT_DIR="./outputs/visualizations"

TASKS=("1.1" "1.2" "2.1" "2.2")
LOSSES=("CE" "Focal")

echo "======================================================"
echo "Starting Visualization Generation..."
echo "======================================================"

for task in "${TASKS[@]}"; do
    for loss in "${LOSSES[@]}"; do
        
        echo "Processing Task $task ($loss)..."
        python gradcam.py \
            --task $task \
            --loss $loss \
            --img_dir "$IMG_DIR" \
            --test_csv "$TEST_CSV" \
            --weights_dir "$WEIGHTS_DIR" \
            --output_dir "$OUTPUT_DIR"
            
    done
done

echo "======================================================"
echo "All visualizations generated! Check $OUTPUT_DIR"
echo "======================================================"