Assignment 3: Multiclass Land-use Classification in Satellite Imagery

This repository contains the complete codebase for training, evaluating, and visualizing Convolutional Neural Networks (ResNet-18) and Vision Transformers (DeiT-3) for land-use classification.
1. Environment Setup

The code requires Python 3.9+ and PyTorch. To install all required dependencies, run:
Bash

pip install -r requirements.txt

2. Directory Structure

Before running any scripts, ensure the dataset is unzipped and placed in the root directory alongside the python scripts:
Plaintext

A3_Dataset/
├── train.csv
├── val.csv
├── test.csv
└── [10 Class Folders containing .jpg images]

3. Training Instructions (main.py)

The main.py script handles all training. It uses command-line arguments to prevent hardcoding.

Required Arguments:

    --task: 1.1, 1.2, 2.1, or 2.2

    --loss: CE (CrossEntropy) or Focal

    --img_dir, --train_csv, --val_csv: Paths to data

Example Training Commands for Each Task:

Task 1.1 (ResNet-18 Baseline):
Bash

python main.py --task 1.1 --loss CE --img_dir ./A3_Dataset --train_csv ./A3_Dataset/train.csv --val_csv ./A3_Dataset/val.csv --epochs 10 --batch_size 32

Task 1.2 (ResNet-18 + SE Blocks):
Bash

python main.py --task 1.2 --loss Focal --img_dir ./A3_Dataset --train_csv ./A3_Dataset/train.csv --val_csv ./A3_Dataset/val.csv --epochs 10 --batch_size 32

Task 2.1 (DeiT-3 Small):
Bash

python main.py --task 2.1 --loss CE --img_dir ./A3_Dataset --train_csv ./A3_Dataset/train.csv --val_csv ./A3_Dataset/val.csv --epochs 10 --batch_size 32

Task 2.2 (DeiT-3 + Dynamic Tanh / No Normalization):
Bash

python main.py --task 2.2 --loss Focal --img_dir ./A3_Dataset --train_csv ./A3_Dataset/train.csv --val_csv ./A3_Dataset/val.csv --epochs 10 --batch_size 32

(Note: Training outputs and best model .pth checkpoints are automatically saved to the ./outputs directory).
4. Testing & Inference Instructions (inference.py)

The inference.py script loads a trained model, evaluates it on the test set, and appends the metrics (Accuracy, Macro-F1, Macro-AUC) to final_test_results.csv.
Example Testing Commands for Each Task:

Task 1.1 Evaluation:
Bash

python inference.py --task 1.1 --loss CE --img_dir ./A3_Dataset --test_csv ./A3_Dataset/test.csv --weights_dir ./outputs

Task 1.2 Evaluation:
Bash

python inference.py --task 1.2 --loss Focal --img_dir ./A3_Dataset --test_csv ./A3_Dataset/test.csv --weights_dir ./outputs

Task 2.1 Evaluation:
Bash

python inference.py --task 2.1 --loss CE --img_dir ./A3_Dataset --test_csv ./A3_Dataset/test.csv --weights_dir ./outputs

Task 2.2 Evaluation:
Bash

python inference.py --task 2.2 --loss Focal --img_dir ./A3_Dataset --test_csv ./A3_Dataset/test.csv --weights_dir ./outputs

5. Visualizations & Plots
Generating Metrics Plots

To generate Loss and Accuracy/AUC trajectory plots from the training logs:
Bash

python plot_metrics.py

(Plots are saved to ./plots)
Generating Grad-CAM and Attention Maps

To generate visual overlays (Bonus Tasks 3.1 & 3.2) for a specific model across a sample of all 10 classes:
Bash

python gradcam.py --task 1.1 --loss CE --img_dir ./A3_Dataset --test_csv ./A3_Dataset/test.csv --weights_dir ./outputs

(Outputs are saved as high-resolution grids in ./outputs/visualizations)
6. Automated Bash Scripts

For convenience, you can execute all 8 model variations sequentially using the provided bash scripts. Make sure they are executable first (chmod +x <script_name>.sh).

    Train all models: ./run_all_experiments.sh

    Test all models: ./run_all_inference.sh

    Visualize all models: ./run_all_visualisations.sh

7. Trained Model Weights

Because the trained .pth files exceed the Moodle 25MB submission limit, they are hosted externally.

Download all best model weights here:
https://drive.google.com/drive/folders/1lzQB1EyGGnH7Wb1CzJ2Qqpzy2hXtnDF1?usp=drive_link

(Note to Evaluator: To run the inference or visualization scripts, please download these weights and place them inside the ./outputs directory).