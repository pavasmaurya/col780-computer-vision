import argparse
import torch
import os
from torch.utils.data import DataLoader
from load_data import CropData 
from model import ResNet18Task1, ResNet18_SE_Task1_2, DeiT3_Task2_1, DeiT3_DyT_Task2_2
from train import ModelTrainer

def main():
    parser = argparse.ArgumentParser(description="Assignment 3: Land-Use Classification Training Script")
    
    #Task and Model Selection
    parser.add_argument('--task', type=str, required=True, choices=['1.1', '1.2', '2.1', '2.2'], 
                        help="Specify the assignment subtask to run.")
    parser.add_argument('--loss', type=str, default='CE', choices=['CE', 'Focal'], 
                        help="Choose the loss function: 'CE' (CrossEntropy) or 'Focal'.")
    
    #Data Paths
    parser.add_argument('--img_dir', type=str, required=True, help="Path to the directory containing image files.")
    parser.add_argument('--train_csv', type=str, required=True, help="Path to the training CSV file.")
    parser.add_argument('--val_csv', type=str, required=True, help="Path to the validation CSV file.")
    
    #Hyperparameters
    parser.add_argument('--batch_size', type=int, default=32, help="Training and validation batch size.")
    parser.add_argument('--epochs', type=int, default=10, help="Total number of training epochs.")
    parser.add_argument('--lr', type=float, default=1e-4, help="Learning rate for the Adam optimizer.")
    
    #Focal Loss Parameters (used only if --loss Focal)
    parser.add_argument('--focal_alpha', type=float, default=1.0, help="Alpha weight for Focal Loss.")
    parser.add_argument('--focal_gamma', type=float, default=2.0, help="Gamma focusing parameter for Focal Loss.")
    
    #Output
    parser.add_argument('--output_dir', type=str, default='./outputs', help="Directory to save model weights and logs.")
    
    args = parser.parse_args()

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Utilizing device: {device}")

    # 1. Initialize Datasets and DataLoaders
    print("[*] Loading datasets...")
    train_dataset = CropData(img_dir_path=args.img_dir, csv_file_path=args.train_csv)
    val_dataset = CropData(img_dir_path=args.img_dir, csv_file_path=args.val_csv)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f"[*] Loaded {len(train_dataset)} training samples and {len(val_dataset)} validation samples.")

    # 2. Route the Model Selection
    print(f"[*] Initializing model for Task {args.task}...")
    num_classes = 10 
    
    if args.task == '1.1':
        model = ResNet18Task1(num_classes=num_classes)
        model_prefix = "ResNet18"
    elif args.task == '1.2':
        model = ResNet18_SE_Task1_2(num_classes=num_classes)
        model_prefix = "ResNet18_SE"
    elif args.task == '2.1':
        model = DeiT3_Task2_1(num_classes=num_classes)
        model_prefix = "DeiT3"
    elif args.task == '2.2':
        model = DeiT3_DyT_Task2_2(num_classes=num_classes)
        model_prefix = "DeiT3_DyT"
    else:
        raise ValueError("Invalid task provided.")

    # 3. Setup Trainer Configuration
    use_focal = (args.loss == 'Focal')
    
    model_name = f"Task{args.task}_{model_prefix}_{args.loss}"
    
    print(f"[*] Model Name: {model_name}")
    
    trainer = ModelTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        device=device,
        model_name=model_name,
        output_dir=args.output_dir,
        epochs=args.epochs,
        lr=args.lr,
        use_focal_loss=use_focal,
        focal_gamma=args.focal_gamma,
        focal_alpha=args.focal_alpha
    )

    # 4. Execute Training
    print("[*] Starting training sequence...")
    trainer.train()

if __name__ == "__main__":
    main()