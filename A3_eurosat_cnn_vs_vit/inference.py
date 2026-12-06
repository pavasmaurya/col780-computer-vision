import argparse
import os
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
import pandas as pd
from load_data import CropData
from model import ResNet18Task1, ResNet18_SE_Task1_2, DeiT3_Task2_1, DeiT3_DyT_Task2_2

def compute_metrics(y_true, y_logits):
    y_prob = F.softmax(torch.tensor(y_logits), dim=1).numpy()
    y_pred = np.argmax(y_logits, axis=1)
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    return acc, f1, auc

def evaluate_model(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            
            all_preds.extend(outputs.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return compute_metrics(np.array(all_labels), np.array(all_preds))

def main():
    parser = argparse.ArgumentParser(description="Single Model Inference Script")
    
    #Task and Model Selection
    parser.add_argument('--task', type=str, required=True, choices=['1.1', '1.2', '2.1', '2.2'])
    parser.add_argument('--loss', type=str, required=True, choices=['CE', 'Focal'])
    
    #Data Paths
    parser.add_argument('--img_dir', type=str, required=True)
    parser.add_argument('--test_csv', type=str, required=True)
    
    #Output & Weight Paths
    parser.add_argument('--weights_dir', type=str, default='./outputs', help="Directory where best.pth files are saved")
    parser.add_argument('--results_csv', type=str, default='final_test_results.csv', help="CSV to append results to")
    parser.add_argument('--batch_size', type=int, default=32)
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 10

    # 1. Route the Model Selection and construct name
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

    model_name = f"Task{args.task}_{model_prefix}_{args.loss}"
    weight_path = os.path.join(args.weights_dir, f"{model_name}_best.pth")

    print(f"[*] Starting inference for: {model_name}")

    if not os.path.exists(weight_path):
        print(f"[!] Error: Weights not found at {weight_path}. Skipping.")
        return

    # 2. Load Weights and Data
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model = model.to(device)

    test_dataset = CropData(img_dir_path=args.img_dir, csv_file_path=args.test_csv)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)

    # 3. Evaluate
    acc, f1, auc = evaluate_model(model, test_loader, device)
    print(f"[*] Results -> Acc: {acc:.4f} | F1: {f1:.4f} | AUC: {auc:.4f}")

    # 4. Save/Append Results to CSV
    result_dict = {
        "Model": [model_name], 
        "Test_Accuracy": [acc], 
        "Test_Macro_F1": [f1], 
        "Test_Macro_AUC": [auc]
    }
    df = pd.DataFrame(result_dict)

    if os.path.exists(args.results_csv):
        df.to_csv(args.results_csv, mode='a', header=False, index=False)
    else:
        df.to_csv(args.results_csv, mode='w', header=True, index=False)
        
    print(f"[*] Successfully appended results to {args.results_csv}\n")

if __name__ == "__main__":
    main()