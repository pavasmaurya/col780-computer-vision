import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

def plot_individual_training_curves(log_dir="./outputs", save_dir="./plots"):
    """Generates and saves individual training curves for every log file found."""
    os.makedirs(save_dir, exist_ok=True)
    log_files = glob.glob(os.path.join(log_dir, "*_logs.csv"))
    
    if not log_files:
        print(f"No log files found in {log_dir}. Please check your paths.")
        return

    for file_path in log_files:
        model_name = os.path.basename(file_path).replace("_logs.csv", "")
        df = pd.read_csv(file_path)
        
        epochs = df['epoch']
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Training Trajectory: {model_name}', fontsize=16)

        # Plot 1: Loss
        ax1.plot(epochs, df['train_loss'], label='Train Loss', marker='o', linestyle='-')
        ax1.plot(epochs, df['val_loss'], label='Validation Loss', marker='s', linestyle='--')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Loss vs Epochs')
        ax1.legend()
        ax1.grid(True)

        # Plot 2: Metrics (Accuracy & AUC)
        ax2.plot(epochs, df['val_acc'], label='Validation Accuracy', marker='^', color='green')
        ax2.plot(epochs, df['val_auc'], label='Validation Macro-AUC', marker='d', color='purple')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Score')
        ax2.set_title('Metrics vs Epochs')
        ax2.legend()
        ax2.grid(True)

        # Save the plot
        plt.tight_layout()
        save_path = os.path.join(save_dir, f"{model_name}_plot.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"Saved plot: {save_path}")

def plot_comparison(log_dir="./outputs", save_dir="./plots"):
    """Generates a combined plot comparing the Validation AUC of all models."""
    log_files = glob.glob(os.path.join(log_dir, "*_logs.csv"))
    
    plt.figure(figsize=(10, 6))
    
    for file_path in log_files:
        model_name = os.path.basename(file_path).replace("_logs.csv", "")
        df = pd.read_csv(file_path)
        plt.plot(df['epoch'], df['val_auc'], label=model_name, marker='o')

    plt.xlabel('Epoch')
    plt.ylabel('Validation Macro-AUC')
    plt.title('Comparison of Validation AUC Across All Models')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True)
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "Combined_AUC_Comparison.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved comparison plot: {save_path}")

if __name__ == "__main__":
    print("[*] Generating Individual Plots...")
    plot_individual_training_curves()
    
    print("\n[*] Generating Comparison Plot...")
    plot_comparison()
    print("\nDone! Check the './plots' folder.")