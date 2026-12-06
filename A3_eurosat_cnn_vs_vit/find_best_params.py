import os
import glob
import pandas as pd

def main():
    tuning_base_dir = "./outputs/tuning"
    configs_csv_path = os.path.join(tuning_base_dir, "tuning_configs.csv")
    
    if not os.path.exists(configs_csv_path):
        print("Tuning configs not found. Have you run tune_focal.py yet?")
        return
        
    configs_df = pd.read_csv(configs_csv_path)
    best_results = []
    
    tasks = ['1.1', '1.2', '2.1', '2.2']
    
    for task in tasks:
        task_df = configs_df[configs_df['Task'] == float(task) if isinstance(configs_df['Task'].iloc[0], float) else configs_df['Task'] == str(task)]
        if task_df.empty:
            # Fallback for type issues
            task_df = configs_df[configs_df['Task'].astype(str) == str(task)]
            
        best_auc = 0.0
        best_trial = None
        best_epoch = 0
        
        for _, row in task_df.iterrows():
            trial_dir = row['Output_Dir']
            # Find the log file in this directory
            log_files = glob.glob(os.path.join(trial_dir, "*_logs.csv"))
            
            if not log_files:
                continue
                
            log_file = log_files[0]
            try:
                logs_df = pd.read_csv(log_file)
                # Find the max validation AUC in this run
                max_auc_idx = logs_df['val_auc'].idxmax()
                max_auc = logs_df.loc[max_auc_idx, 'val_auc']
                
                if max_auc > best_auc:
                    best_auc = max_auc
                    best_trial = row
                    best_epoch = logs_df.loc[max_auc_idx, 'epoch']
            except Exception as e:
                print(f"Error reading {log_file}: {e}")
                
        if best_trial is not None:
            best_results.append({
                "Task": task,
                "Best_Trial": best_trial['Trial_ID'],
                "Val_AUC": best_auc,
                "Best_Epoch": best_epoch,
                "LR": best_trial['Learning_Rate'],
                "Batch_Size": best_trial['Batch_Size'],
                "Focal_Gamma": best_trial['Focal_Gamma'],
                "Focal_Alpha": best_trial['Focal_Alpha'],
                "Weight_Path": os.path.join(best_trial['Output_Dir'], f"Task{task}_*_Focal_best.pth")
            })

    print("======================================================")
    print("BEST HYPERPARAMETERS DISCOVERED")
    print("======================================================")
    best_df = pd.DataFrame(best_results)
    print(best_df.to_string(index=False))
    
    best_df.to_csv("best_tuning_results.csv", index=False)
    print("\nSaved summary to best_tuning_results.csv")

if __name__ == "__main__":
    main()