import os
import random
import pandas as pd
import subprocess

def main():
    #Search Space
    learning_rates = [1e-3, 1e-4, 1e-5]
    batch_sizes = [16, 32] 
    epochs_list = [10, 15]
    focal_gammas = [1.0, 2.0, 3.0]
    focal_alphas = [0.5, 0.75, 1.0]

    tasks = ['1.1', '1.2', '2.1', '2.2']
    num_trials_per_task = 10  # Randomly sample 10 combinations per task
    
    # Base paths
    img_dir = "./A3_Dataset"
    train_csv = "./A3_Dataset/train.csv"
    val_csv = "./A3_Dataset/validation.csv"
    tuning_base_dir = "./outputs/tuning"
    
    os.makedirs(tuning_base_dir, exist_ok=True)
    
    all_configs = []


    for task in tasks:
        print(f"\n[*] Generating trials for Task {task}")
        seen_combos = set()
        trials_generated = 0
        
        while trials_generated < num_trials_per_task:
            # Randomly sample parameters
            lr = random.choice(learning_rates)
            bs = random.choice(batch_sizes)
            ep = random.choice(epochs_list)
            gamma = random.choice(focal_gammas)
            alpha = random.choice(focal_alphas)
            
            combo = (lr, bs, ep, gamma, alpha)
            if combo in seen_combos:
                continue
            seen_combos.add(combo)
            
            trial_id = f"trial_{trials_generated}"
            trial_output_dir = os.path.join(tuning_base_dir, f"Task{task}", trial_id)
            os.makedirs(trial_output_dir, exist_ok=True)
            
            # Record the config
            all_configs.append({
                "Task": task,
                "Trial_ID": trial_id,
                "Learning_Rate": lr,
                "Batch_Size": bs,
                "Epochs": ep,
                "Focal_Gamma": gamma,
                "Focal_Alpha": alpha,
                "Output_Dir": trial_output_dir
            })
            
            # Construct the command
            cmd = [
                "python", "main.py",
                "--task", task,
                "--loss", "Focal",
                "--img_dir", img_dir,
                "--train_csv", train_csv,
                "--val_csv", val_csv,
                "--output_dir", trial_output_dir,
                "--lr", str(lr),
                "--batch_size", str(bs),
                "--epochs", str(ep),
                "--focal_gamma", str(gamma),
                "--focal_alpha", str(alpha)
            ]
            
            print(f"  -> Running {trial_id}: LR={lr}, BS={bs}, Ep={ep}, G={gamma}, A={alpha}")
            
            # Execute the command
            subprocess.run(cmd)
            
            trials_generated += 1

    configs_df = pd.DataFrame(all_configs)
    configs_csv_path = os.path.join(tuning_base_dir, "tuning_configs.csv")
    configs_df.to_csv(configs_csv_path, index=False)
    print(f"\n[*] Tuning complete! All configurations saved to {configs_csv_path}")

if __name__ == "__main__":
    main()