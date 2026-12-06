import os
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
import copy

def compute_metrics(y_true, y_logits):
    y_prob = F.softmax(torch.tensor(y_logits), dim=1).numpy()
    y_pred = np.argmax(y_logits, axis=1)
    
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro')
    auc = roc_auc_score(y_true, y_prob, multi_class='ovr', average='macro')
    
    return acc, f1, auc

class FocalLoss(nn.Module):
    def __init__(self, alpha=1.0, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss) 
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss

class ModelTrainer:
    def __init__(self, model, train_loader, val_loader, device, model_name,
                 output_dir="outputs", epochs=10, lr=1e-4, use_focal_loss=False, 
                 focal_gamma=2.0, focal_alpha=1.0):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.model_name = model_name
        self.output_dir = output_dir
        
        os.makedirs(self.output_dir, exist_ok=True)

        self.checkpoint_path = os.path.join(self.output_dir, f"{self.model_name}_checkpoint.pth")
        self.best_model_path = os.path.join(self.output_dir, f"{self.model_name}_best.pth")
        self.log_path = os.path.join(self.output_dir, f"{self.model_name}_logs.csv")
        
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        
        self.use_focal_loss = use_focal_loss
        if self.use_focal_loss:
            self.criterion = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        else:
            self.criterion = nn.CrossEntropyLoss()

        self.best_auc = 0.0
        self.start_epoch = 0
        
        self.history = {
            'epoch': [], 'train_loss': [], 'val_loss': [], 
            'val_acc': [], 'val_f1': [], 'val_auc': []
        }

        # Check for existing checkpoint to resume training
        if os.path.exists(self.checkpoint_path):
            self._load_checkpoint()

    def _load_checkpoint(self):
        print(f"[*] Found existing checkpoint for '{self.model_name}'. Resuming training...")
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.start_epoch = checkpoint['epoch'] + 1
        self.best_auc = checkpoint['best_auc']
        self.history = checkpoint['history']
        
        print(f"[*] Resuming from Epoch {self.start_epoch + 1} | Previous Best AUC: {self.best_auc:.4f}")

    def _save_checkpoint(self, epoch):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_auc': self.best_auc,
            'history': self.history
        }
        torch.save(checkpoint, self.checkpoint_path)

    def _save_logs(self):
        keys = self.history.keys()
        length = len(self.history['epoch'])
        
        with open(self.log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(keys) # Write headers
            for i in range(length):
                writer.writerow([self.history[k][i] for k in keys])

    def train_epoch(self):
        self.model.train()
        running_loss = 0.0
        
        for inputs, labels in self.train_loader:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            
            self.optimizer.zero_grad()
            
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            
        return running_loss / len(self.train_loader.dataset)

    def evaluate(self, loader):
        self.model.eval()
        running_loss = 0.0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in loader:
                inputs = inputs.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = self.criterion(outputs, labels)
                
                running_loss += loss.item() * inputs.size(0)
                
                all_preds.extend(outputs.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
        epoch_loss = running_loss / len(loader.dataset)
        acc, f1, auc = compute_metrics(np.array(all_labels), np.array(all_preds))
        
        return epoch_loss, acc, f1, auc

    def train(self):
        if self.start_epoch >= self.epochs:
            print(f"Model '{self.model_name}' has already completed {self.epochs} epochs. Training skipped.")
            return
            
        for epoch in range(self.start_epoch, self.epochs):
            print(f"\nEpoch {epoch+1}/{self.epochs}")
            print("-" * 15)
            
            train_loss = self.train_epoch()
            val_loss, val_acc, val_f1, val_auc = self.evaluate(self.val_loader)
            
            # Update history
            self.history['epoch'].append(epoch + 1)
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['val_f1'].append(val_f1)
            self.history['val_auc'].append(val_auc)
            
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | Val AUC: {val_auc:.4f}")
            
            # Check for best model
            if val_auc > self.best_auc:
                print(f"*** New best validation AUC ({self.best_auc:.4f} --> {val_auc:.4f}). Saving best model... ***")
                self.best_auc = val_auc
                torch.save(self.model.state_dict(), self.best_model_path)
            
            # Save checkpoint and logs at the end of every epoch
            self._save_checkpoint(epoch)
            self._save_logs()
                
        print(f"\nTraining complete for '{self.model_name}'. Best Validation AUC: {self.best_auc:.4f}")
        print(f"Artifacts saved in directory: {self.output_dir}/")