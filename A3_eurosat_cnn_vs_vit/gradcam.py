import argparse
import os
import torch
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from load_data import CropData
from model import ResNet18Task1, ResNet18_SE_Task1_2, DeiT3_Task2_1, DeiT3_DyT_Task2_2

def generate_gradcam(model, image_tensor, original_image_np, target_layer, target_class):
    model.eval()
    cam = GradCAM(model=model, target_layers=[target_layer])
    targets = [ClassifierOutputTarget(target_class)]
    grayscale_cam = cam(input_tensor=image_tensor, targets=targets)[0, :]
    visualization = show_cam_on_image(original_image_np, grayscale_cam, use_rgb=True)
    return visualization, grayscale_cam

class ViTAttentionExtractor:
    def __init__(self, wrapper_model):
        self.model = wrapper_model
        self.attention_map = None
        
        try:
            self.attn_module = self.model.model.blocks[-1].attn
            target_module = self.attn_module.qkv
            self.hook = target_module.register_forward_hook(self.save_qkv_and_compute_attn)
        except AttributeError:
            raise ValueError("Could not find the target qkv module. Check model architecture.")

    def save_qkv_and_compute_attn(self, module, input, output):
        B, N, C_times_3 = output.shape
        num_heads = self.attn_module.num_heads
        head_dim = (C_times_3 // 3) // num_heads
        scale = self.attn_module.scale
        qkv = output.reshape(B, N, 3, num_heads, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2] # q, k (Batch, Heads, Seq_Len, Head_Dim)
        attn = (q @ k.transpose(-2, -1)) * scale #(Batch, Heads, Seq_Len, Seq_Len)
        attn = attn.softmax(dim=-1)
        
        self.attention_map = attn.detach()

    def remove(self):
        self.hook.remove()

def generate_attention_map(model, image_tensor, original_image_np):
    model.eval()
    extractor = ViTAttentionExtractor(model)
    with torch.no_grad():
        _ = model(image_tensor)
        
    attentions = extractor.attention_map
    extractor.remove()
    attentions = torch.mean(attentions, dim=1).squeeze(0)
    cls_attention = attentions[0, 1:] 
    
    grid_size = int(np.sqrt(cls_attention.size(0)))
    cls_attention = cls_attention.reshape(grid_size, grid_size).cpu().numpy()
    cls_attention = (cls_attention - cls_attention.min()) / (cls_attention.max() - cls_attention.min() + 1e-8)
    
    attention_resized = cv2.resize(cls_attention, (original_image_np.shape[1], original_image_np.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * attention_resized), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
    
    overlay = 0.5 * original_image_np + 0.5 * heatmap
    overlay = np.clip(overlay, 0, 1)
    return overlay

def denormalize(tensor_img):
    """Reverses the ImageNet normalization to get a [0, 1] RGB numpy image for plotting."""
    mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
    std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)
    img_np = tensor_img.cpu().numpy()
    img_unnorm = (img_np * std) + mean
    img_unnorm = np.clip(img_unnorm, 0, 1)
    return np.moveaxis(img_unnorm, 0, -1) # Convert to (H, W, C)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Visualizations")
    parser.add_argument('--task', type=str, required=True, choices=['1.1', '1.2', '2.1', '2.2'])
    parser.add_argument('--loss', type=str, required=True, choices=['CE', 'Focal'])
    parser.add_argument('--img_dir', type=str, required=True)
    parser.add_argument('--test_csv', type=str, required=True)
    parser.add_argument('--weights_dir', type=str, default='./outputs')
    parser.add_argument('--output_dir', type=str, default='./outputs/visualizations')
    
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 10

    # 1. Initialize Model & Determine Target Layer for CNNs
    if args.task == '1.1':
        model = ResNet18Task1(num_classes)
        model_prefix = "ResNet18"
        target_layer = model.model.layer4[-1]
    elif args.task == '1.2':
        model = ResNet18_SE_Task1_2(num_classes)
        model_prefix = "ResNet18_SE"
        target_layer = model.layer4[-1]
    elif args.task == '2.1':
        model = DeiT3_Task2_1(num_classes)
        model_prefix = "DeiT3"
        target_layer = None
    elif args.task == '2.2':
        model = DeiT3_DyT_Task2_2(num_classes)
        model_prefix = "DeiT3_DyT"
        target_layer = None

    model_name = f"Task{args.task}_{model_prefix}_{args.loss}"
    weight_path = os.path.join(args.weights_dir, f"{model_name}_best.pth")

    if not os.path.exists(weight_path):
        print(f"[!] Weights not found for {model_name}. Skipping.")
        exit(0)
    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    model = model.to(device)
    
    save_dir = os.path.join(args.output_dir, model_name)
    os.makedirs(save_dir, exist_ok=True)
    print(f"[*] Generating combined visualization grid for {model_name}...")

    dataset = CropData(img_dir_path=args.img_dir, csv_file_path=args.test_csv)
    found_classes = {}
    
    for i in range(len(dataset)):
        img_tensor, label_idx = dataset[i]
        label = int(label_idx.item())
        
        if label not in found_classes:
            found_classes[label] = img_tensor
            if len(found_classes) == num_classes:
                break

    class_names = [
        "AnnualCrop", "Forest", "HerbaceousVeg", "Highway", "Industrial", 
        "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
    ]
    fig, axes = plt.subplots(4, 5, figsize=(16, 13))
    fig.suptitle(f"Visualizations: {model_name}", fontsize=20, y=0.98)
    for idx, class_idx in enumerate(sorted(found_classes.keys())):
        img_tensor = found_classes[class_idx]
        input_tensor = img_tensor.unsqueeze(0).to(device)
        rgb_img_np = denormalize(img_tensor)
        class_name = class_names[class_idx]
        
        if args.task in ['1.1', '1.2']:
            overlay, _ = generate_gradcam(model, input_tensor, rgb_img_np, target_layer, class_idx)
            suffix = "GradCAM"
        else:
            overlay = generate_attention_map(model, input_tensor, rgb_img_np)
            overlay = np.uint8(255 * overlay)
            suffix = "Attention"
        col = idx % 5
        row_group = idx // 5
        orig_row = row_group * 2
        overlay_row = orig_row + 1

        axes[orig_row, col].imshow(rgb_img_np)
        axes[orig_row, col].set_title(f"Orig: {class_name}", fontsize=11)
        axes[orig_row, col].axis('off')

        axes[overlay_row, col].imshow(overlay)
        axes[overlay_row, col].set_title(f"{suffix}", fontsize=11)
        axes[overlay_row, col].axis('off')
        
    plt.tight_layout()
    plt.subplots_adjust(top=0.93) 
    
    save_path = os.path.join(save_dir, f"{model_name}_All_Classes_Grid.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.close()
        
    print(f"[*] Saved combined grid to: {save_path}")