import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights
import timm
class ResNet18Task1(nn.Module):
    def __init__(self, num_classes=10):

        super(ResNet18Task1, self).__init__()

        self.model = resnet18(weights=ResNet18_Weights.DEFAULT)
        num_ftrs = self.model.fc.in_features
        
        self.model.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):

        return self.model(x)

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super(SEBlock, self).__init__()
        self.squeeze = nn.AdaptiveAvgPool2d(1)
        self.excitation = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        y = self.squeeze(x)
        y = self.excitation(y)
        return x * y.expand_as(x)

class ResNet18_SE_Task1_2(nn.Module):

    def __init__(self, num_classes=10, reduction=16):
        super(ResNet18_SE_Task1_2, self).__init__()
        resnet = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.se1 = SEBlock(64, reduction)
        self.se2 = SEBlock(128, reduction)
        self.se3 = SEBlock(256, reduction)
        self.se4 = SEBlock(512, reduction)
        self.avgpool = resnet.avgpool
        self.fc = nn.Linear(512, num_classes)
        
    def forward(self, x):
        # Stem
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # Stage 1 + SE
        x = self.layer1(x)
        x = self.se1(x)
        
        # Stage 2 + SE
        x = self.layer2(x)
        x = self.se2(x)
        
        # Stage 3 + SE
        x = self.layer3(x)
        x = self.se3(x)
        
        # Stage 4 + SE
        x = self.layer4(x)
        x = self.se4(x)
        
        # Classification Head
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x

class DeiT3_Task2_1(nn.Module):

    def __init__(self, num_classes=10):
        super(DeiT3_Task2_1, self).__init__()
        self.model = timm.create_model('deit3_small_patch16_224', pretrained=True, num_classes=num_classes)

    def forward(self, x):
        return self.model(x)

class DynamicTanh(nn.Module):

    def __init__(self, normalized_shape):
        super(DynamicTanh, self).__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.alpha = nn.Parameter(torch.ones(normalized_shape))

    def forward(self, x):
        return torch.tanh(self.alpha * x)

def replace_layernorm_with_dyt(module):
    for name, child in module.named_children():
        if isinstance(child, nn.LayerNorm):
            setattr(module, name, DynamicTanh(child.normalized_shape))
        else:
            replace_layernorm_with_dyt(child)

class DeiT3_DyT_Task2_2(nn.Module):
    def __init__(self, num_classes=10):
        super(DeiT3_DyT_Task2_2, self).__init__()
        self.model = timm.create_model('deit3_small_patch16_224', pretrained=True, num_classes=num_classes)
        replace_layernorm_with_dyt(self.model)

    def forward(self, x):
        return self.model(x)

#Sanity Check
if __name__ == "__main__":
    model = DeiT3_DyT_Task2_2(num_classes=10)
    dummy_input = torch.randn(2, 3, 224, 224) 
    output = model(dummy_input)
    print("DeiT-3 DyT Model initialized. LayerNorms successfully replaced.")