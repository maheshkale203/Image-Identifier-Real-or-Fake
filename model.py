import torch.nn as nn
from torchvision import models


class AIImageDetector(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)

        # 1. Freeze everything first
        for param in self.backbone.parameters():
            param.requires_grad = False
            
        # 2. UNFREEZE only the target layer (layer4) so Grad-CAM can work
        for param in self.backbone.layer4.parameters():
            param.requires_grad = True

        # Replace the original 1000-way ImageNet head
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 2),
        )

    def forward(self, x):
        return self.backbone(x)

    @property
    def target_layer(self):
        """
        The convolutional block Grad-CAM hooks into. `layer4` is the last
        residual stage of ResNet-18 -- it still has spatial structure
        (a 7x7 feature map at 224x224 input) but is also the most
        class-specific part of the network, which is exactly what makes
        Grad-CAM's heatmaps meaningful.
        """
        return self.backbone.layer4[-1]


def build_model(pretrained: bool = True) -> AIImageDetector:
    return AIImageDetector(pretrained=pretrained)