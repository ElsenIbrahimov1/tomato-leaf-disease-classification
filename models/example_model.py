# example_model.py (updated for Project 8)

import torch
import torch.nn as nn
import torchvision.models as models

class ExModel(nn.Module):
    def __init__(self, num_classes=10, backbone="resnet18", pretrained=True):
        super().__init__()

        self.backbone_name = backbone

        if backbone == "resnet18":
            base = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.backbone = base

        elif backbone == "vgg16":
            base = models.vgg16(weights=models.VGG16_Weights.DEFAULT if pretrained else None)
            in_features = base.classifier[6].in_features
            base.classifier[6] = nn.Identity()
            self.backbone = base

        else:
            raise ValueError("backbone must be resnet18 or vgg16")

        # Final classification layer
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x):
        features = self.backbone(x)
        if len(features.shape) > 2:
            features = features.squeeze()
        return self.classifier(features)
