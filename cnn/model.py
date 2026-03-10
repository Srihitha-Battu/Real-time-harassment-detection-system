import torch
import torch.nn as nn
from torchvision import models


class ViolenceCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.backbone = models.resnet18(pretrained=True)
        self.backbone.fc = nn.Linear(512, 2)  # violence / normal

    def forward(self, x):
        return self.backbone(x)
