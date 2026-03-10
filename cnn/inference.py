import torch
import torchvision.transforms as T
from .model import ViolenceCNN
from PIL import Image


class CNNInference:
    def __init__(self, device="cpu"):
        self.device = device
        self.model = ViolenceCNN().to(device)
        self.model.eval()

        self.transform = T.Compose([
            T.Resize((224, 224)),
            T.ToTensor(),
            T.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def predict(self, crop_bgr):
        img = Image.fromarray(crop_bgr[:, :, ::-1])  # BGR → RGB
        img = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            out = self.model(img)
            prob = torch.softmax(out, dim=1)[0, 1].item()

        return prob  # violence score
