import torch
from .model import Model


class STGCNInference:
    def __init__(self, weight_path, device="cpu"):
        self.device = device
        self.model = Model(num_class=2).to(device)
        state_dict = torch.load(weight_path, map_location=device)
        self.model.load_state_dict(state_dict, strict=False)

        self.model.eval()

    def predict(self, skeleton_sequence):
        """
        skeleton_sequence shape:
        (1, 3, T, 18, 1)
        """
        with torch.no_grad():
            skeleton_sequence = skeleton_sequence.to(self.device)
            output = self.model(skeleton_sequence)
            probs = torch.softmax(output, dim=1)
            label = torch.argmax(probs, dim=1).item()
        return label, probs.cpu().numpy()
