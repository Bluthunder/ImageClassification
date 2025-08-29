import os
import torch
from torchvision import transforms
from PIL import Image
import mlflow.pytorch

from Core.NeuralNetwork.SimpleNN import SimpleNN
from Core.utils.device import get_device
from Core.utils.model import load_weights_into

_inference_tfms = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]),
])

class InferencePipeline:
    """
    Inference that can load:
      - a local weights file (state_dict), or
      - an MLflow model URI (e.g., 'runs:/<run_id>/models/final' or 'models:/Name/Production').
    """
    def __init__(self, num_classes: int,
                 local_weights_path: str | None = "Models/model_final.pth",
                 mlflow_model_uri: str | None = None):
        self.device = get_device()

        if mlflow_model_uri:
            # Load the fully logged model from MLflow (architecture included)
            self.model = mlflow.pytorch.load_model(mlflow_model_uri).to(self.device)
            print(f"✅ Loaded model from MLflow URI: {mlflow_model_uri}")
        else:
            # Build architecture and load local state_dict weights
            self.model = SimpleNN(num_classes=num_classes).to(self.device)
            load_weights_into(self.model, path=local_weights_path, device=self.device)

        self.model.eval()

    def predict(self, image_path: str) -> int:
        img = Image.open(image_path).convert("RGB")
        x = _inference_tfms(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(x)
            pred = torch.argmax(logits, dim=1)
        return int(pred.item())
