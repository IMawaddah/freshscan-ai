"""Strawberry freshness score: EfficientNet-B0 regressor (PyTorch), output 0 to 10."""
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from .config import IMG_SIZE, SCORE_MODEL_PATH


class EfficientNetRegressor(nn.Module):
    def __init__(self, dropout1: float = 0.4, dropout2: float = 0.2):
        super().__init__()
        # weights=None: the trained weights come from the .pth file, nothing is downloaded.
        self.backbone = models.efficientnet_b0(weights=None)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Identity()
        self.regressor = nn.Sequential(
            nn.Linear(in_features, 512), nn.BatchNorm1d(512), nn.GELU(), nn.Dropout(dropout1),
            nn.Linear(512, 128), nn.BatchNorm1d(128), nn.GELU(), nn.Dropout(dropout2),
            nn.Linear(128, 32), nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        return torch.clamp(self.regressor(self.backbone(x)).squeeze(1), 0.0, 1.0)


_TRANSFORM = transforms.Compose([transforms.Resize(IMG_SIZE), transforms.ToTensor()])


def load_score_model(path=SCORE_MODEL_PATH):
    """Return the regressor in eval mode, or None if the file is missing."""
    if not path.exists():
        return None
    model = EfficientNetRegressor()
    # weights_only=True: load tensors only, never run code stored in the file.
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def predict_score(model, pil_img: Image.Image) -> float | None:
    """Freshness score from 0 to 10, or None when the model is not available."""
    if model is None:
        return None
    x = _TRANSFORM(pil_img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        return max(0.0, min(10.0, float(model(x).item()) * 10.0))
