"""Small mask-feature GRUs and portable, train-only preprocessing."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


SCHEMA = "sam-mask-anomaly-gru-v1"
WINDOW = 5


class MaskFeatureGRU(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x):
        sequence, _ = self.gru(x)
        return self.head(sequence[:, -1]).squeeze(-1)


def fit_scaler(train_features: np.ndarray, floor: float = 1e-3) -> dict:
    x = np.asarray(train_features, dtype=np.float64)
    if x.ndim != 3 or x.shape[1] != WINDOW or not len(x) or not np.isfinite(x).all():
        raise ValueError("Scaler requires finite, nonempty training features [N,5,D]")
    return {"mean": x.mean(axis=(0, 1)).tolist(),
            "scale": np.maximum(x.std(axis=(0, 1)), floor).tolist(),
            "scale_floor": float(floor), "fit_split": "train", "clip": None}


def transform(x: np.ndarray, scaler: dict) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    mean, scale = np.asarray(scaler["mean"]), np.asarray(scaler["scale"])
    if x.ndim != 3 or x.shape[1] != WINDOW or x.shape[2] != len(mean):
        raise ValueError("Feature shape does not match checkpoint scaler")
    if not np.isfinite(x).all() or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Non-finite features or invalid scaler")
    result = ((x - mean) / scale).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Feature transform overflow")
    return result


def predict(model, features, device="cpu", batch_size=512) -> np.ndarray:
    model.eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.as_tensor(features[start:start + batch_size], dtype=torch.float32, device=device)
            result.append(torch.sigmoid(model(batch)).cpu().numpy())
    return np.concatenate(result) if result else np.empty(0, dtype=np.float32)


class CheckpointScorer:
    """Score unscaled [N,5,D] features; high scores mean constructed anomaly."""
    def __init__(self, checkpoint: str | Path, device="cpu"):
        saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
        if saved.get("schema") != SCHEMA:
            raise ValueError("Unsupported anomaly checkpoint")
        self.saved = saved
        self.device = torch.device(device)
        self.model = MaskFeatureGRU(**saved["model_config"]).to(self.device)
        self.model.load_state_dict(saved["state_dict"], strict=True)
        self.threshold = float(saved["threshold"])

    def __call__(self, features):
        x = np.asarray(features)
        single = x.ndim == 2
        if single:
            x = x[None]
        if x.ndim != 3 or x.shape[2] != self.saved["source_feature_count"]:
            raise ValueError("Expected the complete feature vector saved by data.py")
        x = x[:, :, self.saved["feature_indices"]]
        scores = predict(self.model, transform(x, self.saved["scaler"]), self.device)
        return float(scores[0]) if single else scores
