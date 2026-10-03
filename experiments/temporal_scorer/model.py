"""Small CPU-compatible scorer for five observed (x, y, angle-deg) states.

Scores measure agreement with the training construction; they are not calibrated
probabilities of physical correctness. No missing-state imputation is performed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


FEATURE_VERSION = "relative_pose_5x7_v1"
WINDOW_LENGTH = 5
IMAGE_SIZE = 128.0
FEATURE_NAMES = (
    "relative_x_over_128", "relative_y_over_128",
    "sin_relative_angle", "cos_relative_angle_minus_one",
    "step_x_over_128", "step_y_over_128", "wrapped_step_angle_over_pi",
)


def validate_states(states: np.ndarray) -> tuple[np.ndarray, bool]:
    """Validate without filling missing data; return float64 batch and scalar flag."""
    array = np.asarray(states)
    single = array.ndim == 2
    if single:
        array = array[None]
    if array.ndim != 3 or array.shape[1:] != (WINDOW_LENGTH, 3):
        raise ValueError("states must have shape (5, 3) or (N, 5, 3)")
    if not np.issubdtype(array.dtype, np.number) or np.iscomplexobj(array):
        raise ValueError("states must contain real numeric coordinates and angles")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("states contain missing or non-finite values; no imputation is allowed")
    return array, single


def wrap_degrees(angle: np.ndarray) -> np.ndarray:
    return (angle + 180.0) % 360.0 - 180.0


def features(states: np.ndarray) -> np.ndarray:
    """Return float32 (N, 5, 7), or (5, 7) for one input window.

    Coordinates use the fixed 128-pixel scale. Angles are input in degrees and
    wrapped at 360 degrees. Relative angle is represented by sin and cos-minus-1;
    the first observation's step deltas are zero by definition, not imputation.
    """
    array, single = validate_states(states)
    relative_xy = (array[:, :, :2] - array[:, :1, :2]) / IMAGE_SIZE
    relative_angle = np.deg2rad(wrap_degrees(array[:, :, 2] - array[:, :1, 2]))
    step_xy = np.zeros_like(relative_xy)
    step_angle = np.zeros(array.shape[:2], dtype=np.float64)
    step_xy[:, 1:] = np.diff(array[:, :, :2], axis=1) / IMAGE_SIZE
    step_angle[:, 1:] = wrap_degrees(np.diff(array[:, :, 2], axis=1)) / 180.0
    result = np.concatenate((
        relative_xy,
        np.sin(relative_angle)[..., None],
        (np.cos(relative_angle) - 1.0)[..., None],
        step_xy,
        step_angle[..., None],
    ), axis=-1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("states overflow the finite feature representation")
    return result[0] if single else result


class TemporalScorer(nn.Module):
    def __init__(self, hidden_size: int = 32):
        super().__init__()
        self.gru = nn.GRU(input_size=7, hidden_size=hidden_size, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        sequence, _ = self.gru(inputs)
        return self.head(sequence[:, -1]).squeeze(-1)


def score_windows(checkpoint: str | Path, states: np.ndarray) -> np.ndarray | float:
    """Load a saved CPU checkpoint and return consistency scores in [0, 1].

    A single (5, 3) input returns a float; a batch returns an (N,) NumPy array.
    High scores indicate resemblance to the original training windows relative
    to the constructed corruptions. They do not establish physical validity.
    """
    prepared = features(states)
    single = prepared.ndim == 2
    if single:
        prepared = prepared[None]
    saved = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    if saved.get("feature_version") != FEATURE_VERSION:
        raise ValueError("Checkpoint feature version does not match this implementation")
    config = saved["model_config"]
    if config.get("input_size") != 7 or config.get("window_length") != WINDOW_LENGTH:
        raise ValueError("Checkpoint input contract does not match five frames and seven features")
    model = TemporalScorer(hidden_size=int(config["hidden_size"]))
    model.load_state_dict(saved["state_dict"], strict=True)
    model.eval()
    with torch.inference_mode():
        scores = torch.sigmoid(model(torch.from_numpy(prepared))).cpu().numpy()
    return float(scores[0]) if single else scores
