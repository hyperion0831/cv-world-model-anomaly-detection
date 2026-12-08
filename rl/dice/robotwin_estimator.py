"""RoboTwin state estimator for the world-model env: the bottle-pose regressor over a decoded frame (2026-09-27).

=== REFERENCE === collect/teleop_ee8_wm.py BottlePose (ResNet-18: 128x128x3 uint8 frame -> functional point 0
in world metres + unit long-axis vector; outputs/diagnostics/bottle_pose_20260915); the batched call below
is the 2026-09-18 RL campaign's batcher branch (outputs/diagnostics/overnight_20260918/code/rl/
robotwin_rl_env.py WMBatcher._run "est", moved into rl/dice/robotwin_wm_wrapper.py on 2026-09-27 as
batch_runners), the same maths as BottlePose.__call__ on a stacked batch.

IT READS THE PICTURE: in a dream it reports where the world model DREW the bottle, never where physics would
put it (rl/dice/robotwin_reward.py explains what the reward does about that).

Shared per process: one network per (checkpoint, device), so the n envs of a venv and the bank baker use the
same instance (rl.dice.agents asserts it; the net is eval-only and stateless).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]

_SHARED: dict = {}


def _bottle():
    """collect.teleop_ee8_wm (BottlePose, DEFAULT_ESTIMATOR). Imported on first use: that module pulls in
    cv2 and h5py, which the reward-less env (BC pretrain, load_wm=False) never needs."""
    from collect import teleop_ee8_wm
    return teleop_ee8_wm


def default_estimator_path() -> Path:
    return REPO_ROOT / _bottle().DEFAULT_ESTIMATOR


class BottleEstimator:
    def __init__(self, path: str | Path | None, device: str) -> None:
        p = Path(path) if path else default_estimator_path()
        p = p if p.is_absolute() else REPO_ROOT / p
        key = ("est", str(p), str(device))
        if key not in _SHARED:
            _SHARED[key] = _bottle().BottlePose(str(p), device)
        self.est = _SHARED[key]                  # the shared BottlePose
        self.path, self.device = str(p), str(device)

    @torch.no_grad()
    def __call__(self, frame_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(H,W,3) uint8 -> (pos (3,) float64 world m, up (3,) float64 unit)."""
        return self.est(frame_u8)

    @torch.no_grad()
    def batch(self, frames_u8: list) -> list:
        """n frames as ONE forward pass (rl/dice/wm_batch.py "est" runner); BottlePose.__call__'s maths."""
        e = self.est
        x = torch.from_numpy(np.ascontiguousarray(np.stack(frames_u8))).to(e.dev)
        x = x.permute(0, 3, 1, 2).float() / 255.0
        o = e.net((x - 0.5) / 0.25)
        pos = (o[:, :3] * e.sd + e.mu).cpu().numpy().astype(np.float64)
        up = torch.nn.functional.normalize(o[:, 3:], dim=1).cpu().numpy().astype(np.float64)
        return [(pos[i], up[i]) for i in range(len(frames_u8))]

    def rest_reading(self, frames_u8: np.ndarray) -> np.ndarray:
        """Median reading over REAL warm frames (the bottle at rest): the reward's reference (bank meta pos_rest)."""
        return np.median(np.stack([self.est(f)[0] for f in frames_u8]), axis=0)


__all__ = ["BottleEstimator", "default_estimator_path"]
