"""PushT state estimator for the world-model env: the CV labeler over a decoded frame (2026-09-27).

=== REFERENCE === env/pusht_wm_env.py:PushTWMEnv.estimate_state (2026-06..09) -- the float -> uint8
conversion, the per-key packing with NaN where the labeler failed and the float32 rounding of every value
are transcribed from there and are bit-identical to it; env/cv_labeler.py CVLabeler (the pipeline itself).

WHAT IT RETURNS  {cx, cy, sin_theta, cos_theta, theta_deg, contour_area, icp_residual: np.float32 (NaN when
the CV failed), success: bool} -- the same numbers the former estimate_state returned as (1,) float32
tensors, so rl/dice/pusht_reward.py computes exactly the former reward.

CONVERSION  The labeler reads a TRUNCATED uint8 frame (np.clip(x*255, 0, 255).astype(uint8)) while the
observation the policy sees is ROUNDED (rl/dice/wm_wrapper.py _to_u8) -- up to one grey level apart. Both
are kept as they were; the shared env passes the float frame here for that reason.

BATCHING  batch(frames, n_workers) labels n decoded frames through the labeler's persistent spawn pool
(the CV code holds the GIL, so threads alone would not overlap it); n_workers=0 is the sequential loop,
per-image bit-exact with the single call. Each pool process costs ~510 MB; the entry script needs a
__main__ guard (DICE's script/run.py has one).
"""
from __future__ import annotations

import numpy as np
import torch

from env.cv_labeler import CVLabeler

KEYS = ("cx", "cy", "sin_theta", "cos_theta", "theta_deg", "contour_area", "icp_residual")


class CVEstimator:
    def __init__(self, preset: str = "SIM_RED", resolution: int = 128) -> None:
        self.preset, self.resolution = str(preset), int(resolution)
        self.labeler = CVLabeler(preset=preset, resolution=resolution)

    @staticmethod
    def to_cv_u8(frame: torch.Tensor) -> np.ndarray:
        """(3,H,W) float in [0,1] -> (H,W,3) uint8 by TRUNCATION (estimate_state's conversion, verbatim)."""
        arr = frame.detach().cpu().float().numpy()[None]              # (1, 3, H, W)
        arr = arr.transpose(0, 2, 3, 1)                                 # (1, H, W, 3)
        return np.clip(arr * 255.0, 0, 255).astype(np.uint8)[0]

    @staticmethod
    def _pack(results: list) -> list:
        out = []
        for r in results:
            d = {k: np.float32(r[k] if r["success"] else float("nan")) for k in KEYS}
            d["success"] = bool(r["success"])
            out.append(d)
        return out

    def __call__(self, frame: torch.Tensor) -> dict:
        """One frame, in this process."""
        return self._pack(self.labeler.label_batch([self.to_cv_u8(frame)], n_workers=0))[0]

    def batch(self, frames: list, n_workers: int = 0) -> list:
        """n frames; n_workers > 0 = the labeler's spawn pool (rl/dice/wm_batch.py "est" runner)."""
        return self._pack(self.labeler.label_batch([self.to_cv_u8(f) for f in frames], n_workers=int(n_workers)))

    def close(self) -> None:
        self.labeler.close()


__all__ = ["CVEstimator", "KEYS"]
