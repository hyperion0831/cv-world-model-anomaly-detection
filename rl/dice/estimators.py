"""The PushT state estimators behind the world-model env's reward, selectable by name (2026-10-27).

    hsv   rl/dice/pusht_estimator.py  CVEstimator    the HSV CV labeler (env/cv_labeler.py) -- the default, every run so far
    sam3  rl/dice/sam3_estimator.py   Sam3Estimator  a SAM3 text-prompted mask (env/sam3_labeler.py) + the same contour / ICP

The two are peers behind ONE interface, which rl/dice/wm_wrapper.py (and nothing else) uses:

    est(frame) -> dict                   one (3,H,W) float frame in [0,1], labelled in this process
    est.batch(frames, n_workers) -> list n frames in order; n_workers > 0 = the estimator's own spawn pool for its CPU part
    est.close()                          tears the pool down
    dict = {cx, cy, sin_theta, cos_theta, theta_deg, contour_area, icp_residual: np.float32 (NaN when the estimate failed),
            success: bool}               -- what rl/dice/pusht_reward.py PushTReward.score reads

Selected by env.specific.estimator (hsv | sam3); the estimator's own keyword arguments ride in env.specific.estimator_kwargs
(hsv: none beyond cv_preset; sam3: weights (required), tile, score_thr, mask_res, prompt, fallback, dtype, log_every).
"""
from __future__ import annotations

from rl.dice.pusht_estimator import CVEstimator

KINDS = ("hsv", "sam3")


def make_estimator(kind: str, *, preset: str, resolution: int, device: str, **kwargs):
    """The estimator `kind` over `resolution`-px frames; `preset` = the HSV labeler's colour preset (sam3: its fallback's)."""
    kind = str(kind)
    if kind == "hsv":
        if kwargs:
            raise TypeError(f"estimator hsv takes no estimator_kwargs, got {sorted(kwargs)}")
        return CVEstimator(preset=preset, resolution=resolution)
    if kind == "sam3":
        from rl.dice.sam3_estimator import Sam3Estimator        # transformers + the SAM3 weights: only when selected
        return Sam3Estimator(preset=preset, resolution=resolution, device=device, **kwargs)
    raise ValueError(f"env.specific.estimator must be one of {KINDS}, got {kind!r}")


__all__ = ["KINDS", "make_estimator"]
