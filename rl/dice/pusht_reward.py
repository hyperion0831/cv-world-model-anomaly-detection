"""PushT reward and success for the world-model env (2026-09-27).

=== REFERENCE === rl/dice/wm_wrapper.py IWSPushTWMWrapper.step of 2026-08..09-27 (the reward / criterion /
info block, transcribed verbatim); env/pusht_assets.py compute_reward, pose_errors, box_dist (the maths).

    reward   = -||T centre - goal|| / image_diagonal - (1 - cos dtheta) * reward_ang_weight
               replaced by cv_fail_penalty when the CV labeler could not read the decoded frame
    success  = the BOX criterion: pos_err <= box_pos_tol px AND ang_err <= box_ang_tol deg at the same step
               (env/pusht_assets.py; MPD is retired); zero/negative tolerances never succeed (--no-early-stop)
    info     = pos_err, ang_err, box_dist, cv_ok, cx, cy, theta_deg, contour_area (NaN when the CV failed),
               goal_cx, goal_cy, goal_theta_deg -- the keys rl/dice/wrapper.py (MuJoCo) also reports, so
               evaluators need not care which env they run in

The estimator's values arrive as float32 (rl/dice/pusht_estimator.py), exactly as the former
estimate_state tensors did, so the arithmetic below sees the same numbers as before the split.
"""
from __future__ import annotations

import numpy as np

from env.pusht_assets import BOX_ANG_TOL, BOX_POS_TOL, box_dist, compute_reward, pose_errors


class PushTReward:
    def __init__(self, cv_fail_penalty: float = -10.0, reward_ang_weight: float = 1.0,
                 box_pos_tol: float = BOX_POS_TOL, box_ang_tol: float = BOX_ANG_TOL) -> None:
        self.cv_fail_penalty = float(cv_fail_penalty)
        self.reward_ang_weight = float(reward_ang_weight)
        self.box_pos_tol = float(box_pos_tol)
        self.box_ang_tol = float(box_ang_tol)

    def score(self, st: dict, goal: dict) -> tuple[float, bool, dict]:
        """One decoded frame's estimator reading `st` against the episode's `goal` -> (reward, success, info)."""
        ok = bool(np.asarray(st["success"]).reshape(-1)[0])
        reward = float(compute_reward(
            {k: np.asarray(st[k]).reshape(-1) for k in ("success", "cx", "cy", "sin_theta", "cos_theta")},
            goal, cv_fail_penalty=self.cv_fail_penalty,
            reward_ang_weight=self.reward_ang_weight)[0])
        if ok:
            pose = np.array([float(np.asarray(st["cx"]).reshape(-1)[0]), float(np.asarray(st["cy"]).reshape(-1)[0]),
                             float(np.asarray(st["theta_deg"]).reshape(-1)[0])])
            pos_err, ang_err = pose_errors(pose, goal)
        else:
            pose = np.full(3, np.nan)
            pos_err = ang_err = float("nan")
        bdist = box_dist(pos_err, ang_err, self.box_pos_tol, self.box_ang_tol)
        success = bool(ok and bdist <= 1.0)
        info = {"pos_err": pos_err, "ang_err": ang_err, "box_dist": bdist,
                "success": success, "cv_ok": ok,
                "cx": float(pose[0]), "cy": float(pose[1]), "theta_deg": float(pose[2]),
                # the labeler's T contour area (px^2 at 128, NaN when the CV fails), logging only
                "contour_area": float(np.asarray(st["contour_area"]).reshape(-1)[0]),
                # the EPISODE's goal, so evaluators can score pos/ang error per episode
                "goal_cx": float(goal["cx"]), "goal_cy": float(goal["cy"]),
                "goal_theta_deg": float(np.degrees(np.arctan2(goal["sin_theta"], goal["cos_theta"])))}
        return reward, success, info


__all__ = ["PushTReward"]
