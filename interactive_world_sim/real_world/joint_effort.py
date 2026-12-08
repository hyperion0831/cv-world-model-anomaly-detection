"""The puppet joints' effort, recorded as a torque proxy (2026-10-15, user: log torque on the real robot to compare
how dangerous the policies are during rollouts; unrelated to real-time chunking).

WHERE IT COMES FROM
  aloha_bimanual_puppet.save_state records `curr_joint_effort` (7 per arm: 6 arm joints + gripper, arms in the
  env's robot_sides order) from joint_states.effort, which interbotix_xs_sdk fills from the Dynamixel
  Present_Current register (signed, mA). RealAlohaEnv maps it to obs/joint_effort in the episode hdf5 at 10 Hz,
  and the rollout scripts keep the per-step value in their policy_log npz plus the summary below in episodes.jsonl.
  An env built from an older puppet process has no such key: read_effort then returns NaNs and the summary None.

Nothing here needs ROS; the rollout scripts import it next to their policy code.
"""
from __future__ import annotations

import numpy as np

GRIPPER_STRIDE = 7           # joints per arm in curr_joint_effort: 6 arm joints + the gripper


def arm_joint_mask(n: int) -> np.ndarray:
    """True for the arm joints, False for the grippers (index 6 of every 7): the grippers are current-limited and
    permanently loaded when closed, so they say nothing about collisions."""
    idx = np.arange(int(n))
    return idx % GRIPPER_STRIDE != GRIPPER_STRIDE - 1


def read_effort(obs: dict, n_joints: int = 14) -> np.ndarray:
    """The latest effort sample of the env's observation (RealAlohaEnv.get_obs_async puts the ring buffer's history
    under its own keys, latest last), as float64 (n_joints,); NaN when the env does not provide it."""
    e = obs.get("curr_joint_effort") if isinstance(obs, dict) else None
    if e is None:
        return np.full(n_joints, np.nan)
    e = np.asarray(e, np.float64)
    return e[-1] if e.ndim == 2 else e


def effort_summary(efforts) -> dict:
    """Per-episode summary of a list of (n_joints,) samples: per-joint max |I| and mean |I| (mA) and the max |I| over
    the arm joints alone (effort_arm_abs_max, the number to compare policies on). None when nothing was recorded."""
    rows = [np.asarray(e, np.float64) for e in efforts if e is not None]
    if not rows:
        return dict(effort_abs_max=None, effort_abs_mean=None, effort_arm_abs_max=None)
    a = np.abs(np.stack(rows))
    if not np.isfinite(a).any():
        return dict(effort_abs_max=None, effort_abs_mean=None, effort_arm_abs_max=None)
    arm = a[:, arm_joint_mask(a.shape[1])]
    return dict(effort_abs_max=np.nanmax(a, 0).round(1).tolist(),
                effort_abs_mean=np.nanmean(a, 0).round(1).tolist(),
                effort_arm_abs_max=float(np.nanmax(arm)) if np.isfinite(arm).any() else None)


def effort_text(effort: np.ndarray) -> str:
    """One overlay line: the max |I| of each arm's joints, in the arms' order."""
    e = np.asarray(effort, np.float64)
    if e.size == 0 or not np.isfinite(e).any():
        return "|I| n/a"
    parts = []
    for arm in range(e.size // GRIPPER_STRIDE):
        seg = np.abs(e[arm * GRIPPER_STRIDE: arm * GRIPPER_STRIDE + GRIPPER_STRIDE - 1])
        parts.append(f"arm{arm} {np.nanmax(seg):.0f}" if np.isfinite(seg).any() else f"arm{arm} n/a")
    return "|I| max mA  " + "  ".join(parts)


__all__ = ["read_effort", "effort_summary", "effort_text", "arm_joint_mask", "GRIPPER_STRIDE"]
