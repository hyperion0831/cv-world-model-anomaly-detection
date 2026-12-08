"""The range every command to a PushT world model is kept inside, per model: the action
preprocessing the model was trained with, applied again at inference.

=== REFERENCE === env/sim_pusht_executor.py trajectory_to_joint_actions, the verbatim copy of
scripts/data_collection/sim_aloha_dataset_collection_scripted.py:137-203. Only the lines that
build `target_xy_clip` are reproduced: each arm's target goes into its base frame, x is clipped
to [0.25, 0.6] m and y to [-0.2, 0.2] m, and the result goes back to the world frame. The EE PD,
IK and joint servo that follow in that function are NOT reproduced.

WHY (2026-09-22)
  The IWS env reports the command as the achieved end-effector (S1, rl/dice/wm_wrapper.py). In
  MuJoCo the command -> achieved gap is almost entirely this box. Replaying seven policies'
  physics ledgers, the box alone leaves 0.37-0.67 px mean / 0.56-1.43 px p90 of error against
  the achieved EE, versus 1.4-9.6 / 4.3-19.4 px for the raw command (pd_shadow_probe.json).
  What remains is PD lag.

ALWAYS ON (2026-09-26, user: "合入主仓库，默认打开这个开关，不开开关的代码彻底删除")
  Every dream env that turns a COMMAND into a world-model step clips it to the model's box
  first (rl/dice/wm_wrapper.py step, collect/teleop_wm.py jog). There is
  no flag to skip it. An RL arm once solved centre1 with out-of-box commands (32/32 physics
  episodes dead at one point); with the box it is 22.6/32 vs 1.8/32 over 18 matched
  checkpoints (outputs/diagnostics/reach_clip_20260922/summary.txt).
  Recorded ACHIEVED histories (warmup windows, open-loop replays of achieved actions) are not
  commands and are not clipped; the world model was trained on them as they are.

THE BOX PER MODEL (2026-09-26, user: "保证真实WM的action在训练时进行的预处理在推理时同样进行预处理")
  Both PushT world models were trained on the ACHIEVED end-effector world-xy, min/max normalised
  to [-1, 1] per dimension (interactive_world_sim datasets, `mode="limits"`), with no clip in
  the training pipeline. ACTION_BOXES registers, per action affine, the range a command must
  stay inside so that inference repeats that preprocessing:
    sim   physics also clips every TARGET to the collector controller's box (target_xy_clip),
          tighter than the data range -- the dream must reproduce it -> box="controller".
    ours_merged  CHANGED (2026-11-12): replaces the "real" entry of Yixuan's camera-1 model (deleted).
          The real PushT model outputs/pusht_real/checkpoints/pusht_real.ckpt is driven in these
          POLICY units (repro_assets/pusht_real_action_normalizer.json = rl/dice/wm_wrapper.py
          policy_normalizer); its own affine (fit on data v2) is not registered, the env converts
          to it only where the dream consumes a command. The numbers are WM v1's stage-2 350k
          normalizer, fit on the fast pieces of pusht_ours_20261002 (train). box="cube" as for
          the camera-1 model: the lab pipeline has no controller clip beyond the recording's xy
          clip, so the training range is the [-1, 1] cube (the slow data's left-arm y, up to
          1.37 in these units, stays unreachable by command).
  An affine that is not registered raises: a new world model has to state its training-time
  action preprocessing here before it can be driven by commands.

BASE POSES
  WORLD_T_BASES is what FastExecutor reads from obs["left_base"/"right_base"] and what
  interactive_world_sim/utils/motion_planner.actions_in_range hard-codes (max |diff| 0.0). Both
  bases rotate only about z, so the xy clip does not depend on the target's z.

  A target already inside the box is returned bit for bit (no frame round trip), so an arm the
  box does not touch is exactly the input.
"""

from __future__ import annotations

import numpy as np

WORLD_T_BASES = np.array([
    [[1.0, 0.0, 0.0, -0.469], [0.0, 1.0, 0.0, -0.019], [0.0, 0.0, 1.0, 0.02], [0.0, 0.0, 0.0, 1.0]],
    [[-1.0, 0.0, 0.0, 0.469], [0.0, -1.0, 0.0, -0.019], [0.0, 0.0, 1.0, 0.02], [0.0, 0.0, 0.0, 1.0]],
])
BOX_X = (0.25, 0.6)       # base frame, metres (trajectory_to_joint_actions)
BOX_Y = (-0.2, 0.2)
SIM_NORMALIZER = "repro_assets/action_normalizer.json"   # the sim affine (also in the sim ckpt)

# Registered per world model (matched on the action affine `normalize(x) = x * scale + offset`):
#   box="controller"  the collector controller's target_xy_clip, expressed through the affine
#   box="cube"        the training range itself, [-1, 1] per dimension
ACTION_BOXES = (
    dict(name="sim", box="controller",
         scale=(5.244623184204102, 3.3490819931030273, 5.02463960647583, 3.3911890983581543),
         offset=(0.3079746961593628, 0.18874049186706543, -0.3347933292388916, 0.0362471342086792),
         source="repro_assets/action_normalizer.json = outputs/iws_sim_s5_stage2_long/.../epoch=8-step=1000000.ckpt"),
    # CHANGED (2026-11-12): the OURS affine (the policy units of outputs/pusht_real) replaces the camera-1 model's
    # "real" entry. Name kept as outputs/diagnostics/medium_center_20261029/assets/ours_affine.py registers it, so
    # that runtime registrar is now a no-op.
    dict(name="ours_merged", box="cube",
         scale=(3.999999880790714, 4.994646089358865, 3.999999880790714, 5.918659606841243),
         offset=(-0.4400000143051144, 0.1509102303038965, -0.4400000143051144, 1.30827716200098),
         source="repro_assets/pusht_real_action_normalizer.json (WM v1's stage-2 350k normalizer, "
                "fit on pusht_ours_20261002 train)"),
)
_AFFINE_ATOL = 1e-4


def reach_clip_world(target_xy: np.ndarray, world_t_bases: np.ndarray = WORLD_T_BASES) -> np.ndarray:
    """(4,) [Lx, Ly, Rx, Ry] world metres -> the controller's `target_xy_clip`."""
    out = np.array(target_xy, dtype=np.float64).reshape(4).copy()
    for i in range(2):
        p = np.linalg.inv(world_t_bases[i]) @ np.array([out[2 * i], out[2 * i + 1], 0.02, 1.0])
        q = p.copy()
        q[0] = np.clip(q[0], *BOX_X)
        q[1] = np.clip(q[1], *BOX_Y)
        if (q != p).any():                      # outside the box: onto its boundary
            out[2 * i:2 * i + 2] = (world_t_bases[i] @ q)[:2]
    return out


def reach_clip_norm(a: np.ndarray, norm, world_t_bases: np.ndarray = WORLD_T_BASES) -> np.ndarray:
    """(4,) command in the SIM model's normalised units -> the same after the controller box.
    `norm` is the sim ActionNormalizer. Arms inside the box come back unchanged, bit for bit.
    (Reference form; the envs use the equivalent per-dimension bounds from `reach_box_norm`.)"""
    a = np.asarray(a, dtype=np.float64).reshape(4)
    w = norm.unnormalize(a)
    wc = reach_clip_world(w, world_t_bases)
    out = a.copy()
    moved = norm.normalize(wc)
    for i in range(2):
        if (wc[2 * i:2 * i + 2] != w[2 * i:2 * i + 2]).any():
            out[2 * i:2 * i + 2] = moved[2 * i:2 * i + 2]
    return out


def registered_box(norm) -> dict:
    """The ACTION_BOXES entry whose affine is `norm`'s; raises for an unregistered affine."""
    for e in ACTION_BOXES:
        if (np.allclose(norm.scale, e["scale"], atol=_AFFINE_ATOL)
                and np.allclose(norm.offset, e["offset"], atol=_AFFINE_ATOL)):
            return e
    raise ValueError(
        "no training-time action range registered for this world model's action affine "
        f"(scale {tuple(float(s) for s in norm.scale)}, offset {tuple(float(o) for o in norm.offset)}). "
        "Register it in env/reach_clip.ACTION_BOXES with the preprocessing its actions were "
        "trained with (controller box, or the [-1, 1] training range) before driving it with commands.")


def _controller_box_norm(norm, world_t_bases: np.ndarray = WORLD_T_BASES) -> tuple[np.ndarray, np.ndarray]:
    """The sim controller's box as per-dimension bounds in the model's units.

    Exact because both bases rotate only about z by 0 or 180 deg, so each arm's box is
    axis-aligned in the world frame, and the affine is per-dimension: clipping each coordinate
    to [lo, hi] is the same projection as `reach_clip_world` (tests/env/test_reach_clip.py
    checks this to 1e-12 on random commands)."""
    for i in range(2):
        R = world_t_bases[i][:2, :2]
        if not np.allclose(np.abs(R), np.eye(2)):
            raise ValueError("the controller box needs axis-aligned bases (rotation about z by 0/180 deg)")
    lo_w = np.zeros(4); hi_w = np.zeros(4)
    for i in range(2):
        corners = np.array([(world_t_bases[i] @ np.array([x, y, 0.02, 1.0]))[:2]
                            for x in BOX_X for y in BOX_Y])
        lo_w[2 * i:2 * i + 2] = corners.min(0); hi_w[2 * i:2 * i + 2] = corners.max(0)
    a, b = norm.normalize(lo_w), norm.normalize(hi_w)
    return np.minimum(a, b), np.maximum(a, b)


def reach_box_norm(norm) -> tuple[np.ndarray, np.ndarray]:
    """Per-dimension bounds (lo, hi), each (4,), in the model's normalised units, for the
    registered affine `norm` (an ActionNormalizer). Every command to the model is clipped to
    them. Raises for an unregistered affine."""
    e = registered_box(norm)
    if e["box"] == "controller":
        return _controller_box_norm(norm)
    return -np.ones(4), np.ones(4)                                   # "cube": the training range


__all__ = ["WORLD_T_BASES", "BOX_X", "BOX_Y", "SIM_NORMALIZER", "ACTION_BOXES", "reach_clip_world",
           "reach_clip_norm", "registered_box", "reach_box_norm"]
