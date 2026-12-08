# === REFERENCE === outputs/diagnostics/robotwin_sim_eval_20260917/code/ee8_driver.py (md5 28484ca4, identical to robo01
# bottle_yaw10_rl_20261108/simeval/eval17/ee8_driver.py), copied 2026-11-13 for branch simulator_rl. Every deviation from the source
# is marked CHANGED / ADDED (2026-11-13); `diff` the two files to review. The normaliser is the task spec's (set_normalizer).
"""ee8 action driver for the local RoboTwin adjust_bottle simulator (gate G2, used by G4).

An ee8 action/state is 8 raw numbers  [x y z qw qx qy qz g]:
  * xyz + quat (wxyz)  = the LEFT arm fl_link6 pose in the WORLD frame, i.e. exactly
    env.get_arm_pose('left') (robot._trans_endpose, is_endpose=False, zero offset);
  * g in [0, 1]        = the COMMANDED left gripper value robot.left_gripper_val (1 open, 0 closed).
Training data (data/robotwin/ab_ee8_leftcoke cache, rl/dice/convert_robotwin.py) stores the ACHIEVED
pose with the quaternion made sign-continuous along time, and the commanded gripper; BC tensors are
normalised with x * SCALE + OFFSET (convert_meta.json affine_scale / affine_offset).

Control path (report.md section 4 / G2; control-leg research + verification in workflow_journal.jsonl):
  1. (step_norm only) clip the normalised action to [-1, 1]; raw = (a - OFFSET) / SCALE
  2. quat normalised to unit length (its sign is irrelevant to IK)
  3. damped-least-squares IK from arx5_kinematics, verbatim explore_collect.py:67-78
     (damping 0.05, 60 iterations, per-iteration clip 0.2 rad, tolerance 0.5 mm / 5e-3 rad),
     seeded with the previous COMMANDED joint vector; no angle wrapping (wrist-spin demos reach
     joint6 = -4.07 rad; the URDF limits are +-10 rad); no mplib collision IK
  4. GUARD: q_goal - q_cmd clipped to +-0.5 rad per BC step (0.3 truncates w6 ep140, which needs 0.327)
  5. 25 physics substeps (0.1 s at 1/250 s), each:
        robot.set_arm_joints(q_cmd + (q_goal - q_cmd) * i/25, (q_goal - q_cmd) / 0.1, 'left')
        robot.set_gripper(g_cmd + (g_goal - g_cmd) * i/25, 'left')      # EVERY substep: left_gripper_val
        scene.step()                                                     # stores the request before the
        check_success()                                                  # +0.1 opening cap
     The right arm is never commanded (set_arm_joints / set_gripper apply gravity compensation to both).

API (all positions metres, angles radians unless the name says _deg / _mm):
    SCALE, OFFSET = load_normalizer()            # float64 (8,), asserted identical in the 3 BC data dirs
    normalize(raw) -> raw * SCALE + OFFSET       # any (..., 8)
    unnormalize(norm) -> (norm - OFFSET) / SCALE
    s = state_ee8(env, prev_quat)                # (8,) float64 raw TRAINING-SEMANTICS state
    drv = EE8Driver(env); drv.reset()            # reset() right after rt_sim.setup(env, args, seed)
    info = drv.step(ee8_raw)                     # one BC step (raw target)
    info = drv.step_norm(a_norm)                 # one BC step (normalised policy output: clip + unnormalise)

`mode="direct"` is the G2 negative control only (drive target stepped straight to q_goal with zero
velocity target, gripper stepped): never use it for evaluation.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np

# CHANGED (2026-11-13): package import (was a sys.path insert of this file's directory)
from sim.robotwin.arx5_kinematics import ArmChain, log_so3, mat_to_quat_wxyz, pose7_to_mat, rot_angle_deg  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # CHANGED (2026-11-13): sim/robotwin/ -> repo root
RT = os.environ.get("ROBOTWIN_ROOT", "/mnt/slow/robotwin_local/RoboTwin")   # CHANGED (2026-11-13): env var ROBOTWIN_ROOT
# CHANGED (2026-11-13): BC_DATA_DIRS removed -- the affine is the task spec's (sim/robotwin/specs/ab.json), installed by set_normalizer
# md5 f977e7fd..., identical to the repo's data/robotwin_assets copy and to robo02's
URDF = os.path.join(RT, "assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")

SUB = 25                      # physics substeps per BC step
PHYS_DT = 1.0 / 250.0         # _base_task.py:223
STEP_DT = SUB * PHYS_DT       # 0.1 s
IK_DAMPING = 0.05
IK_ITERS = 60
IK_CLIP = 0.2                 # rad per IK iteration
IK_TOL_POS = 5e-4             # m
IK_TOL_ROT = 5e-3             # rad
GUARD = 0.5                   # rad per BC step, per joint

_NORM = None
_ARM = None


# ----------------------------------------------------------------------------------------------
# normalisation
# ----------------------------------------------------------------------------------------------
def set_normalizer(scale, offset):   # ADDED (2026-11-13): the task spec's affine (sim/robotwin/tasks.py installs it)
    """Install (SCALE, OFFSET), float64 (8,), for normalize / unnormalize / step_norm."""
    global _NORM
    scale, offset = np.asarray(scale, np.float64).reshape(-1), np.asarray(offset, np.float64).reshape(-1)
    assert scale.shape == (8,) and offset.shape == (8,), (scale.shape, offset.shape)
    _NORM = (scale, offset)
    return _NORM


def load_normalizer(repo: str = REPO):
    """(SCALE, OFFSET) float64 (8,) installed by set_normalizer().  CHANGED (2026-11-13): was read from three BC data dirs'
    convert_meta.json; this branch has no such dirs, so the caller installs the task spec's affine first."""
    global _NORM
    if _NORM is None:   # CHANGED (2026-11-13)
        raise RuntimeError("ee8_driver: no normaliser installed; call set_normalizer(scale, offset) (sim/robotwin/tasks.py does)")
    return _NORM


def normalize(raw):
    scale, offset = load_normalizer()
    return np.asarray(raw, np.float64) * scale + offset


def unnormalize(norm):
    scale, offset = load_normalizer()
    return (np.asarray(norm, np.float64) - offset) / scale


# ----------------------------------------------------------------------------------------------
# kinematics
# ----------------------------------------------------------------------------------------------
def arm() -> ArmChain:
    global _ARM
    if _ARM is None:
        _ARM = ArmChain("left", urdf_path=URDF)
    return _ARM


def ik(q_seed, T_goal):
    """DLS IK, verbatim robo02 scripts/explore_collect.py:67-78 (also probes/probe_gate.py).
    Returns (q, converged, iterations_used). q is never wrapped."""
    A = arm()
    q = np.array(q_seed, float)
    for it in range(IK_ITERS):
        T = A.fk_world(q)
        err = np.concatenate([T_goal[:3, 3] - T[:3, 3], log_so3(T_goal[:3, :3] @ T[:3, :3].T)])
        if np.linalg.norm(err[:3]) < IK_TOL_POS and np.linalg.norm(err[3:]) < IK_TOL_ROT:
            return q, True, it
        J = A.jacobian_world(q)
        q = q + np.clip(J.T @ np.linalg.solve(J @ J.T + IK_DAMPING ** 2 * np.eye(6), err), -IK_CLIP, IK_CLIP)
    return q, False, IK_ITERS


def quat_walk(q, prev_quat):
    """Flip q (wxyz) if dot(q, prev_quat) < 0 -- the online form of convert_to_iws.quat_sign_continuous."""
    q = np.asarray(q, np.float64).copy()
    if prev_quat is not None and float(np.dot(q, np.asarray(prev_quat, np.float64))) < 0:
        q = -q
    return q


def state_ee8(env, prev_quat=None):
    """8-d raw state with TRAINING semantics: achieved env.get_arm_pose('left') (world fl_link6,
    wxyz; transforms3d returns w >= 0) with the quaternion sign-walked against `prev_quat`
    (None at the first observation of an episode), plus the COMMANDED gripper
    robot.get_left_gripper_val(). Caller keeps prev_quat = state[3:7] for the next call."""
    p = np.asarray(env.get_arm_pose("left"), np.float64)
    p[3:7] = quat_walk(p[3:7], prev_quat)
    return np.concatenate([p, [float(env.robot.get_left_gripper_val())]])


# ----------------------------------------------------------------------------------------------
# driver
# ----------------------------------------------------------------------------------------------
class EE8Driver:
    """Drives the left arm of a set-up adjust_bottle env with absolute ee8 targets.

    info dict returned by step()/step_norm():
      ik_converged (bool), ik_iters (int), guard_hit (bool: some |q_goal - q_cmd| > GUARD before clip),
      max_dq (rad, max |q_goal - q_cmd| AFTER the guard), max_dq_raw (before the guard),
      track_err_mm / rot_err_deg (achieved fl_link6 after the step vs this step's commanded pose),
      success_any_substep (bool), first_success_substep (1..25 or None, within this step),
      success_now (check_success() after the last substep),
      achieved (7,) raw achieved pose (canonical sign, as get_arm_pose returns it),
      target (8,) raw target actually commanded (unit quat, gripper clipped),
      quat_norm (norm of the raw quat before normalisation), ms_ik, ms_phys,
      step_idx (1-based count of BC steps since reset).
    Episode-level attributes after steps: n_steps, first_success_step (1-based BC step of the first
    substep success, None if none), first_success_substep_global (1-based physics substep),
    first_success_step_end (first step whose success_now was True).
    """

    def __init__(self, env, guard: float = GUARD, mode: str = "interp"):
        assert mode in ("interp", "direct"), mode
        self.env = env
        self.guard = float(guard)
        self.mode = mode
        load_normalizer()
        arm()

    # call right after rt_sim.setup(env, args, seed)
    def reset(self):
        r = self.env.robot
        self.q_cmd = np.array(r.get_left_arm_jointState()[:6], np.float64)   # drive targets (home)
        self.g_cmd = float(r.get_left_gripper_val())
        self.n_steps = 0
        self.first_success_step = None
        self.first_success_substep_global = None
        self.first_success_step_end = None
        self.right_pose0 = np.asarray(self.env.get_arm_pose("right"), np.float64)
        self.last_quat = None

    def right_arm_drift(self):
        """(mm, deg) of the uncommanded right arm's fl/fr_link6 pose vs its pose at reset()."""
        p = np.asarray(self.env.get_arm_pose("right"), np.float64)
        return (float(np.linalg.norm(p[:3] - self.right_pose0[:3]) * 1000.0),
                float(rot_angle_deg(pose7_to_mat(p)[:3, :3], pose7_to_mat(self.right_pose0)[:3, :3])))

    def step_norm(self, a_norm):
        """One BC step from a NORMALISED policy action: clip to [-1, 1], unnormalise, step()."""
        return self.step(unnormalize(np.clip(np.asarray(a_norm, np.float64).reshape(8), -1.0, 1.0)))

    def step(self, ee8_raw):
        env, r = self.env, self.env.robot
        raw = np.asarray(ee8_raw, np.float64).reshape(8).copy()
        qn = float(np.linalg.norm(raw[3:7]))
        if qn > 1e-9:
            quat = raw[3:7] / qn
        else:                                           # degenerate policy output: hold orientation
            quat = mat_to_quat_wxyz(pose7_to_mat(np.asarray(env.get_arm_pose("left"), float))[:3, :3])
        tgt7 = np.concatenate([raw[:3], quat])
        g_goal = float(np.clip(raw[7], 0.0, 1.0))

        t0 = time.perf_counter()
        q_ik, ok, iters = ik(self.q_cmd, pose7_to_mat(tgt7))
        d_raw = q_ik - self.q_cmd
        guard_hit = bool(np.any(np.abs(d_raw) > self.guard))
        q_goal = self.q_cmd + np.clip(d_raw, -self.guard, self.guard)
        t1 = time.perf_counter()

        dq = q_goal - self.q_cmd
        vel = dq / STEP_DT
        zeros = np.zeros(6)
        any_succ, first_sub = False, None
        for i in range(1, SUB + 1):
            if self.mode == "interp":
                r.set_arm_joints(self.q_cmd + dq * i / SUB, vel, "left")
                r.set_gripper(self.g_cmd + (g_goal - self.g_cmd) * i / SUB, "left")
            else:                                        # negative control
                r.set_arm_joints(q_goal, zeros, "left")
                r.set_gripper(g_goal, "left")
            env.scene.step()
            if env.check_success():
                if not any_succ:
                    first_sub = i
                any_succ = True
        t2 = time.perf_counter()
        self.q_cmd, self.g_cmd = q_goal, g_goal
        self.n_steps += 1

        success_now = bool(env.check_success())
        if any_succ and self.first_success_step is None:
            self.first_success_step = self.n_steps
            self.first_success_substep_global = (self.n_steps - 1) * SUB + first_sub
        if success_now and self.first_success_step_end is None:
            self.first_success_step_end = self.n_steps

        ach = np.asarray(env.get_arm_pose("left"), np.float64)
        track_mm = float(np.linalg.norm(ach[:3] - tgt7[:3]) * 1000.0)
        rot_deg = float(rot_angle_deg(pose7_to_mat(ach)[:3, :3], pose7_to_mat(tgt7)[:3, :3]))
        return {
            "step_idx": self.n_steps,
            "ik_converged": bool(ok), "ik_iters": int(iters), "guard_hit": guard_hit,
            "max_dq": float(np.abs(dq).max()), "max_dq_raw": float(np.abs(d_raw).max()),
            "track_err_mm": track_mm, "rot_err_deg": rot_deg,
            "success_any_substep": bool(any_succ), "first_success_substep": first_sub,
            "success_now": success_now,
            "achieved": ach, "target": np.concatenate([tgt7, [g_goal]]), "quat_norm": qn,
            "ms_ik": (t1 - t0) * 1000.0, "ms_phys": (t2 - t1) * 1000.0,
        }
