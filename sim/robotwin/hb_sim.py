# === REFERENCE === outputs/diagnostics/handover_block_20261027/code/hb_sim.py (2026-10-27, the handover_block collection layer),
# copied 2026-11-13 for branch simulator_rl: the scene (forced box + pad), state readers and geometry helpers, verbatim. Not vendored
# (deleted, each spot marked CHANGED): the collectors' Recorder, the scripted expert and episode_meta -- sim/robotwin/episode.py
# records instead. `diff` the two files to review.
#!/usr/bin/env python
"""RoboTwin handover_block, bimanual, orientation-locked EE-space simulation layer (2026-10-27).

User (10-27): train a new IWS on RoboTwin handover_block on robo02; before that, make the gripper 8-d: the orientation is the
initial (horizontal) one and is never adjusted afterwards -> explore feasibility and design the data collection.

Action / state (8,): [xL yL zL gL  xR yR zR gR] -- ACHIEVED world position of each arm's EE frame (env.get_arm_pose, the
fl_/fr_link6 pose, metres) + the COMMANDED gripper value (1 open, 0 closed), 10 Hz = 25 physics substeps -- the lift_pot
layout (outputs/diagnostics/lift_pot_20261025/code/lp_sim.py, whose driver / recorder / speed-law pieces are imported here).
Both EE orientations are held at one locked quaternion LOCK (wxyz, get_arm_pose frame):
  "home"  the orientation the arms have at RoboTwin's home state (all joints 0): horizontal, pointing forward (+y)
  "front" RoboTwin GRASP_DIRECTION_DIC["front"] [-0.707, 0, 0, -0.707]: x -> world +y (pointing), y -> world -x (fingers)
Geometry of the EE frame: pointing axis x, finger axis y (fl_joint7/8 prismatic along +-y at x = 0.0846, opening 2 x 4.77 cm),
TCP (gripper centre) at 0.12 m along x (RoboTwin gripper_bias), finger tips at ~0.156 m.

The box (handover_block.load_actors): 6 x 6 x 20 cm standing on the table, centre z 0.842, x in [-0.25, -0.05], y in [0, 0.25],
yaw 22.5 deg +- 0.2 rad; 8 side contact points in two rings at centre +-0.07 m (RoboTwin's own expert grasps the upper ring
with the left arm, the lower ring with the right arm, both horizontal side grasps); functional point 0 = bottom centre.
Target plate 10 x 10 x 1 cm at x in [0.1, 0.25], y in [0.15, 0.2]; success = box bottom within 3 cm (xy) / 1 cm (z) of the
plate's top centre and the right gripper open.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
from sim.robotwin import lp_sim as L  # noqa: E402  CHANGED (2026-11-13): package import (was a sys.path insert of LP_CODE)

ARMS = L.ARMS
TABLE_Z, TCP, TIP_LEN = L.TABLE_Z, L.TCP, L.TIP_LEN
K, D8 = L.K, L.D8  # CHANGED (2026-11-13): no slowcollect (SC) in this branch
FRONT = np.array([-0.707107, 0.0, 0.0, -0.707107], np.float64)
BOX_HALF = np.array([0.03, 0.03, 0.10])
BOX_Z0 = 0.842
BOX_YAW0_DEG = 22.5                                           # handover_block qpos [0.981, 0, 0, 0.195]
RING = 0.07                                                   # contact rings at centre +- 0.7 * half_z
MAX_STEPS = int(os.environ.get("HB_MAX_STEPS", "800"))
PHASES = {"start": 0, "approach": 1, "descend": 2, "close": 3, "lift": 4, "hold": 5, "carry": 6, "lower": 7, "open": 8,
          "retreat": 9, "wander": 10, "push": 11, "explore": 12, "release": 13, "regrasp": 14, "preroll": 15,
          "handover_approach": 16, "handover_close": 17, "handover_open": 18, "place": 19}
# per-arm workspace box for commanded link6 positions (world); z floor = table + gripper half-height + margin (gate 1 measures it)
WS = {"left": (np.array([-0.60, -0.45, TABLE_Z + 0.04]), np.array([0.15, 0.45, 1.30])),
      "right": (np.array([-0.15, -0.45, TABLE_Z + 0.04]), np.array([0.60, 0.45, 1.30]))}

quat2mat, mat2quat, slerp, se3, ik, chain = L.quat2mat, L.mat2quat, L.slerp, L.se3, L.ik, L.chain
arm_pose, grip_val, tcp_pos, joint_state = L.arm_pose, L.grip_val, L.tcp_pos, L.joint_state
BiDriver = L.BiDriver  # CHANGED (2026-11-13): hold / move / grip_ramp (the speed law) not vendored


# ------------------------------------------------------------------------------------------------------ scene
FORCE = {"pose": None}
_CLS = {}


def _forced_class(base):
    """handover_block with a fixed box pose (x, y, yaw_deg) and target plate (tx, ty)."""
    if base in _CLS:
        return _CLS[base]
    from envs.utils import create_box, rand_pose
    import transforms3d as t3d

    def load_actors(self):
        x, y, yaw, tx, ty = FORCE["pose"]
        q = t3d.euler.euler2quat(0.0, 0.0, math.radians(yaw))
        self.box = create_box(scene=self, pose=rand_pose(xlim=[x, x], ylim=[y, y], zlim=[BOX_Z0], qpos=list(q), rotate_rand=False),
                              half_size=tuple(BOX_HALF), color=(1, 0, 0), name="box", boxtype="long")
        self.target_box = create_box(scene=self, pose=rand_pose(xlim=[tx, tx], ylim=[ty, ty]), half_size=(0.05, 0.05, 0.005),
                                     color=(0, 0, 1), name="target_box", is_static=True)
        self.add_prohibit_area(self.box, padding=0.1)
        self.add_prohibit_area(self.target_box, padding=0.1)
        self.block_middle_pose = [0, 0.0, 0.9, 0, 1, 0, 0]

    cls = type(f"{base.__name__}_forced", (base,), {"load_actors": load_actors, "_forced": True})
    _CLS[base] = cls
    return cls


def load_args():
    import copy
    a = copy.deepcopy(L.rt_sim.load_args("wm50_w0", "handover_block"))
    a["camera"]["collect_wrist_camera"] = False
    return a


def make_env():
    return L.rt_sim.make_env("handover_block")


def setup(env, args, seed, pose=None):
    """pose = (x, y, yaw_deg, tx, ty) forces box and target; None = RoboTwin's own draw."""
    base = type(env)
    if getattr(base, "_forced", False):
        base = base.__mro__[1]
    if pose is None:
        env.__class__ = base
        FORCE["pose"] = None
    else:
        env.__class__ = _forced_class(base)
        FORCE["pose"] = tuple(float(v) for v in pose)
    L.rt_sim.setup(env, args, int(seed))
    return env


def draw_pose(rng, kind="default", box_x=(-0.25, -0.05), box_y=(0.0, 0.25), yaw_half=11.46, tgt_x=(0.1, 0.25), tgt_y=(0.15, 0.2)):
    """RoboTwin's ranges by default (yaw 22.5 deg +- 0.2 rad); kind='given' uses the given limits as they are."""
    return (float(rng.uniform(*box_x)), float(rng.uniform(*box_y)), float(BOX_YAW0_DEG + rng.uniform(-yaw_half, yaw_half)),
            float(rng.uniform(*tgt_x)), float(rng.uniform(*tgt_y)))


# ------------------------------------------------------------------------------------------------------ state
def box_state(env):
    from envs.utils import get_face_prod
    p = env.box.get_pose()
    fp0 = np.asarray(env.box.get_functional_point(0, "pose").p, float)
    up = float(get_face_prod(p.q, [0, 0, 1], [0, 0, 1]))
    return dict(p=np.asarray(p.p, float), q=np.asarray(p.q, float), fp0=fp0, up=up)


def target_top(env):
    return np.asarray(env.target_box.get_functional_point(1, "pose").p, float)


def rings(env, dz_up=RING, dz_lo=-RING):
    """Grasp points on the box's vertical axis: upper ring (left arm) and lower ring (right arm), world."""
    c = box_state(env)["p"]
    return {"left": c + np.array([0.0, 0.0, dz_up]), "right": c + np.array([0.0, 0.0, dz_lo])}


def lock_frame(q):
    R = quat2mat(np.asarray(q, float))
    return dict(R=R, d=R[:, 0].copy(), f=R[:, 1].copy(), u=R[:, 2].copy())


def link6_for_tcp(P, d, back=0.0):
    """link6 position so that the TCP (0.12 m along the pointing axis d) sits at P, pulled back by `back` along d."""
    return np.asarray(P, float) - (TCP + float(back)) * np.asarray(d, float)


def contacts(env):
    """Counts of contact pairs by class from the physics scene: arm-arm, arm-table, box-table, box-arm, box-target."""
    out = dict(arm_arm=0, arm_table=0, box_table=0, box_arm=0, box_target=0, arm_arm_pairs=[])
    try:
        for c in env.scene.get_contacts():
            names = []
            for b in c.bodies:
                try:
                    names.append(b.entity.get_name())
                except Exception:  # noqa: BLE001
                    names.append(str(getattr(b, "name", "")))
            a, b = names[0], names[1]
            cls = {n: ("L" if n.startswith("fl_") else "R" if n.startswith("fr_") else "box" if n == "box" else
                       "tgt" if n == "target_box" else "table" if "table" in n.lower() else "o") for n in (a, b)}
            s = {cls[a], cls[b]}
            if s == {"L", "R"}:
                out["arm_arm"] += 1
                out["arm_arm_pairs"].append("|".join(sorted((a, b))))
            elif ("L" in s or "R" in s) and "table" in s:
                out["arm_table"] += 1
            elif s == {"box", "table"}:
                out["box_table"] += 1
            elif "box" in s and ("L" in s or "R" in s):
                out["box_arm"] += 1
            elif s == {"box", "tgt"}:
                out["box_target"] += 1
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------------------------------------------ recorder
# CHANGED (2026-11-13): class Recorder, run_expert (the scripted expert) and episode_meta not vendored -- sim/robotwin/episode.py
# records, collect/teleop_robotwin.py drives
