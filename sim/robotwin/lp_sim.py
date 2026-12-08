# === REFERENCE === outputs/diagnostics/lift_pot_20261025/code/lp_sim.py (2026-10-25, the lift_pot collection layer), copied
# 2026-11-13 for branch simulator_rl: the scene (forced pot), the two-arm driver BiDriver and the UNRECORDED pre-roll, verbatim.
# Not vendored (deleted, each spot marked CHANGED): the collectors' Recorder, the slowcollect speed law (hold / move / grip_ramp),
# the scripted expert and episode_meta -- sim/robotwin/episode.py records instead. `diff` the two files to review.
#!/usr/bin/env python
"""RoboTwin lift_pot, bimanual, orientation-locked EE-space simulation layer (2026-10-25).

User (10-25): a new IWS on RoboTwin lift_pot (two arms), both grippers locked vertical to the table so the action is 8-d =
two xyz + two gripper commands; collection and training on Delta.

Action / state (8,): [xL yL zL gL  xR yR zR gR]  -- ACHIEVED world position of each arm's EE frame (env.get_arm_pose, the
fl_/fr_link6 pose RoboTwin reports, metres) + the COMMANDED gripper value (1 open, 0 closed), 10 Hz = 25 physics substeps of
1/250 s, exactly the ee8 semantics minus the quaternion.  Both EE orientations are held at TOP_DOWN (RoboTwin's
GRASP_DIRECTION_DIC["top_down"], wxyz [-0.5, 0.5, -0.5, -0.5] in the get_arm_pose frame): pointing axis x -> world -z, the
finger axis y -> world -x (the fingers close along world x), z -> world +y.  `finger_yaw` rotates that about world z.
The h5 still stores each arm's full achieved pose (ee_left / ee_right, 8 each: pose 7 + gripper) for diagnostics.

Pieces reused verbatim from the bottle / laptop collections (code/rt = robotwin_sim_eval_20260917/code, code/sc = slowdata_20260924/code):
  rt_sim            RoboTwin boot (curobo stubbed, mplib planners never used: need_plan=False), wm50_w0 args, head render
  ee8_driver        IK constants (damped least squares, 60 iters, clip 0.2 rad, tol 0.5 mm / 5e-3 rad), guard 0.5 rad/step, 25 substeps
  arx5_kinematics   ArmChain('left' | 'right') FK / Jacobian of the aloha-agilex URDF
  slowcollect       the PushT-matched speed law (sample_v / profile / retime), GRIP_STEP 0.125, jsonl + lock helpers
Forced pot placement (model_id, x, y, yaw) follows recollect_20261019/code/forced_scene.py: the env's class is swapped for a
subclass whose load_actors places the pot; RoboTwin's own random placement when pose is None.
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
# CHANGED (2026-11-13): package imports (were sys.path inserts of LP_BASE/code/{rt,sc}); the RoboTwin root is rt_sim.RT (ROBOTWIN_ROOT);
# slowcollect (the collectors' speed law) is not vendored -- the two constants used below are inlined (TIP_LEN, GRIP_STEP)
from sim.robotwin import arx5_kinematics as K  # noqa: E402
from sim.robotwin import ee8_driver as D8  # noqa: E402  (constants only; its driver is left-arm only)
from sim.robotwin import rt_sim  # noqa: E402
RT = rt_sim.RT  # CHANGED (2026-11-13)

ARMS = ("left", "right")
URDF = os.path.join(RT, "assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
TOP_DOWN = np.array([-0.5, 0.5, -0.5, -0.5], np.float64)   # wxyz, get_arm_pose frame
POT_BASE_Q = [0.704141, 0.0, 0.0, 0.71006]                   # lift_pot.load_actors qpos (yaw 90.5 deg: handles along world x)
POT_MODEL = "060_kitchenpot"
TABLE_Z = 0.741                                              # RoboTwin table top (zlim default of the object loaders)
TIP_LEN = 0.08457 + 0.071                                    # 0.156 m, EE frame origin -> fingertip along the pointing axis  # CHANGED (2026-11-13): = slowcollect.TIP_LEN
TCP = 0.12                                                   # EE frame origin -> gripper centre (RoboTwin gripper_bias)
SUB, STEP_DT, GUARD = D8.SUB, D8.STEP_DT, D8.GUARD
GRIP_STEP = 0.125  # CHANGED (2026-11-13): = slowcollect.GRIP_STEP (8 steps open -> closed)
MAX_STEPS = int(os.environ.get("LP_MAX_STEPS", "420"))
WD_STEP = float(os.environ.get("LP_STEP_TIMEOUT", "90"))
PHASES = {"start": 0, "approach": 1, "descend": 2, "close": 3, "lift": 4, "hold": 5, "carry": 6, "lower": 7, "open": 8,
          "retreat": 9, "wander": 10, "push": 11, "explore": 12, "release": 13, "regrasp": 14, "preroll": 15}
# default per-arm workspace box for commanded EE positions (world, metres); gate 1 refines it from the reachability scan
WS = {"left": (np.array([-0.55, -0.45, TABLE_Z + TIP_LEN + 0.005]), np.array([0.10, 0.35, 1.30])),
      "right": (np.array([-0.10, -0.45, TABLE_Z + TIP_LEN + 0.005]), np.array([0.55, 0.35, 1.30]))}


# ------------------------------------------------------------------------------------------------------ rotations
def quat2mat(q):
    return K.quat_wxyz_to_mat(np.asarray(q, np.float64))


def mat2quat(R):
    return K.mat_to_quat_wxyz(np.asarray(R, np.float64))


def rz(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def grip_quat(finger_yaw_deg=0.0):
    """TOP_DOWN rotated about the world z axis (wxyz)."""
    return mat2quat(rz(finger_yaw_deg) @ quat2mat(TOP_DOWN))


def slerp(q0, q1, s):
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    if float(np.dot(q0, q1)) < 0:
        q1 = -q1
    d = float(np.clip(np.dot(q0, q1), -1.0, 1.0))
    if d > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    th = math.acos(d)
    return (math.sin((1 - s) * th) * q0 + math.sin(s * th) * q1) / math.sin(th)


def yaw_quat_pot(yaw_deg):
    import transforms3d as t3d
    return t3d.quaternions.qmult(np.asarray(POT_BASE_Q, float), t3d.euler.euler2quat(0.0, 0.0, math.radians(yaw_deg)))


# ------------------------------------------------------------------------------------------------------ scene
FORCE = {"pose": None}
_CLS = {}


def _forced_class(base):
    if base in _CLS:
        return _CLS[base]
    from envs.utils import rand_create_sapien_urdf_obj

    def load_actors(self):
        m, x, y, yaw = FORCE["pose"]
        self.model_name = POT_MODEL
        self.model_id = int(m)
        self.pot = rand_create_sapien_urdf_obj(scene=self, modelname=self.model_name, modelid=self.model_id,
                                               xlim=[x, x], ylim=[y, y], rotate_rand=False, qpos=yaw_quat_pot(yaw))
        px, py = self.pot.get_pose().p[0], self.pot.get_pose().p[1]
        self.prohibited_area.append([px - 0.3, py - 0.1, px + 0.3, py + 0.1])

    cls = type(f"{base.__name__}_forced", (base,), {"load_actors": load_actors, "_forced": True})
    _CLS[base] = cls
    return cls


def load_args():
    import copy
    a = copy.deepcopy(rt_sim.load_args("wm50_w0", "lift_pot"))
    a["camera"]["collect_wrist_camera"] = False
    return a


def make_env():
    return rt_sim.make_env("lift_pot")


def setup(env, args, seed, pose=None):
    """pose = (model_id, x, y, yaw_deg) forces the pot; None = RoboTwin's own draw (model 0/1, +-5 cm, yaw +-22.5 deg)."""
    base = type(env)
    if getattr(base, "_forced", False):
        base = base.__mro__[1]
    if pose is None:
        env.__class__ = base
        FORCE["pose"] = None
    else:
        env.__class__ = _forced_class(base)
        FORCE["pose"] = (int(pose[0]), float(pose[1]), float(pose[2]), float(pose[3]))
    rt_sim.setup(env, args, int(seed))
    return env


def pot_state(env):
    p = env.pot.get_pose()
    cps = np.stack([np.asarray(env.pot.get_contact_point(i)[:3], float) for i in (0, 1)])
    try:
        lid = float(np.asarray(env.pot.get_qpos(), float).reshape(-1)[0])
    except Exception:  # noqa: BLE001
        lid = float("nan")
    from envs.utils import get_face_prod
    up = float(get_face_prod(p.q, [0, 0, 1], [0, 0, 1]))
    return dict(p=np.asarray(p.p, float), q=np.asarray(p.q, float), cp=cps, lid=lid, up=up)


def handles(env):
    """{'left': cp, 'right': cp}: the handle with the smaller world x goes to the left arm."""
    st = pot_state(env)
    i = int(np.argmin(st["cp"][:, 0]))
    return {"left": st["cp"][i], "right": st["cp"][1 - i]}, st


def arm_pose(env, side):
    return np.asarray(env.get_arm_pose(side), np.float64)


def grip_val(env, side):
    return float(env.robot.get_left_gripper_val() if side == "left" else env.robot.get_right_gripper_val())


def tcp_pos(env, side):
    return np.asarray((env.robot.get_left_tcp_pose() if side == "left" else env.robot.get_right_tcp_pose())[:3], float)


def joint_state(env, side):
    r = env.robot
    return np.array((r.get_left_arm_jointState() if side == "left" else r.get_right_arm_jointState())[:6], np.float64)


# ------------------------------------------------------------------------------------------------------ driver
_CHAINS = {}


def chain(side):
    if side not in _CHAINS:
        _CHAINS[side] = K.ArmChain(side, urdf_path=URDF)
    return _CHAINS[side]


def ik(side, q_seed, T_goal):
    """ee8_driver.ik with the chain as a parameter. Returns (q, converged, iterations)."""
    A = chain(side)
    q = np.array(q_seed, float)
    for it in range(D8.IK_ITERS):
        T = A.fk_world(q)
        err = np.concatenate([T_goal[:3, 3] - T[:3, 3], K.log_so3(T_goal[:3, :3] @ T[:3, :3].T)])
        if np.linalg.norm(err[:3]) < D8.IK_TOL_POS and np.linalg.norm(err[3:]) < D8.IK_TOL_ROT:
            return q, True, it
        J = A.jacobian_world(q)
        q = q + np.clip(J.T @ np.linalg.solve(J @ J.T + D8.IK_DAMPING ** 2 * np.eye(6), err), -D8.IK_CLIP, D8.IK_CLIP)
    return q, False, D8.IK_ITERS


def se3(R, p):
    return K.se3(np.asarray(R, float), np.asarray(p, float))


class BiDriver:
    """Both arms with absolute EE targets (position + quaternion) or joint targets; one 10 Hz step = 25 substeps in which
    both arms' drive targets are interpolated (ee8_driver.step / slowcollect.step_joint, verbatim logic, for two arms)."""

    def __init__(self, env, guard=GUARD):
        self.env, self.guard = env, float(guard)
        self.q = {s: None for s in ARMS}
        self.g = {s: None for s in ARMS}
        self.n_steps = 0
        for s in ARMS:
            chain(s)

    def reset(self):
        for s in ARMS:
            self.q[s] = joint_state(self.env, s)
            self.g[s] = grip_val(self.env, s)
        self.n_steps = 0

    def fk(self, side, q=None):
        return chain(side).fk_world(self.q[side] if q is None else q)

    def step(self, tgt):
        """tgt: {side: None (hold) | {'p': xyz, 'q': wxyz, 'g': float} | {'qj': joints6, 'g': float}}; missing side = hold."""
        env, r = self.env, self.env.robot
        q0, g0, q1, g1, Tc, inf = {}, {}, {}, {}, {}, {}
        t0 = time.perf_counter()
        for s in ARMS:
            t = tgt.get(s)
            q0[s], g0[s] = self.q[s].copy(), self.g[s]
            if t is None:
                q1[s], g1[s], Tc[s] = q0[s].copy(), g0[s], None
                inf[s] = dict(ik_ok=True, iters=0, guard=False)
                continue
            g1[s] = float(np.clip(t.get("g", g0[s]), 0.0, 1.0))
            if "qj" in t:
                q_goal, ok, iters = np.asarray(t["qj"], float).reshape(6), True, 0
                Tc[s] = None
            else:
                q_ = np.asarray(t["q"], float)
                Tc[s] = se3(quat2mat(q_ / np.linalg.norm(q_)), t["p"])
                q_goal, ok, iters = ik(s, q0[s], Tc[s])
            d = q_goal - q0[s]
            inf[s] = dict(ik_ok=bool(ok), iters=int(iters), guard=bool(np.any(np.abs(d) > self.guard)))
            q1[s] = q0[s] + np.clip(d, -self.guard, self.guard)
        t1 = time.perf_counter()
        dq = {s: q1[s] - q0[s] for s in ARMS}
        any_succ = False
        for i in range(1, SUB + 1):
            for s in ARMS:
                r.set_arm_joints(q0[s] + dq[s] * i / SUB, dq[s] / STEP_DT, s)
                r.set_gripper(g0[s] + (g1[s] - g0[s]) * i / SUB, s)
            env.scene.step()
            if env.check_success():
                any_succ = True
        t2 = time.perf_counter()
        self.q, self.g = q1, g1
        self.n_steps += 1
        out = dict(success_any=bool(any_succ), success_now=bool(env.check_success()), ms_ik=(t1 - t0) * 1e3, ms_phys=(t2 - t1) * 1e3)
        for s in ARMS:
            T = Tc[s] if Tc[s] is not None else self.fk(s, q1[s])
            ach = arm_pose(env, s)
            inf[s]["track_mm"] = float(np.linalg.norm(ach[:3] - T[:3, 3]) * 1e3)
            inf[s]["rot_deg"] = float(K.rot_angle_deg(quat2mat(ach[3:7]), T[:3, :3]))
            inf[s]["target"] = np.r_[T[:3, 3], mat2quat(T[:3, :3]), g1[s]]
            out[s] = inf[s]
        return out


# CHANGED (2026-11-13): class Recorder (the collectors' h5 recorder) not vendored -- sim/robotwin/episode.py records


# ------------------------------------------------------------------------------------------------------ moves (speed law)
# CHANGED (2026-11-13): hold / move / grip_ramp (slowcollect's speed law for the scripted collectors) not vendored


def preroll(env, drv, quat, starts, n=40, g=None):
    """UNRECORDED: both arms from RoboTwin's home pose (pointing forward) to the locked vertical orientation at `starts`
    {side: xyz}, position and orientation interpolated over n steps with a cosine profile (rotation <= 6 deg/step at n=40
    for the 90 deg pitch).  The recorded episode starts after this, so every recorded frame has the locked orientation."""
    p0 = {s: arm_pose(env, s) for s in ARMS}
    gg = {s: (g or {}).get(s, drv.g[s]) for s in ARMS}
    bad = 0
    for i in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * i / n)
        tg = {s: dict(p=p0[s][:3] + f * (np.asarray(starts[s], float) - p0[s][:3]), q=slerp(p0[s][3:7], quat[s], f), g=gg[s]) for s in ARMS}
        info = drv.step(tg)
        bad += int(not info["left"]["ik_ok"]) + int(not info["right"]["ik_ok"])
    # settle: a few steps on the final target so the achieved pose converges
    for _ in range(5):
        info = drv.step({s: dict(p=np.asarray(starts[s], float), q=quat[s], g=gg[s]) for s in ARMS})
    err = {s: (info[s]["track_mm"], info[s]["rot_deg"]) for s in ARMS}
    return dict(ik_fail=bad, track_mm={s: round(err[s][0], 2) for s in ARMS}, rot_deg={s: round(err[s][1], 2) for s in ARMS})


# ------------------------------------------------------------------------------------------------------ scripted expert
G_APPROACH = 0.5   # gripper during approach / descent: RoboTwin's lift_pot expert closes both grippers to 0.5 first (play_once), the
                   # fully open inner finger (4.75 cm from the handle) would come down onto the pot rim (gate 1 smoke: 27 mm stuck at
                   # the grasp height, 2026-10-25); 0.5 = ~4 cm opening, the inner finger clears the body


# CHANGED (2026-11-13): run_expert (the scripted expert) and episode_meta (the collectors' per-episode record) not vendored
