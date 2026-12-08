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
B = Path(os.environ.get("LP_BASE", str(HERE.parent)))
RT = os.environ.get("RT", str(B / "RoboTwin"))
os.environ["RT"] = RT
RT_CODE = os.environ.get("RT_CODE", str(B / "code" / "rt"))
SC_CODE = os.environ.get("SLOW_CODE", str(B / "code" / "sc"))
for p in (RT_CODE, SC_CODE, str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import arx5_kinematics as K  # noqa: E402
import ee8_driver as D8  # noqa: E402  (constants only; its driver is left-arm only)
import rt_sim  # noqa: E402
import slowcollect as SC  # noqa: E402

ARMS = ("left", "right")
URDF = os.path.join(RT, "assets/embodiments/aloha-agilex/urdf/arx5_description_isaac.urdf")
TOP_DOWN = np.array([-0.5, 0.5, -0.5, -0.5], np.float64)   # wxyz, get_arm_pose frame
POT_BASE_Q = [0.704141, 0.0, 0.0, 0.71006]                   # lift_pot.load_actors qpos (yaw 90.5 deg: handles along world x)
POT_MODEL = "060_kitchenpot"
TABLE_Z = 0.741                                              # RoboTwin table top (zlim default of the object loaders)
TIP_LEN = SC.TIP_LEN                                         # 0.156 m, EE frame origin -> fingertip along the pointing axis
TCP = 0.12                                                   # EE frame origin -> gripper centre (RoboTwin gripper_bias)
SUB, STEP_DT, GUARD = D8.SUB, D8.STEP_DT, D8.GUARD
GRIP_STEP = SC.GRIP_STEP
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


# ------------------------------------------------------------------------------------------------------ recorder
class Recorder:
    """One recorded frame per 10 Hz step: both arms' achieved state, the 8-d action, pot state, head render (JPEG q95 of the
    RGB array as returned by rt_sim.head_rgb, no colour conversion -- the recipe of every previous collection)."""

    def __init__(self, env, drv, quat, ws=WS):
        import cv2
        self.env, self.drv, self.cv2, self.ws = env, drv, cv2, ws
        self.quat = {s: np.asarray(quat[s], float) for s in ARMS}
        self.prevq = {s: None for s in ARMS}
        self.S = {k: [] for k in ("ee_left", "ee_right", "act8", "pot_p", "pot_q", "cp", "lid", "up", "tcp_dist", "frame")}
        self.T = {k: [] for k in ("target", "phase", "succ_any", "succ_now", "ik_ok", "guard", "track_mm", "rot_deg", "ms_render")}
        self.close_idx = {s: None for s in ARMS}
        self.observe()

    def observe(self):
        env = self.env
        if WD_STEP > 0:
            import faulthandler
            faulthandler.dump_traceback_later(WD_STEP, exit=True)
        ee = {}
        for s in ARMS:
            p = arm_pose(env, s)
            p[3:7] = D8.quat_walk(p[3:7], self.prevq[s]); self.prevq[s] = p[3:7].copy()
            ee[s] = np.r_[p, grip_val(env, s)]
        st = pot_state(env)
        t = time.perf_counter()
        rgb = rt_sim.head_rgb(env)
        ms = (time.perf_counter() - t) * 1e3
        ok, buf = self.cv2.imencode(".jpg", rgb)
        assert ok
        self.last_rgb = rgb
        self.S["ee_left"].append(ee["left"]); self.S["ee_right"].append(ee["right"])
        self.S["act8"].append(np.r_[ee["left"][:3], ee["left"][7], ee["right"][:3], ee["right"][7]])
        self.S["pot_p"].append(st["p"]); self.S["pot_q"].append(st["q"]); self.S["cp"].append(st["cp"])
        self.S["lid"].append(st["lid"]); self.S["up"].append(st["up"])
        h, _ = handles(env)
        self.S["tcp_dist"].append(np.array([np.linalg.norm(tcp_pos(env, s) - h[s]) for s in ARMS]))
        self.S["frame"].append(np.frombuffer(buf.tobytes(), np.uint8))
        return ms

    def cur_p(self, side):
        return self.S["ee_" + side][-1][:3].copy()

    def cur_g(self, side):
        return float(self.S["ee_" + side][-1][7])

    @property
    def n(self):
        return len(self.T["phase"])

    def full(self):
        return self.n >= MAX_STEPS

    def step(self, tgt, phase):
        """tgt: {side: {'p': xyz, 'g': g} | {'qj': .., 'g': g} | None}; the quaternion is always this recorder's locked one."""
        T = {}
        for s in ARMS:
            t = tgt.get(s)
            if t is None:
                continue
            t = dict(t)
            if "p" in t:
                lo, hi = self.ws[s]
                t["p"] = np.clip(np.asarray(t["p"], float), lo, hi)
                t["q"] = self.quat[s]
            g_prev = self.drv.g[s]
            T[s] = t
            if self.close_idx[s] is None and float(t.get("g", g_prev)) < g_prev - 1e-6:
                self.close_idx[s] = self.n
        info = self.drv.step(T)
        ms = self.observe()
        self.T["target"].append(np.r_[info["left"]["target"][:3], info["left"]["target"][7], info["right"]["target"][:3], info["right"]["target"][7]])
        self.T["phase"].append(PHASES[phase]); self.T["succ_any"].append(info["success_any"]); self.T["succ_now"].append(info["success_now"])
        self.T["ik_ok"].append([info[s]["ik_ok"] for s in ARMS]); self.T["guard"].append([info[s]["guard"] for s in ARMS])
        self.T["track_mm"].append([info[s]["track_mm"] for s in ARMS]); self.T["rot_deg"].append([info[s]["rot_deg"] for s in ARMS])
        self.T["ms_render"].append(ms)
        return info

    def write_h5(self, path, meta):
        import h5py
        S = {k: np.asarray(v) for k, v in self.S.items() if k != "frame"}
        Tt = {k: np.asarray(v) for k, v in self.T.items()}
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        tmp = str(path) + ".part"
        with h5py.File(tmp, "w") as h:
            dt = h5py.vlen_dtype(np.uint8)
            fr = h.create_dataset("frames_jpg", (len(self.S["frame"]),), dtype=dt)
            for i, b in enumerate(self.S["frame"]):
                fr[i] = b
            for k, v in S.items():
                h.create_dataset(k, data=v)
            for k, v in Tt.items():
                h.create_dataset(k, data=v)
            h.attrs["meta"] = json.dumps(meta, default=float)
            h.attrs["action_layout"] = "act8 = [xL yL zL gL xR yR zR gR]: achieved EE position (world, m) + commanded gripper; orientation locked"
            h.attrs["quat_left"] = json.dumps([float(x) for x in self.quat["left"]])
            h.attrs["quat_right"] = json.dumps([float(x) for x in self.quat["right"]])
        os.replace(tmp, path)
        return str(path)


# ------------------------------------------------------------------------------------------------------ moves (speed law)
def hold(rec, n, phase="hold"):
    for _ in range(int(n)):
        if rec.full():
            return
        rec.step({}, phase)


def move(rec, goals, phase, rng, v=None, vmax=SC.V_MAX, g=None):
    """Straight-line EE moves of the given arms, one common trapezoid (slowcollect.profile) so they arrive together.
    goals: {side: xyz}; g: {side: gripper} held constant during the move (default: current commands)."""
    sides = [s for s in ARMS if s in goals]
    p0 = {s: rec.cur_p(s) for s in sides}
    p1 = {s: np.asarray(goals[s], float) for s in sides}
    gg = {s: (g or {}).get(s, rec.drv.g[s]) for s in sides}
    v = SC.sample_v(rng, vmax) if v is None else float(v)
    total = max(float(np.linalg.norm(p1[s] - p0[s])) / (v / 100.0) for s in sides)
    n = 0
    if total < 1e-9:
        return dict(v=round(v, 3), n=0)
    for c in SC.profile(total):
        if rec.full():
            break
        f = c / total
        rec.step({s: dict(p=p0[s] + f * (p1[s] - p0[s]), g=gg[s]) for s in sides}, phase)
        n += 1
    return dict(v=round(v, 3), n=n)


def grip_ramp(rec, sides, g_to, phase, hold_others=True):
    """Gripper(s) to g_to at GRIP_STEP per step, arms held (joint targets unchanged)."""
    sides = list(sides)
    while not rec.full():
        tg, done = {}, True
        for s in sides:
            g = rec.drv.g[s]
            if abs(g - g_to) > 1e-6:
                done = False
                tg[s] = dict(qj=rec.drv.q[s], g=g + float(np.clip(g_to - g, -GRIP_STEP, GRIP_STEP)))
        if done:
            return
        rec.step(tg, phase)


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


def run_expert(rec, env, rng, P):
    """Hover above both handles -> descend (TCP on the contact point) -> close -> lift together -> hold [-> lower, open, retreat].
    P: dict(pre_h, lift, hold, put_back, v_descend, g_approach).  Returns the per-phase record."""
    h, st0 = handles(env)
    d = {}
    ga = float(P.get("g_approach", G_APPROACH))
    hover = {s: h[s] + np.array([0.0, 0.0, TCP + P["pre_h"]]) for s in ARMS}
    grasp = {s: h[s] + np.array([0.0, 0.0, TCP + P.get("grasp_dz", 0.0)]) for s in ARMS}
    if abs(rec.drv.g["left"] - ga) > 1e-6 or abs(rec.drv.g["right"] - ga) > 1e-6:
        grip_ramp(rec, ARMS, ga, "approach")
    d["approach"] = move(rec, hover, "approach", rng, g={s: ga for s in ARMS})
    d["descend"] = move(rec, grasp, "descend", rng, v=P.get("v_descend"), vmax=1.2, g={s: ga for s in ARMS})
    hold(rec, 2, "descend")
    grip_ramp(rec, ARMS, 0.0, "close")
    hold(rec, 3, "close")
    lift = {s: rec.cur_p(s) + np.array([0.0, 0.0, P["lift"]]) for s in ARMS}
    d["lift"] = move(rec, lift, "lift", rng, vmax=1.5)
    hold(rec, int(P["hold"]), "hold")
    d["lifted_success"] = bool(env.check_success())
    d["pot_up_after_lift"] = float(pot_state(env)["up"])
    if P.get("put_back"):
        down = {s: rec.cur_p(s) - np.array([0.0, 0.0, P["lift"] - 0.005]) for s in ARMS}
        d["lower"] = move(rec, down, "lower", rng, vmax=1.5)
        hold(rec, 2, "lower")
        grip_ramp(rec, ARMS, 1.0, "open")
        up = {s: rec.cur_p(s) + np.array([0.0, 0.0, 0.08]) for s in ARMS}
        d["retreat"] = move(rec, up, "retreat", rng)
    return d


def episode_meta(rec, env, r):
    S = {k: np.asarray(v) for k, v in rec.S.items() if k != "frame"}
    Tt = {k: np.asarray(v) for k, v in rec.T.items()}
    a = S["act8"]
    r["n_steps"] = int(rec.n)
    for i, s in enumerate(ARMS):
        st = np.linalg.norm(np.diff(a[:, 4 * i:4 * i + 3], axis=0), axis=1) * 100
        mv = st[st >= 0.05]
        r[f"step_cm_{s}"] = dict(p50=round(float(np.median(st)), 3), p90=round(float(np.percentile(st, 90)), 3),
                                 max=round(float(st.max()), 3), moving_p50=round(float(np.median(mv)), 3) if len(mv) else None)
    r["success_any"] = bool(Tt["succ_any"].any()); r["success_end"] = bool(env.check_success())
    r["pot_z0"] = round(float(S["pot_p"][0, 2]), 4); r["pot_z_max"] = round(float(S["pot_p"][:, 2].max()), 4)
    r["pot_z_end"] = round(float(S["pot_p"][-1, 2]), 4)
    r["pot_up_min"] = round(float(S["up"].min()), 3); r["lid_max"] = round(float(np.nanmax(S["lid"])), 4) if np.isfinite(S["lid"]).any() else None
    r["pot_moved_xy_cm"] = round(float(np.linalg.norm(S["pot_p"][:, :2] - S["pot_p"][0, :2], axis=1).max() * 100), 2)
    r["fell_off_table"] = bool(S["pot_p"][-1, 2] < 0.70)
    r["tcp_dist_end_cm"] = [round(float(x) * 100, 2) for x in S["tcp_dist"][-1]]
    r["close_step"] = {s: rec.close_idx[s] for s in ARMS}
    ik = Tt["ik_ok"].astype(bool); gd = Tt["guard"].astype(bool); tr = Tt["track_mm"]
    r["faults"] = dict(ik_nonconv=[int((~ik[:, i]).sum()) for i in range(2)], guard=[int(gd[:, i].sum()) for i in range(2)],
                       track_gt10mm=[int((tr[:, i] > 10).sum()) for i in range(2)], rot_gt5deg=[int((Tt["rot_deg"][:, i] > 5).sum()) for i in range(2)])
    r["ms_render_mean"] = round(float(Tt["ms_render"].mean()), 1)
    return r
