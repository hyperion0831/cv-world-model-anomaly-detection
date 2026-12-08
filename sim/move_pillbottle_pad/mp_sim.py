#!/usr/bin/env python
"""RoboTwin move_pillbottle_pad, ONE working arm, orientation-locked 4-d EE-space simulation layer (2026-11-29).

User (11-29): a new RoboTwin environment for the IWS line, `move_pillbottle_pad`, single arm, 4-d actions: one arm picks the standing
pill bottle and puts it on the blue pad and lets go; the same working arm in every episode, bottle and pad drawn inside that arm's
reach; the other arm stays at its initial pose with the gripper open; success = RoboTwin's own check_success() (bottle within 3 cm of
the pad centre in x and in y, bottle resting at table height, both grippers open).

Action / state of the working arm (4,): [x y z g] -- ACHIEVED world position of the arm's EE frame (env.get_arm_pose, the fl_link6 pose
RoboTwin reports, metres) + the COMMANDED gripper value (1 open, 0 closed), 10 Hz = 25 physics substeps of 1/250 s: the lift pot /
handover block layout (outputs/diagnostics/lift_pot_20261025/code/lp_sim.py, whose driver / speed-law pieces are imported here) for
one arm.  A policy step a = [dx dy dz g] (world-frame translation increment + gripper target) becomes the absolute target
[state_xyz + scale * clip(d), g]; this layer adds the fixed wrist quaternion WRIST and holds the other arm (joint targets unchanged,
gripper open) and passes both to the RoboTwin joint drive (lp_sim.BiDriver: damped least-squares IK, 25 interpolated substeps).

The fixed wrist WRIST (wxyz, get_arm_pose frame = fl_link6; pointing axis x, finger axis y, TCP 0.12 m along x) is set by wrist_quat
(pitch_deg, yaw_deg): the pointing axis looks down by `pitch` from the horizontal, in the vertical plane that is `yaw` to the left of
straight ahead (+y); the finger axis stays horizontal.  pitch 90 = RoboTwin GRASP_DIRECTION_DIC["top_down"], pitch 0 / yaw 0 =
["front"].  The value used by the collection is WRIST_DEFAULT (calibrated in code/wrist_scan.py; see README_zh.md).

The scene (move_pillbottle_pad.load_actors with its draws replaced by a forced pose): pill bottle 080_pillbottle model `m` standing at
(bx, by) (origin = bottle base centre, z 0.741), blue pad 8 x 8 x 0.1 cm at (px, py).  RoboTwin's own draw for a LEFT-arm episode:
bottle x in [-0.25, -0.05], y in [-0.1, 0.1]; pad x in [-0.25, -0.05], y in [-0.2, 0.1], >= 10 cm from the bottle.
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
LP_CODE = os.environ.get("LP_CODE", str(HERE))
for p in (LP_CODE, str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)
import lp_sim as L  # noqa: E402  (sets RT / RT_CODE / SLOW_CODE on sys.path, imports rt_sim, slowcollect, kinematics)

ARMS = L.ARMS
WORK = os.environ.get("MP_ARM", "left")                       # the working arm of every episode
OTHER = "right" if WORK == "left" else "left"
TABLE_Z, TCP, TIP_LEN = L.TABLE_Z, L.TCP, L.TIP_LEN
SC, K, D8 = L.SC, L.K, L.D8
TASK = "move_pillbottle_pad"
MODEL = "080_pillbottle"
BOTTLE_H = 0.155                                              # every model: 15.5 cm tall (model_data*.json extents x scale 0.08)
BOTTLE_D = {1: 0.074, 2: 0.107, 3: 0.084, 4: 0.097, 5: 0.082}  # body diameter per model id (m)
PAD_HALF = 0.04
MAX_STEPS = int(os.environ.get("MP_MAX_STEPS", "700"))
PHASES = {"start": 0, "approach": 1, "descend": 2, "close": 3, "lift": 4, "hold": 5, "carry": 6, "lower": 7, "open": 8,
          "retreat": 9, "wander": 10, "push": 11, "explore": 12, "release": 13, "regrasp": 14, "preroll": 15, "align": 16, "place": 17}
quat2mat, mat2quat, slerp, se3, ik, chain = L.quat2mat, L.mat2quat, L.slerp, L.se3, L.ik, L.chain
arm_pose, grip_val, tcp_pos, joint_state = L.arm_pose, L.grip_val, L.tcp_pos, L.joint_state
BiDriver, grip_ramp = L.BiDriver, L.grip_ramp


# ------------------------------------------------------------------------------------------------------ the fixed wrist
def wrist_quat(pitch_deg, yaw_deg=0.0):
    """wxyz of the EE frame: x (pointing) = (-sin yaw cos pitch, cos yaw cos pitch, -sin pitch), y (fingers) horizontal,
    z = x cross y.  pitch 90 -> top_down [-0.5, 0.5, -0.5, -0.5]; pitch 0, yaw 0 -> front [-0.707, 0, 0, -0.707] (same rotation)."""
    a, b = math.radians(pitch_deg), math.radians(yaw_deg)
    x = np.array([-math.sin(b) * math.cos(a), math.cos(b) * math.cos(a), -math.sin(a)])
    y = np.array([-math.cos(b), -math.sin(b), 0.0])
    R = np.stack([x, y, np.cross(x, y)], axis=1)
    return mat2quat(R)


_WD = os.environ.get("MP_WRIST")                              # "pitch,yaw" (deg) overrides the default
WRIST_PITCH_YAW = tuple(float(v) for v in _WD.split(",")) if _WD else (85.0, 0.0)
WRIST_DEFAULT = wrist_quat(*WRIST_PITCH_YAW)


def lock_frame(q):
    R = quat2mat(np.asarray(q, float))
    return dict(R=R, d=R[:, 0].copy(), f=R[:, 1].copy(), u=R[:, 2].copy())


def link6_for_tcp(P, d, back=0.0):
    """link6 position so that the TCP (0.12 m along the pointing axis d) sits at P, pulled back by `back` along d."""
    return np.asarray(P, float) - (TCP + float(back)) * np.asarray(d, float)


# ------------------------------------------------------------------------------------------------------ scene
FORCE = {"pose": None}
_CLS = {}


def _forced_class(base):
    """move_pillbottle_pad with a fixed bottle model and position and pad position; everything else is RoboTwin's load_actors."""
    if base in _CLS:
        return _CLS[base]
    from envs.utils import create_actor, create_box, rand_pose

    def load_actors(self):
        m, bx, by, px, py = FORCE["pose"]
        rand_pos = rand_pose(xlim=[bx, bx], ylim=[by, by], qpos=[0.5, 0.5, 0.5, 0.5], rotate_rand=False)   # CHANGED: the forced position
        self.pillbottle_id = int(m)                                                                         # CHANGED: the forced model
        self.pillbottle = create_actor(scene=self, pose=rand_pos, modelname=MODEL, convex=True, model_id=self.pillbottle_id)
        self.pillbottle.set_mass(0.05)
        target_rand_pose = rand_pose(xlim=[px, px], ylim=[py, py], qpos=[1, 0, 0, 0], rotate_rand=False)   # CHANGED: the forced position
        half_size = [0.04, 0.04, 0.0005]
        self.pad = create_box(scene=self, pose=target_rand_pose, half_size=half_size, color=(0, 0, 1), name="box", is_static=True)
        self.add_prohibit_area(self.pillbottle, padding=0.05)
        self.add_prohibit_area(self.pad, padding=0.1)

    cls = type(f"{base.__name__}_forced", (base,), {"load_actors": load_actors, "_forced": True})
    _CLS[base] = cls
    return cls


def load_args():
    import copy
    a = copy.deepcopy(L.rt_sim.load_args("wm50_w0", TASK))
    a["camera"]["collect_wrist_camera"] = False
    return a


def make_env():
    return L.rt_sim.make_env(TASK)


def setup(env, args, seed, pose=None):
    """pose = (model_id, bx, by, px, py) forces the scene; None = RoboTwin's own draw (either side, model 1-5)."""
    base = type(env)
    if getattr(base, "_forced", False):
        base = base.__mro__[1]
    if pose is None:
        env.__class__ = base
        FORCE["pose"] = None
    else:
        env.__class__ = _forced_class(base)
        FORCE["pose"] = (int(pose[0]),) + tuple(float(v) for v in pose[1:5])
    L.rt_sim.setup(env, args, int(seed))
    return env


# RoboTwin's own left-arm ranges (move_pillbottle_pad.load_actors, the x < 0 branch); the pad at least 10 cm from the bottle
RANGE_RT = dict(bottle_x=[-0.25, -0.05], bottle_y=[-0.10, 0.10], pad_x=[-0.25, -0.05], pad_y=[-0.20, 0.10], min_dist=0.10)


def draw_pose(rng, R=RANGE_RT, model=1):
    sx = 1.0 if WORK == "left" else -1.0                                       # the right arm's ranges are the mirror image
    bx, by = float(rng.uniform(*R["bottle_x"])), float(rng.uniform(*R["bottle_y"]))
    for _ in range(1000):
        px, py = float(rng.uniform(*R["pad_x"])), float(rng.uniform(*R["pad_y"]))
        if math.hypot(px - bx, py - by) >= R["min_dist"]:
            break
    return (int(model), sx * bx, by, sx * px, py)


# ------------------------------------------------------------------------------------------------------ state
def bottle_state(env):
    p = env.pillbottle.get_pose()
    pos, q = np.asarray(p.p, float), np.asarray(p.q, float)
    up = float(quat2mat(q)[2, 1])                                              # the model's +y axis (the bottle's axis) on world z
    return dict(p=pos, q=q, up=up, top=pos + quat2mat(q)[:, 1] * BOTTLE_H)


def pad_pos(env):
    return np.asarray(env.pad.get_pose().p, float)


def success_parts(env):
    """The three terms of move_pillbottle_pad.check_success, separately."""
    b, t = bottle_state(env)["p"], pad_pos(env)
    return dict(xy=bool(np.all(np.abs(b[:2] - t[:2]) < 0.03)), z=bool(abs(b[2] - (0.741 + env.table_z_bias)) < 0.005),
                open=bool(env.robot.is_left_gripper_open() and env.robot.is_right_gripper_open()),
                dx_cm=float((b[0] - t[0]) * 100), dy_cm=float((b[1] - t[1]) * 100), z_mm=float((b[2] - 0.741 - env.table_z_bias) * 1000))


def contacts(env):
    """Counts of contact pairs from the physics scene: bottle-working arm, bottle-table / pad, arm-table, bottle-other arm."""
    out = dict(bottle_arm=0, bottle_table=0, bottle_pad=0, arm_table=0, bottle_other=0, arm_arm=0)
    w = "fl_" if WORK == "left" else "fr_"
    o = "fr_" if WORK == "left" else "fl_"
    try:
        for c in env.scene.get_contacts():
            names = []
            for b in c.bodies:
                try:
                    names.append(b.entity.get_name())
                except Exception:  # noqa: BLE001
                    names.append(str(getattr(b, "name", "")))
            cls = [("W" if n.startswith(w) else "O" if n.startswith(o) else "bottle" if "pillbottle" in n else "pad" if n == "box" else
                    "table" if "table" in n.lower() else "x") for n in names[:2]]
            s = set(cls)
            if s == {"bottle", "W"}:
                out["bottle_arm"] += 1
            elif s == {"bottle", "table"}:
                out["bottle_table"] += 1
            elif s == {"bottle", "pad"}:
                out["bottle_pad"] += 1
            elif s == {"bottle", "O"}:
                out["bottle_other"] += 1
            elif s == {"W", "O"}:
                out["arm_arm"] += 1
            elif "table" in s and ("W" in s or "O" in s):
                out["arm_table"] += 1
    except Exception:  # noqa: BLE001
        pass
    return out


# ------------------------------------------------------------------------------------------------------ workspace
WS_FILE = os.environ.get("MP_WS", str(HERE / "ws_85.json"))
Z_OVER = TABLE_Z + BOTTLE_H + TIP_LEN + 0.012                 # link6 height at which the fingertips pass 1.2 cm over a standing bottle


class Workspace:
    """Where the working arm's link6 may be commanded with the fixed wrist: a box and, inside it, a ceiling z <= zhi(x, y) - margin.
    zhi = the measured reach map of code/reach_columns.py (per table column the highest link6 height the arm still tracks with the
    fixed wrist; it falls with the distance from the arm's base).  clip() is the one place every commanded target goes through
    (collection, and later the teleop / RL env: the world model's range must not exceed the physics box, user rule 11-26)."""

    def __init__(self, path=None, margin=0.01):
        d = json.load(open(path or WS_FILE))
        self.spec = d
        self.xs, self.ys = np.asarray(d["xs"], float), np.asarray(d["ys"], float)
        z = np.asarray(d["zhi"], float)
        self.z0 = float(d["z0"])
        self.zhi = np.where(z > 0, z, self.z0 - 0.06)
        self.lo, self.hi = np.asarray(d["box"][0], float), np.asarray(d["box"][1], float)
        self.margin = float(margin)
        self.sx = 1.0 if WORK == d.get("arm", "left") else -1.0           # the other arm: the mirror image in x
        # camera-view limit: half-spaces n . p >= d on link6 (both finger tips inside the 128-px picture, make_ws.py); each is
        # enforced by moving the point along the plane's own axis (x for the left / right border, y for top / bottom)
        self.planes = [(np.asarray(v["n"], float), float(v["d"]), int(v["axis"])) for v in d.get("view", {}).get("planes", {}).values()] if self.sx > 0 else []

    def zmax(self, x, y):
        x = self.sx * float(x)
        i = float(np.clip(np.interp(x, self.xs, np.arange(len(self.xs))), 0, len(self.xs) - 1))
        j = float(np.clip(np.interp(y, self.ys, np.arange(len(self.ys))), 0, len(self.ys) - 1))
        i0, j0 = min(int(i), len(self.xs) - 2), min(int(j), len(self.ys) - 2)
        a, b = i - i0, j - j0
        Z = self.zhi
        z = (1 - a) * (1 - b) * Z[j0, i0] + a * (1 - b) * Z[j0, i0 + 1] + (1 - a) * b * Z[j0 + 1, i0] + a * b * Z[j0 + 1, i0 + 1]
        return float(min(self.hi[2], z - self.margin))

    def clip(self, p):
        p = np.asarray(p, float).copy()
        lo, hi = (self.lo, self.hi) if self.sx > 0 else (np.array([-self.hi[0], self.lo[1], self.lo[2]]), np.array([-self.lo[0], self.hi[1], self.hi[2]]))
        p = np.clip(p, lo, hi)
        for _ in range(3):
            p[2] = max(lo[2], min(p[2], self.zmax(p[0], p[1])))
            moved = False
            for n, dd, ax in self.planes:
                s = float(n @ p) - dd
                if s < 0:
                    p[ax] -= s / n[ax]; moved = True
            if not moved:
                break
            p = np.clip(p, lo, hi)
        p[2] = max(lo[2], min(p[2], self.zmax(p[0], p[1])))
        return p

    def in_view(self, p):
        return all(float(n @ np.asarray(p, float)) >= dd - 1e-9 for n, dd, _ in self.planes)


class BoxWS:
    """A plain box (tests / scans before the reach map exists)."""

    def __init__(self, lo, hi):
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.spec = dict(box=[self.lo.tolist(), self.hi.tolist()])

    def zmax(self, x, y):
        return float(self.hi[2])

    def clip(self, p):
        return np.clip(np.asarray(p, float), self.lo, self.hi)


# ------------------------------------------------------------------------------------------------------ recorder
class Recorder:
    """One recorded frame per 10 Hz step: both arms' achieved state, the working arm's 4-d action (and the two-arm 8-d layout of the
    lift pot data), bottle state, contacts, head render (JPEG q95 of rt_sim.head_rgb, no colour conversion -- the recipe of every
    previous collection).  `ws` = Workspace / BoxWS: every commanded link6 target of the working arm is clipped into it."""

    def __init__(self, env, drv, quat, ws):
        import cv2
        self.env, self.drv, self.cv2 = env, drv, cv2
        self.ws = ws
        self.quat = np.asarray(quat, float)
        self.prevq = {s: None for s in ARMS}
        self.S = {k: [] for k in ("ee_left", "ee_right", "act4", "act8", "bottle_p", "bottle_q", "bottle_up", "tcp_bottle", "frame")}
        self.T = {k: [] for k in ("target", "phase", "succ_any", "succ_now", "ik_ok", "guard", "track_mm", "rot_deg", "ms_render",
                                  "c_bottle_arm", "c_bottle_table", "c_bottle_pad", "c_arm_table", "c_bottle_other")}
        self.close_idx = None
        self.marks = {}
        self.pad = pad_pos(env)
        self.observe()

    def observe(self):
        env = self.env
        if L.WD_STEP > 0:
            import faulthandler
            faulthandler.dump_traceback_later(L.WD_STEP, exit=True)
        ee = {}
        for s in ARMS:
            p = arm_pose(env, s)
            p[3:7] = D8.quat_walk(p[3:7], self.prevq[s]); self.prevq[s] = p[3:7].copy()
            ee[s] = np.r_[p, grip_val(env, s)]
        st = bottle_state(env)
        t = time.perf_counter()
        rgb = L.rt_sim.head_rgb(env)
        ms = (time.perf_counter() - t) * 1e3
        ok, buf = self.cv2.imencode(".jpg", rgb)
        assert ok
        self.last_rgb = rgb
        self.S["ee_left"].append(ee["left"]); self.S["ee_right"].append(ee["right"])
        self.S["act4"].append(np.r_[ee[WORK][:3], ee[WORK][7]])
        self.S["act8"].append(np.r_[ee["left"][:3], ee["left"][7], ee["right"][:3], ee["right"][7]])
        self.S["bottle_p"].append(st["p"]); self.S["bottle_q"].append(st["q"]); self.S["bottle_up"].append(st["up"])
        self.S["tcp_bottle"].append(tcp_pos(env, WORK) - st["p"])
        self.S["frame"].append(np.frombuffer(buf.tobytes(), np.uint8))
        return ms

    def cur_p(self):
        return self.S["ee_" + WORK][-1][:3].copy()

    def cur_g(self):
        return float(self.S["ee_" + WORK][-1][7])

    @property
    def n(self):
        return len(self.T["phase"])

    def full(self):
        return self.n >= MAX_STEPS

    def mark(self, name):
        self.marks.setdefault(name, []).append(self.n)

    def step(self, p=None, g=None, phase="hold"):
        """One 10 Hz step of the working arm: p = commanded link6 xyz (None = hold the joints), g = gripper target (None = keep).
        The wrist is always this recorder's fixed quaternion; the other arm is held."""
        drv = self.drv
        g_prev = drv.g[WORK]
        gg = g_prev if g is None else float(np.clip(g, 0.0, 1.0))
        if p is None:
            t = dict(qj=drv.q[WORK], g=gg)
        else:
            t = dict(p=self.ws.clip(p), q=self.quat, g=gg)
        if self.close_idx is None and gg < g_prev - 1e-6:
            self.close_idx = self.n
        info = drv.step({WORK: t})
        ms = self.observe()
        c = contacts(self.env)
        w = info[WORK]
        self.T["target"].append(np.r_[w["target"][:3], w["target"][7]])
        self.T["phase"].append(PHASES[phase]); self.T["succ_any"].append(info["success_any"]); self.T["succ_now"].append(info["success_now"])
        self.T["ik_ok"].append(w["ik_ok"]); self.T["guard"].append(w["guard"])
        self.T["track_mm"].append(w["track_mm"]); self.T["rot_deg"].append(w["rot_deg"])
        self.T["ms_render"].append(ms)
        for k in ("bottle_arm", "bottle_table", "bottle_pad", "arm_table", "bottle_other"):
            self.T["c_" + k].append(c[k])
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
            h.create_dataset("pad_p", data=self.pad)
            h.attrs["meta"] = json.dumps(meta, default=float)
            h.attrs["action_layout"] = (f"act4 = [x y z g] of the {WORK} arm: achieved link6 position (world, m) + commanded gripper (1 open, 0 closed); "
                                        "wrist orientation fixed (attrs quat); act8 = [xL yL zL gL xR yR zR gR], the other arm parked")
            h.attrs["arm"] = WORK
            h.attrs["quat"] = json.dumps([float(x) for x in self.quat])
            h.attrs["ws"] = json.dumps(self.ws.spec)
            h.attrs["marks"] = json.dumps(self.marks)
        os.replace(tmp, path)
        return str(path)


# ------------------------------------------------------------------------------------------------------ moves (speed law)
def hold(rec, n, phase="hold"):
    for _ in range(int(n)):
        if rec.full():
            return
        rec.step(None, None, phase)


def move(rec, goal, phase, rng, v=None, vmax=SC.V_MAX, g=None, g_to=None):
    """Straight-line move of the working arm's link6 to `goal` with the PushT-matched speed law (slowcollect.sample_v / profile).
    g: gripper command held during the move; g_to: the gripper ramps towards g_to at GRIP_STEP per step WHILE moving."""
    p0, p1 = rec.cur_p(), rec.ws.clip(goal)
    gg = rec.drv.g[WORK] if g is None else float(g)
    v = SC.sample_v(rng, vmax) if v is None else float(v)
    total = float(np.linalg.norm(p1 - p0)) / (v / 100.0)
    n = 0
    if total < 1e-9:
        return dict(v=round(v, 3), n=0)
    for c in SC.profile(total):
        if rec.full():
            break
        if g_to is not None:
            gg = gg + float(np.clip(g_to - gg, -L.GRIP_STEP, L.GRIP_STEP))
        rec.step(p0 + (c / total) * (p1 - p0), gg, phase)
        n += 1
    return dict(v=round(v, 3), n=n)


def grip_to(rec, g_to, phase, step=None):
    """Gripper of the working arm to g_to at `step` per step (default GRIP_STEP = 8 frames open -> closed), arm joints held."""
    st = L.GRIP_STEP if step is None else float(step)
    while not rec.full():
        g = rec.drv.g[WORK]
        if abs(g - g_to) < 1e-6:
            return
        rec.step(None, g + float(np.clip(g_to - g, -st, st)), phase)


def preroll(env, drv, quat, start, n=40, g=1.0, via=None, v=0.02):
    """UNRECORDED: the working arm from RoboTwin's home pose (pointing forward) to the fixed wrist; the other arm does not move.
    via=None: position and orientation interpolated to `start` (link6 xyz) over n steps with a cosine profile.
    via=xyz: the wrist is turned on the way to `via` (a high point above the home pose, so the swinging fingers stay above a
    standing bottle), then the arm goes to `start` in a straight line at v m/step with the wrist already fixed.
    The recorded episode starts after this, so every recorded frame has the fixed wrist."""
    p0 = arm_pose(env, WORK)
    first = np.asarray(start if via is None else via, float)
    bad = 0
    for i in range(1, n + 1):
        f = 0.5 - 0.5 * math.cos(math.pi * i / n)
        info = drv.step({WORK: dict(p=p0[:3] + f * (first - p0[:3]), q=slerp(p0[3:7], quat, f), g=g)})
        bad += int(not info[WORK]["ik_ok"])
    if via is not None:
        p1 = np.asarray(start, float)
        m = max(1, int(math.ceil(float(np.linalg.norm(p1 - first)) / v)))
        for i in range(1, m + 1):
            info = drv.step({WORK: dict(p=first + (p1 - first) * i / m, q=quat, g=g)})
            bad += int(not info[WORK]["ik_ok"])
    for _ in range(5):
        info = drv.step({WORK: dict(p=np.asarray(start, float), q=quat, g=g)})
    return dict(ik_fail=bad, track_mm=round(info[WORK]["track_mm"], 2), rot_deg=round(info[WORK]["rot_deg"], 2))


def episode_meta(rec, env, r):
    S = {k: np.asarray(v) for k, v in rec.S.items() if k != "frame"}
    Tt = {k: np.asarray(v) for k, v in rec.T.items()}
    a = S["act4"]
    r["n_steps"] = int(rec.n)
    st = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1) * 100
    mv = st[st >= 0.05]
    r["step_cm"] = dict(p50=round(float(np.median(st)), 3), p90=round(float(np.percentile(st, 90)), 3), max=round(float(st.max()), 3),
                        moving_p50=round(float(np.median(mv)), 3) if len(mv) else None)
    r["success_any"] = bool(Tt["succ_any"].any()) if len(Tt["succ_any"]) else False
    r["success_end"] = bool(env.check_success())
    r["success_parts_end"] = success_parts(env)
    bp = S["bottle_p"]
    r["bottle_p0"] = [round(float(v), 4) for v in bp[0]]; r["bottle_p_end"] = [round(float(v), 4) for v in bp[-1]]
    r["pad_p"] = [round(float(v), 4) for v in rec.pad]
    r["bottle_z_max_cm"] = round(float((bp[:, 2].max() - bp[0, 2]) * 100), 2)
    r["bottle_up_min"] = round(float(S["bottle_up"].min()), 3); r["bottle_up_end"] = round(float(S["bottle_up"][-1]), 3)
    r["bottle_moved_xy_cm"] = round(float(np.linalg.norm(bp[:, :2] - bp[0, :2], axis=1).max() * 100), 2)
    r["fell_off_table"] = bool(bp[-1, 2] < 0.70)
    r["close_step"] = rec.close_idx
    r["marks"] = rec.marks
    if len(Tt["ik_ok"]):
        r["faults"] = dict(ik_nonconv=int((~Tt["ik_ok"].astype(bool)).sum()), guard=int(Tt["guard"].astype(bool).sum()),
                           track_gt10mm=int((Tt["track_mm"] > 10).sum()), rot_gt5deg=int((Tt["rot_deg"] > 5).sum()))
        r["contact_steps"] = {k[2:]: int((Tt[k] > 0).sum()) for k in Tt if k.startswith("c_")}
        r["ms_render_mean"] = round(float(Tt["ms_render"].mean()), 1)
    r["act_range"] = dict(lo=[round(float(v), 4) for v in a[:, :3].min(0)], hi=[round(float(v), 4) for v in a[:, :3].max(0)])
    return r
