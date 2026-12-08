#!/usr/bin/env python
"""Slow-speed RoboTwin adjust_bottle WM data: every data kind of the current WM, re-collected with the per-step EE
speed of the MuJoCo PushT WM data (2026-09-24, user: "这一次我们计划把速度控制在跟mujoco pushT一致。收集的逻辑我希望你单独
写一个script，需要参考robotwin生成正确样本的逻辑，同时还要包含我们nearmiss在内的几次finetune的逻辑").

One script, four kinds (the current WM data = ab_ee8_leftcoke_nm, see outputs/diagnostics/action_step_dist_20260924):
  expert     the RoboTwin expert's recorded left-arm joint path (CuRobo plan of adjust_bottle.play_once: pre-grasp,
             grasp, [close], lift, place x2; robo02 _traj_data/episode<i>.pkl of the 1037 left-arm/coke sources),
             replayed in the SAME seed's scene, re-timed to the slow speed law. Path geometry = RoboTwin's; only time
             changes. Gripper: open for segments 0-1, closed over 8 steps (the data's 0.1256/frame ramp), closed after.
  perturbed  the same replay with replay_perturbed.py's joint-space perturbation (offset / approach / drift, mode
             p = 0.15 / 0.45 / 0.40, |delta| ~ U[0.2, 0.5] rad) -> perturbed_success / perturbed_fail by outcome
  explore    explore_collect.py's four programs (free_rot, hold_rot, push, wander) with its guards (table / view /
             depth / x-max / forearm / |dq| <= 0.3 rad) and its expert-prefix start, every waypoint slowed
  nearmiss   nearmiss.py's stratified near-miss grasps (S1 vertical / S2 diagonal / S3 BC-driven, close-while-moving,
             lift + carry always, 15% regrasp), with the speeds of every move drawn from the slow law

Speed law (MuJoCo PushT s5 WM data, per arm, moving steps: median 0.45 cm, p90 1.52, p99 2.55):
  every move = one path, re-timed with a trapezoid (RAMP steps up and down); the cruise per-step cost is 1 where
  cost = max(|dp| / v, |dtheta| / w). v (cm/step) is drawn per move from a lognormal truncated to [V_MIN, V_MAX]
  (segment median V_MED, sigma V_SIG); a slow move lasts longer, so the step-weighted distribution is lower. w
  (deg/step) likewise, hard cap 6 (PushT has no rotation; the BC teleop rotates 5 deg/step). Calibrated offline on
  200 expert segments (FK + re-timing, no render): moving-step median ~0.48 cm, p90 ~1.06 (curved, rotating expert
  paths); straight moves reach p90 ~1.6.
Actions: the recorded state per frame = ACHIEVED left fl_link6 pose (sign-walked wxyz) + commanded gripper, 10 Hz
(25 physics substeps of 1/250 s per step) = the ee8 WM action space (ee8_driver.state_ee8).

    P=/home/yiru/Downloads/yes/envs/robotwin_sim/bin/python
    $P slowcollect.py plan --stage smoke|main [--n ...]     # jobs_<stage>.json
    $P slowcollect.py worker --stage main --wid 0           # claims jobs until none is left (resumable)
Output (SLOW_OUT): episodes/<key>.h5 (frames_jpg = cv2 JPEG q95 of the RGB render, ee8, fp, actor, target, phase,
flags), episodes_<stage>.jsonl, claims_<stage>.json, seeds.jsonl.
"""
from __future__ import annotations

import argparse
import fcntl
import glob
import json
import math
import os
import pickle
import sys
import time
import traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
EVAL17 = Path(os.environ.get("SLOW_EVAL17", str(HERE)))
NMCODE = Path(os.environ.get("SLOW_NMCODE", str(HERE)))
OUT = Path(os.environ.get("SLOW_OUT", str(HERE.parent)))
SRC = Path(os.environ.get("SLOW_SRC", str(HERE.parent / "expert_src")))      # robo02 RoboTwin tree subset
NORM_JSON = Path(os.environ.get("SLOW_NORM", str(HERE / "ee8_normalizer.json")))
BC_RUN = os.environ.get("SLOW_BC_RUN", str(HERE.parents[1]) + "/outputs/robotwinckpt/teleop25/2026-09-21_02-49-36_42")
BC_STATE = os.environ.get("SLOW_BC_STATE", "state_1000")                  # the RL base BC (teleop25 state_1000)
for p in (EVAL17, NMCODE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

# ------------------------------------------------------------------------------------------------------ speed law
V_MED, V_SIG, V_MIN, V_MAX = 1.8, 1.05, 0.12, 2.5      # cm / step, segment-sampled (calibrated offline on expert paths)
W_MED, W_SIG, W_MIN, W_MAX = 3.8, 0.58, 0.4, 6.0       # deg / step, segment-sampled
RAMP = 2                                               # steps of ease-in / ease-out per move
EXPLORE_BUDGET = 200                                   # explore_collect MAX_WP 80 (8 s) x the ~2.5x slow-down
JUMP = 0.12                                            # rad per step between IK waypoints (explore: 0.3 at 25 mm steps)
GRIP_STEP = 0.125                                      # 8 frames open -> closed (data: 0.1256 / frame)
MAX_STEPS = 420
WD_STEP = float(os.environ.get("SLOW_STEP_TIMEOUT", "60"))   # s per recorded step before the worker exits
SEED_BASE_NM = 80_000_000                              # new near-miss scenes (70M.. used by nearmiss_20260919)
PHASES = {"approach": 1, "bc": 2, "transition": 3, "close": 4, "lift": 5, "carry": 6, "open": 7, "re_approach": 8,
          "re_close": 9, "re_lift": 10, "re_carry": 11, "hold": 12, "pregrasp": 13, "grasp": 14, "place": 15,
          "explore": 16, "sweep": 17, "start": 18}
# explore_collect.py (robo02 RoboTwin/scripts, copy in ../ref) constants, verbatim
TABLE_Z = 0.74
TIP_LEN = 0.08457 + 0.071
PAD_LEN = 0.13
X_MAX = 0.18
MIN_DEPTH = 0.35
Z_CLEAR = 0.02
Z_CLEAR_FREE_ROT = 0.10
Z_CLEAR_HOLD = 0.12
FINGER_HALF = 0.05
K_CAM = np.array([[217.28, 0.0, 160.0], [0.0, 217.28, 90.0], [0.0, 0.0, 1.0]])
E_CAM = np.array([[1.0, 0.0, 0.0, -0.032], [0.0, 0.8, -0.6, -0.45], [0.0, 0.6, 0.8, 1.35], [0.0, 0.0, 0.0, 1.0]])
IMG_HW = (180, 320)
# replay_perturbed.py constants, verbatim
P_MODES, P_MODE_P, P_MAG_LO, P_MAG_HI, SIM_HZ = ("offset", "approach", "drift"), (0.15, 0.45, 0.40), 0.20, 0.50, 250.0


def sample_trunc_lognormal(rng, med, sig, lo, hi):
    for _ in range(100):
        x = float(med * math.exp(sig * rng.normal()))
        if lo <= x <= hi:
            return x
    return float(np.clip(med, lo, hi))


def sample_v(rng, vmax=V_MAX):
    return sample_trunc_lognormal(rng, V_MED, V_SIG, V_MIN, min(V_MAX, vmax))


def sample_w(rng, wmax=W_MAX):
    return sample_trunc_lognormal(rng, W_MED, W_SIG, W_MIN, min(W_MAX, wmax))


# ------------------------------------------------------------------------------------------------------ utils
def _lock(path: Path):
    f = open(str(path) + ".lock", "a+")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def append_jsonl(path: Path, rec: dict):
    lk = _lock(path)
    try:
        with open(path, "a") as f:
            f.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")
    finally:
        fcntl.flock(lk, fcntl.LOCK_UN); lk.close()


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    out = []
    for l in open(path):
        l = l.strip()
        if l:
            try:
                out.append(json.loads(l))
            except json.JSONDecodeError:
                pass
    return out


def pid_alive(pid: int) -> bool:
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def rot_angle(Ra, Rb):
    c = (np.trace(Ra.T @ Rb) - 1.0) / 2.0
    return float(math.acos(float(np.clip(c, -1.0, 1.0))))


# ------------------------------------------------------------------------------------------------------ re-timing
def profile(total):
    """Cumulative per-step cost targets of a trapezoid move whose cruise step costs 1 (= v or w) and whose first /
    last RAMP steps ease in / out; the last target equals `total` exactly."""
    if total <= 1e-9:
        return np.zeros(0)
    up = np.arange(1, RAMP + 1) / (RAMP + 1)
    rc = float(up.sum())
    if total >= 2 * rc:
        n_c = int(math.ceil(total - 2 * rc))
        incs = np.r_[up, np.full(n_c, (total - 2 * rc) / n_c) if n_c else np.zeros(0), up[::-1]]
    else:                                            # short move: triangle, peak step < cruise
        n = max(1, int(math.ceil(2 * math.sqrt(total * (RAMP + 1)))))
        w = np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)).astype(float)
        incs = w / w.sum() * total
    c = np.cumsum(incs)
    c[-1] = total
    return c


def retime(P, Rs, v_cm, w_deg):
    """Fractional indices into a dense path (P (M,3) m, Rs (M,3,3)) for one slow move at v (cm/step) / w (deg/step)."""
    dp = np.linalg.norm(np.diff(P, axis=0), axis=1)
    dth = np.array([rot_angle(Rs[i], Rs[i + 1]) for i in range(len(Rs) - 1)])
    cost = np.maximum(dp / (v_cm / 100.0), dth / math.radians(w_deg))
    C = np.r_[0.0, np.cumsum(cost)]
    tg = profile(float(C[-1]))
    return np.interp(tg, C, np.arange(len(P), dtype=float))


def interp_rows(X, f):
    i0 = np.clip(np.floor(f).astype(int), 0, len(X) - 1)
    i1 = np.clip(i0 + 1, 0, len(X) - 1)
    a = (f - i0)[:, None]
    return X[i0] * (1 - a) + X[i1] * a


# ------------------------------------------------------------------------------------------------------ driver
def make_driver_cls(D):
    class JointEE8Driver(D.EE8Driver):
        """EE8Driver plus step_joint(): the same 25-substep interpolation of the drive target, from a joint goal
        (the expert / explore paths are joint paths). Both entry points share q_cmd / g_cmd."""

        def step_joint(self, q_goal, g_goal):
            env, r = self.env, self.env.robot
            q_goal = np.asarray(q_goal, np.float64).reshape(6)
            g_goal = float(np.clip(g_goal, 0.0, 1.0))
            d_raw = q_goal - self.q_cmd
            guard_hit = bool(np.any(np.abs(d_raw) > self.guard))
            q_goal = self.q_cmd + np.clip(d_raw, -self.guard, self.guard)
            dq = q_goal - self.q_cmd
            vel = dq / D.STEP_DT
            any_succ = False
            t1 = time.perf_counter()
            for i in range(1, D.SUB + 1):
                r.set_arm_joints(self.q_cmd + dq * i / D.SUB, vel, "left")
                r.set_gripper(self.g_cmd + (g_goal - self.g_cmd) * i / D.SUB, "left")
                env.scene.step()
                if env.check_success():
                    any_succ = True
            t2 = time.perf_counter()
            self.q_cmd, self.g_cmd = q_goal, g_goal
            self.n_steps += 1
            T = D.arm().fk_world(q_goal)
            tgt7 = np.r_[T[:3, 3], D.mat_to_quat_wxyz(T[:3, :3])]
            ach = np.asarray(env.get_arm_pose("left"), np.float64)
            return {"ik_converged": True, "guard_hit": guard_hit, "success_any_substep": any_succ,
                    "track_err_mm": float(np.linalg.norm(ach[:3] - tgt7[:3]) * 1000.0),
                    "rot_err_deg": float(D.rot_angle_deg(D.pose7_to_mat(ach)[:3, :3], T[:3, :3])),
                    "target": np.r_[tgt7, g_goal], "ms_phys": (t2 - t1) * 1000.0}

    return JointEE8Driver


# ------------------------------------------------------------------------------------------------------ recorder
class Recorder:
    """Per step: command (EE target through IK, or joint target), 25 substeps, then observe the achieved ee8 state +
    head render. nearmiss.Recorder with a joint-target entry point and the WM-normaliser clip on EE targets."""

    def __init__(self, env, drv, D, rt_sim, cv2, lo, hi):
        self.env, self.drv, self.D, self.rt, self.cv2 = env, drv, D, rt_sim, cv2
        self.prev = None
        self.lo, self.hi = lo, hi
        self.S = {k: [] for k in ("ee8", "fp", "actor_p", "actor_q", "frame")}
        self.T = {k: [] for k in ("target", "phase", "track_mm", "rot_deg", "ik_ok", "guard", "succ_any", "ms_render")}
        self.last_rgb = None
        self.observe(first=True)

    def observe(self, first=False):
        env = self.env
        if WD_STEP > 0:                                  # per-step watchdog: a hung sapien readback exits the worker
            import faulthandler
            faulthandler.dump_traceback_later(WD_STEP, exit=True)
        s = self.D.state_ee8(env, None if first else self.prev)
        self.prev = s[3:7].copy()
        b = env.bottle.get_pose()
        t = time.perf_counter()
        rgb = self.rt.head_rgb(env)
        ms = (time.perf_counter() - t) * 1000
        ok, buf = self.cv2.imencode(".jpg", rgb)        # = the WM frame recipe step 1 (q95, no cvtColor)
        assert ok
        self.last_rgb = rgb
        self.S["ee8"].append(s); self.S["fp"].append(np.asarray(env.bottle.get_functional_point(0), float)[:3])
        self.S["actor_p"].append(np.asarray(b.p, float)); self.S["actor_q"].append(np.asarray(b.q, float))
        self.S["frame"].append(np.frombuffer(buf.tobytes(), np.uint8))
        return s, ms

    def _log(self, info, phase, ms_r):
        self.T["target"].append(info["target"]); self.T["phase"].append(PHASES[phase])
        self.T["track_mm"].append(info["track_err_mm"]); self.T["rot_deg"].append(info["rot_err_deg"])
        self.T["ik_ok"].append(info["ik_converged"]); self.T["guard"].append(info["guard_hit"])
        self.T["succ_any"].append(info["success_any_substep"]); self.T["ms_render"].append(ms_r)

    def step(self, target, phase):                  # EE target (8,), nearmiss-compatible signature
        target = np.asarray(target, float).copy()
        target[:3] = np.clip(target[:3], self.lo, self.hi)
        info = self.drv.step(target)
        s, ms_r = self.observe()
        self._log(info, phase, ms_r)
        return s

    def step_q(self, q, g, phase):
        info = self.drv.step_joint(q, g)
        s, ms_r = self.observe()
        self._log(info, phase, ms_r)
        return s

    @property
    def n(self):
        return len(self.T["phase"])

    def cur(self):
        return self.S["ee8"][-1]

    def full(self):
        return self.n >= MAX_STEPS


# ------------------------------------------------------------------------------------------------------ moves
def hold(rec, n, phase="hold", g=None):
    q = rec.drv.q_cmd.copy(); g = rec.drv.g_cmd if g is None else g
    for _ in range(int(n)):
        if rec.full():
            return
        rec.step_q(q, g, phase)


def close_ramp(rec, phase="close", g_to=0.0, q=None):
    """Gripper to g_to at the data's rate (GRIP_STEP per step), arm held."""
    q = rec.drv.q_cmd.copy() if q is None else q
    g = rec.drv.g_cmd
    while abs(g - g_to) > 1e-6 and not rec.full():
        g = g + float(np.clip(g_to - g, -GRIP_STEP, GRIP_STEP))
        rec.step_q(q, g, phase)


def joint_move(rec, Q, g, phase, rng, D, vmax=V_MAX):
    """Slow replay of a dense joint path Q (M,6): FK -> re-time at a sampled (v, w) -> one joint target per step."""
    Q = np.asarray(Q, np.float64)
    if len(Q) < 2:
        return dict(v=None, w=None, n=0)
    sub = Q[::2] if len(Q) > 4 else Q
    if not np.allclose(sub[-1], Q[-1]):
        sub = np.vstack([sub, Q[-1:]])
    Ts = [D.arm().fk_world(q) for q in sub]
    P = np.stack([T[:3, 3] for T in Ts]); Rs = np.stack([T[:3, :3] for T in Ts])
    v, w = sample_v(rng, vmax), sample_w(rng)
    f = retime(P, Rs, v, w)
    for q in interp_rows(sub, f):
        if rec.full():
            break
        rec.step_q(q, g, phase)
    return dict(v=round(v, 3), w=round(w, 2), n=int(len(f)))


def ee_move(rec, pos1, quat1, g, phase, rng, NMX, v=None, w=None, rot_done=1.0, arc=0.0, vmax=V_MAX):
    """nearmiss.move_to's path (quadratic Bezier with an arc in z + slerp finished at rot_done), slow-re-timed."""
    s0 = rec.cur(); p0 = s0[:3].copy(); q0 = s0[3:7].copy()
    quat1 = np.asarray(quat1, float)
    if float(np.dot(q0, quat1)) < 0:
        quat1 = -quat1
    ctrl = (p0 + pos1) / 2 + np.array([0, 0, arc])
    S = np.linspace(0, 1, 121)
    P = np.stack([(1 - s) ** 2 * p0 + 2 * (1 - s) * s * ctrl + s ** 2 * pos1 for s in S])
    Qs = np.stack([NMX.slerp_wxyz(q0, quat1, s / rot_done if rot_done > 0 else 1.0) for s in S])
    Rs = np.stack([NMX.wxyz_to_rot(q) for q in Qs])
    v = sample_v(rng, vmax) if v is None else v
    w = sample_w(rng) if w is None else w
    f = retime(P, Rs, v, w)
    for fi in f:
        if rec.full():
            break
        s = float(np.interp(fi, np.arange(len(S)), S))
        p = (1 - s) ** 2 * p0 + 2 * (1 - s) * s * ctrl + s ** 2 * pos1
        rec.step(np.r_[p, NMX.slerp_wxyz(q0, quat1, s / rot_done if rot_done > 0 else 1.0), g], phase)
    return dict(v=round(v, 3), w=round(w, 2), n=int(len(f)))


# ------------------------------------------------------------------------------------------------------ expert source
def load_sources():
    s = json.load(open(SRC / "data/wm50_x/adjust_bottle/aloha_agilex_explore/sources.json"))
    return s                                          # [{dir, src, seed}], 1037 left-arm / coke expert episodes


def load_path(src):
    t = pickle.load(open(SRC / src["dir"] / "_traj_data" / f"episode{src['src']}.pkl", "rb"))
    segs = [np.asarray(x["position"], np.float64) for x in t["left_joint_path"]]
    assert len(segs) == 5 and all(x["status"] == "Success" for x in t["left_joint_path"]), "unexpected expert path"
    return segs


def smoothstep(n):
    x = np.linspace(0.0, 1.0, n, dtype=np.float64)
    return 3 * x ** 2 - 2 * x ** 3


def perturb_segs(segs, rng, mode, mag):
    """replay_perturbed.perturb_path on the left arm, verbatim profile (over the 250 Hz samples of the ORIGINAL plan)."""
    lens = [len(s) for s in segs]
    T = int(sum(lens))
    u = rng.normal(size=6); u /= np.linalg.norm(u)
    delta = mag * u
    n0, n1, n2 = lens[0], lens[1], lens[2]
    if mode == "offset":
        prof = np.ones(T); prof[:n0] = smoothstep(n0); off = prof[:, None] * delta[None, :]
    elif mode == "approach":
        prof = np.zeros(T); prof[:n0] = smoothstep(n0); prof[n0:n0 + n1] = 1.0
        prof[n0 + n1:n0 + n1 + n2] = 1.0 - smoothstep(n2); off = prof[:, None] * delta[None, :]
    else:
        t = np.arange(T) / SIM_HZ
        off = np.zeros((T, 6))
        for j in range(6):
            for _ in range(2):
                per = rng.uniform(1.0, 3.0); ph = rng.uniform(0, 2 * np.pi)
                off[:, j] += rng.normal() * np.sin(2 * np.pi * t / per + ph)
        off *= mag / (np.abs(off).max() + 1e-9)
        ramp = smoothstep(min(T, int(0.5 * SIM_HZ)))
        off[:len(ramp)] *= ramp[:, None]
    out, i = [], 0
    for s in segs:
        out.append(s + off[i:i + len(s)]); i += len(s)
    return out


def run_expert_path(rec, segs, rng, D):
    info = {}
    hold(rec, rng.integers(0, 3), "start", g=1.0)
    info["s0"] = joint_move(rec, segs[0], 1.0, "pregrasp", rng, D)
    info["s1"] = joint_move(rec, segs[1], 1.0, "grasp", rng, D)
    close_ramp(rec, "close")
    rec.close_idx = rec.n                            # state index right after the gripper reached closed
    hold(rec, rng.integers(0, 3), "close")
    info["s2"] = joint_move(rec, segs[2], 0.0, "lift", rng, D)
    info["s3"] = joint_move(rec, segs[3], 0.0, "place", rng, D)
    info["s4"] = joint_move(rec, segs[4], 0.0, "place", rng, D)
    hold(rec, rng.integers(3, 9), "hold")
    return info


# ------------------------------------------------------------------------------------------------------ explore
class Guards:
    """explore_collect.py pose_check / forearm_min_z, verbatim logic (module-level there)."""

    def __init__(self, D):
        from arx5_kinematics import HeadCamera, axis_angle_to_mat, se3
        self.A, self.cam, self.aam, self.se3 = D.arm(), HeadCamera(K_CAM, E_CAM, IMG_HW), axis_angle_to_mat, se3
        box = {"fl_link4": (np.array([-0.018, -0.030, -0.086]), np.array([0.098, 0.032, 0.018])),
               "fl_link5": (np.array([-0.030, -0.030, 0.041]), np.array([0.041, 0.030, 0.120]))}
        self.corners = {ln: np.array([[x, y, z] for x in (mn[0], mx[0]) for y in (mn[1], mx[1]) for z in (mn[2], mx[2])])
                        for ln, (mn, mx) in box.items()}

    def pose_check(self, T, z_clear=Z_CLEAR, margin_px=8):
        p = T[:3, 3]; tip = T[:3, 3] + T[:3, 0] * TIP_LEN
        pads = np.stack([tip + T[:3, 1] * FINGER_HALF, tip - T[:3, 1] * FINGER_HALF])
        pts = np.vstack([p[None], tip[None], pads])
        if pts[:, 2].min() < TABLE_Z + z_clear:
            return "table"
        if p[0] > X_MAX or pts[1:, 0].max() > X_MAX + 0.05:
            return "xmax"
        uv, depth = self.cam.project(pts)
        if (depth < MIN_DEPTH).any():
            return "depth"
        inside = ((uv[:, 0] >= margin_px).all() and (uv[:, 0] < IMG_HW[1] - margin_px).all()
                  and (uv[:, 1] >= margin_px).all() and (uv[:, 1] < IMG_HW[0] - margin_px).all())
        return "" if inside else "view"

    def forearm_min_z(self, q):
        A = self.A
        T, k, zmin = A.base_in_world(), 0, np.inf
        for jt in A.chain:
            T = T @ jt.origin
            if jt.type in ("revolute", "continuous"):
                T = T @ self.se3(self.aam(jt.axis, float(q[k])), np.zeros(3)); k += 1
            elif jt.type == "prismatic":
                T = T @ self.se3(np.eye(3), jt.axis * float(q[k])); k += 1
            if jt.child in self.corners:
                zmin = min(zmin, ((T[:3, :3] @ self.corners[jt.child].T).T + T[:3, 3])[:, 2].min())
        return zmin


class SlowWalker:
    """explore_collect.Walker, executed LIVE (one joint target per 10 Hz step through the recorder) and with the slow
    trapezoid instead of constant 25 mm / 7 deg caps. IK failures / joint jumps retry as two half steps (<= 4 sub)."""

    def __init__(self, rec, G, D, g, z_clear=Z_CLEAR, budget=MAX_STEPS):
        self.rec, self.G, self.D, self.g = rec, G, D, g
        self.q = rec.drv.q_cmd.copy(); self.T = D.arm().fk_world(self.q)
        self.z_clear, self.rejects, self.n_wp = z_clear, {}, 0
        self.budget = budget

    def _reject(self, why):
        self.rejects[why] = self.rejects.get(why, 0) + 1
        return False

    def _try(self, T_next, phase, depth=0):
        if self.rec.full() or self.n_wp >= self.budget:
            return self._reject("budget")
        why = self.G.pose_check(T_next, self.z_clear)
        if why:
            return self._reject(why)
        q_new, ok, _ = self.D.ik(self.q, T_next)
        if ok and np.abs(q_new - self.q).max() <= JUMP:
            if self.G.forearm_min_z(q_new) < TABLE_Z + self.z_clear:
                return self._reject("forearm")
            self.q, self.T = q_new, self.D.arm().fk_world(q_new)
            self.rec.step_q(self.q, self.g, phase); self.n_wp += 1
            return True
        if depth < 2:
            dp = T_next[:3, 3] - self.T[:3, 3]
            dR = self.D.log_so3(T_next[:3, :3] @ self.T[:3, :3].T); nr = np.linalg.norm(dR)
            R_mid = (self.G.aam(dR / nr, 0.5 * nr) @ self.T[:3, :3]) if nr > 1e-9 else self.T[:3, :3]
            if self._try(self.G.se3(R_mid, self.T[:3, 3] + 0.5 * dp), phase, depth + 1) and self._try(T_next, phase, depth + 1):
                return True
            return False
        return self._reject("ik" if not ok else "jump")

    def hold(self, n, phase="hold"):
        for _ in range(int(n)):
            if self.rec.full():
                return
            self.rec.step_q(self.q, self.g, phase); self.n_wp += 1

    def move_to(self, T_goal, rng, phase="explore", v=None, w=None, vmax=V_MAX):
        """Straight SE(3) interpolation to T_goal, slow-re-timed."""
        T0 = self.T.copy()
        dp = T_goal[:3, 3] - T0[:3, 3]
        dR = self.D.log_so3(T_goal[:3, :3] @ T0[:3, :3].T); nr = float(np.linalg.norm(dR))
        v = sample_v(rng, vmax) if v is None else v
        w = sample_w(rng) if w is None else w
        total = max(np.linalg.norm(dp) / (v / 100.0), nr / math.radians(w))
        for c in profile(total):
            s = c / total
            R = (self.G.aam(dR / nr, s * nr) @ T0[:3, :3]) if nr > 1e-9 else T0[:3, :3]
            if not self._try(self.G.se3(R, T0[:3, 3] + s * dp), phase):
                return False
        return True

    def rotate(self, axis, angle_deg, rng, phase="explore"):
        T0 = self.T.copy(); w = sample_w(rng)
        total = abs(angle_deg) / w
        for c in profile(total):
            R = self.G.aam(axis, math.radians(angle_deg) * c / total) @ T0[:3, :3]
            if not self._try(self.G.se3(R, T0[:3, 3].copy()), phase):
                return False
        return True


def rand_axis(rng):
    a = rng.normal(size=3)
    return a / np.linalg.norm(a)


def explore_random_rotations(rec, G, D, rng, g, lift, z_clear):
    w = SlowWalker(rec, G, D, g, z_clear=Z_CLEAR, budget=EXPLORE_BUDGET)
    w.move_to(G.se3(w.T[:3, :3], w.T[:3, 3] + np.array([0, 0, lift])), rng)
    w.z_clear = z_clear
    w.hold(rng.integers(2, 4))
    n_moves, done = int(rng.integers(4, 9)), 0
    for _ in range(n_moves * 3):
        if done >= n_moves or rec.full():
            break
        if w.rotate(rand_axis(rng), float(rng.uniform(30, 120)), rng):
            done += 1
            w.hold(rng.integers(2, 5))
    return {"n_moves": done, "rejects": w.rejects}


def run_explore(rec, env, segs, mode, rng, G, D):
    if mode == "free_rot":
        joint_move(rec, segs[0], 1.0, "pregrasp", rng, D)
        return explore_random_rotations(rec, G, D, rng, 1.0, 0.10, Z_CLEAR_FREE_ROT)
    if mode == "hold_rot":
        joint_move(rec, segs[0], 1.0, "pregrasp", rng, D); joint_move(rec, segs[1], 1.0, "grasp", rng, D)
        close_ramp(rec); rec.close_idx = rec.n
        joint_move(rec, segs[2], 0.0, "lift", rng, D)
        return explore_random_rotations(rec, G, D, rng, 0.0, 0.05, Z_CLEAR_HOLD)
    if mode == "push":
        closed = bool(rng.random() < 0.5)
        n0 = int(len(segs[0]) * float(rng.uniform(0.4, 1.0)))
        if closed:
            close_ramp(rec, "start")
        joint_move(rec, segs[0][:n0], 0.0 if closed else 1.0, "pregrasp", rng, D)
        R_down = D.arm().fk_world(segs[1][-1])[:3, :3]
        info = {"gripper_closed": closed, "sweeps": 0, "rejects": {}}
        g = 0.0 if closed else 1.0
        n_sw0 = rec.n
        for _ in range(int(rng.integers(1, 4))):
            budget = EXPLORE_BUDGET - (rec.n - n_sw0)
            if budget < 40 or rec.n > MAX_STEPS - 40:
                break
            c = np.asarray(env.bottle.get_functional_point(0), float)[:3]
            z = TABLE_Z + TIP_LEN + float(rng.uniform(0.02, 0.05))
            pre = post = None
            q_now = rec.drv.q_cmd.copy()
            for _ in range(40):
                a = rng.uniform(0, 2 * math.pi); d = np.array([math.cos(a), math.sin(a), 0.0])
                L = float(rng.uniform(0.10, 0.16)); over = float(rng.uniform(0.03, 0.10)); h = float(rng.uniform(0.06, 0.10))
                pre_ = np.array([c[0] - L * d[0], c[1] - L * d[1], z]); post_ = np.array([c[0] + over * d[0], c[1] + over * d[1], z])
                cands = [G.se3(R_down, pre_ + np.array([0, 0, h])), G.se3(R_down, pre_), G.se3(R_down, post_)]
                if all(G.pose_check(T) == "" for T in cands) and all(D.ik(q_now, T)[1] for T in cands):
                    pre, post = pre_, post_
                    break
            if pre is None:
                info["rejects"]["nodir"] = info["rejects"].get("nodir", 0) + 1
                continue
            w = SlowWalker(rec, G, D, g, budget=budget)
            ok = w.move_to(G.se3(R_down, pre + np.array([0, 0, h])), rng) and w.move_to(G.se3(R_down, pre), rng)
            if ok:
                w.hold(rng.integers(1, 3))
                w.move_to(G.se3(R_down, post), rng, phase="sweep", vmax=1.5)      # into / through the bottle
                w.hold(rng.integers(1, 3))
                w.move_to(G.se3(R_down, w.T[:3, 3] + np.array([0, 0, 0.08])), rng)
                info["sweeps"] += 1
            for k_, v_ in w.rejects.items():
                info["rejects"][k_] = info["rejects"].get(k_, 0) + v_
        return info
    # wander
    holding = bool(rng.random() < 0.5)
    joint_move(rec, segs[0], 1.0, "pregrasp", rng, D)
    if holding:
        joint_move(rec, segs[1], 1.0, "grasp", rng, D); close_ramp(rec); rec.close_idx = rec.n
        joint_move(rec, segs[2], 0.0, "lift", rng, D)
    g = 0.0 if holding else 1.0
    w = SlowWalker(rec, G, D, g, z_clear=Z_CLEAR, budget=EXPLORE_BUDGET)
    w.move_to(G.se3(w.T[:3, :3], w.T[:3, 3] + np.array([0, 0, 0.06])), rng)
    w.z_clear = Z_CLEAR_HOLD if holding else Z_CLEAR_FREE_ROT
    lo = np.array([-0.32, -0.28, TABLE_Z + (0.28 if holding else 0.24)]); hi = np.array([0.10, 0.02, TABLE_Z + 0.36])
    n_wp, reached = int(rng.integers(5, 9)), 0
    for _ in range(n_wp * 3):
        if reached >= n_wp or rec.full():
            break
        p = rng.uniform(lo, hi)
        R = G.aam(rand_axis(rng), math.radians(rng.uniform(0, 60))) @ w.T[:3, :3]
        if w.move_to(G.se3(R, p), rng):
            reached += 1
            w.hold(rng.integers(2, 5))
    return {"holding": holding, "waypoints": reached, "rejects": w.rejects}


# ------------------------------------------------------------------------------------------------------ near-miss
def run_bc_until_near_slow(rec, pol, B, R, fp, NMX, rng, max_steps=160):
    """nearmiss.run_bc_until_near with each BC target clamped to one slow step (v, w drawn once) from the current
    commanded pose, so the BC-driven approach obeys the same speed law."""
    v, w = sample_v(rng), sample_w(rng)
    k = 0
    while rec.n < max_steps:
        img = R.preprocess_uint8(rec.last_rgb)
        x = R.to_tensor(img, pol.bc_info["device"])
        a = B.act(pol, x, B.normalize(pol, rec.cur()).astype(np.float32))
        for j in range(4):
            raw = B.denormalize(pol, np.clip(a[j], -1, 1))
            if raw[7] < 0.9:
                return "bc_grip", dict(v=v, w=w)
            cur = rec.cur()
            ramp = min(1.0, (k + 1) / (RAMP + 1)); k += 1
            d = raw[:3] - cur[:3]; nd = float(np.linalg.norm(d)); cap = v / 100.0 * ramp
            p = cur[:3] + (d * cap / nd if nd > cap else d)
            q0 = cur[3:7]; q1 = raw[3:7] / np.linalg.norm(raw[3:7])
            ang = math.degrees(2 * math.acos(min(1.0, abs(float(np.dot(q0, q1))))))
            q = NMX.slerp_wxyz(q0, q1 if np.dot(q0, q1) >= 0 else -q1, min(1.0, w * ramp / max(ang, 1e-6)))
            rec.step(np.r_[p, q, 1.0], "bc")
            s = rec.cur(); Rm = NMX.wxyz_to_rot(s[3:7]); tcp = s[:3] + NMX.D_TCP * Rm[:, 0]
            if np.linalg.norm(tcp[:2] - fp[:2]) < 0.06 and tcp[2] - fp[2] < 0.08:
                return "near", dict(v=v, w=w)
    return "max_steps", dict(v=v, w=w)


def run_nearmiss(rec, env, p, rng, NMX, get_bc):
    fp0 = rec.S["fp"][0].copy(); act0 = rec.S["actor_p"][0].copy()
    pos_g, q_g = NMX.grasp_pose(fp0, (fp0 - act0)[:2], p)
    st = p["style"]; info = {"style": st}
    hold(rec, rng.integers(0, 3), "start", g=1.0)
    if st == "S1":
        info["m1"] = ee_move(rec, pos_g + np.array([0, 0, p["h_pre"]]), q_g, 1.0, "approach", rng, NMX)
        info["m2"] = ee_move(rec, pos_g, q_g, 1.0, "approach", rng, NMX, vmax=1.5)
    elif st == "S2":
        info["m1"] = ee_move(rec, pos_g, q_g, 1.0, "approach", rng, NMX, rot_done=p["rot_done"], arc=p["h_arc"])
    else:
        pol, B, R = get_bc()
        import torch
        torch.manual_seed(int(rng.integers(0, 2 ** 31 - 1)))
        info["bc_switch"], info["bc_speed"] = run_bc_until_near_slow(rec, pol, B, R, fp0, NMX, rng)
        info["m1"] = ee_move(rec, pos_g, q_g, 1.0, "transition", rng, NMX)
    info["approach_steps"] = rec.n
    # close, optionally while still moving (nearmiss: <= 1.3 cm/step, here also <= the approach's own v)
    mv = np.zeros(3)
    if p["close_move"] > 0:
        if p["close_dir_mode"] == "approach" and rec.n >= 2:
            d = rec.S["ee8"][-1][:3] - rec.S["ee8"][-2][:3]; d[2] = 0.0
            d = d / np.linalg.norm(d) if np.linalg.norm(d) > 1e-6 else np.array([math.cos(p["close_dir"]), math.sin(p["close_dir"]), 0])
        else:
            d = np.array([math.cos(p["close_dir"]), math.sin(p["close_dir"]), 0.0])
        mv = d * p["close_move"]
    s0 = rec.cur(); pp = s0[:3].copy(); qq = s0[3:7].copy()
    for i in range(p["n_close"]):
        if rec.full():
            break
        pp = pp + mv
        rec.step(np.r_[pp, qq, 1.0 - (i + 1) / p["n_close"]], "close")
    rec.close_idx = rec.n
    # lift + carry (nearmiss.lift_and_carry path), slow
    def lift_carry(phases):
        s = rec.cur(); q = s[3:7].copy(); g = float(s[7])
        ee_move(rec, s[:3] + np.array([0, 0, p["lift"]]), q, g, phases[0], rng, NMX)
        fpc = rec.S["fp"][rec.close_idx]
        dd = NMX.GOAL_FP - np.asarray(fpc); dd[2] = max(0.0, NMX.GOAL_FP[2] - (fpc[2] + p["lift"]))
        ee_move(rec, rec.cur()[:3] + dd, q, g, phases[1], rng, NMX)
    lift_carry(("lift", "carry"))
    rec.open_idx = rec.n
    if p["regrasp"] and rec.n < MAX_STEPS - 80:
        s = rec.cur()
        close_ramp(rec, "open", g_to=1.0)
        fp1 = np.asarray(env.bottle.get_functional_point(0), float)[:3]
        ap1 = np.asarray(env.bottle.get_pose().p, float)
        pos2, q2 = NMX.grasp_pose(fp1, (fp1 - ap1)[:2], dict(p["re"]))
        ee_move(rec, pos2 + np.array([0, 0, 0.08]), q2, 1.0, "re_approach", rng, NMX)
        ee_move(rec, pos2, q2, 1.0, "re_approach", rng, NMX, vmax=1.5)
        rec.re_idx = rec.n
        close_ramp(rec, "re_close")
        rec.close_idx2 = rec.n
        s = rec.cur(); q = s[3:7].copy()
        ee_move(rec, s[:3] + np.array([0, 0, p["lift"]]), q, 0.0, "re_lift", rng, NMX)
        info["regrasp"] = True
    hold(rec, rng.integers(3, 8), "hold")
    return info


# ------------------------------------------------------------------------------------------------------ plan
KINDS = ("expert", "perturbed", "explore", "nearmiss")


def cmd_plan(a):
    """Interleaved job list. counts: --n kind=count,... ; near-miss cells weighted like nearmiss_20260919/main_alloc."""
    OUT.mkdir(parents=True, exist_ok=True)
    counts = dict(kv.split("=") for kv in a.n.split(","))
    counts = {k: int(v) for k, v in counts.items()}
    srcs = load_sources()
    rng = np.random.default_rng(20260924 + {"smoke": 0, "main": 1, "extra": 2}.get(a.stage, 3))
    jobs = []
    for i in range(counts.get("expert", 0)):
        s = srcs[int(rng.integers(len(srcs)))] if a.stage != "main" else srcs[i % len(srcs)]
        jobs.append(dict(kind="expert", src=s, rs=int(rng.integers(2 ** 31))))
    for i in range(counts.get("perturbed", 0)):
        s = srcs[int(rng.integers(len(srcs)))] if a.stage != "main" else srcs[(i * 7 + 3) % len(srcs)]
        mode = P_MODES[int(rng.choice(3, p=P_MODE_P))]
        jobs.append(dict(kind="perturbed", src=s, mode=mode, mag=float(rng.uniform(P_MAG_LO, P_MAG_HI)), rs=int(rng.integers(2 ** 31))))
    modes = ("free_rot", "hold_rot", "push", "wander")
    for i in range(counts.get("explore", 0)):
        s = srcs[int(rng.integers(len(srcs)))] if a.stage != "main" else srcs[(i * 13 + 5) % len(srcs)]
        jobs.append(dict(kind="explore", src=s, mode=modes[i % 4], rs=int(rng.integers(2 ** 31))))
    n_nm = counts.get("nearmiss", 0)
    if n_nm:
        import nearmiss as NMX
        alloc = json.load(open(NMCODE.parent / "main_alloc.json"))["alloc"]
        cells = [tuple(map(int, k.split("_"))) for k in alloc]; wts = np.array([float(alloc[k]) for k in alloc]); wts /= wts.sum()
        pick = rng.choice(len(cells), size=n_nm, p=wts)
        U = NMX.lhs(n_nm, seed=20260924)
        for i in range(n_nm):
            c = cells[int(pick[i])]
            jobs.append(dict(kind="nearmiss", cell=list(c), params=NMX.params_from_u(c, U[i]), rs=int(rng.integers(2 ** 31))))
    order = rng.permutation(len(jobs))
    jobs = [dict(jobs[j], key=f"{a.stage[0]}{n:05d}_{jobs[j]['kind'][:2]}") for n, j in enumerate(order)]
    if a.exclude_s3:
        for j in jobs:
            j["host_ok"] = not (j["kind"] == "nearmiss" and j["params"]["style"] == "S3")
    json.dump(jobs, open(OUT / f"jobs_{a.stage}.json", "w"))
    from collections import Counter
    print(len(jobs), "jobs", Counter(j["kind"] for j in jobs), "->", OUT / f"jobs_{a.stage}.json")
    return 0


def claim(stage, wid, no_s3):
    cpath = OUT / f"claims_{stage}.json"
    lk = _lock(cpath)
    try:
        jobs = json.load(open(OUT / f"jobs_{stage}.json"))
        done = {r["key"] for r in read_jsonl(OUT / f"episodes_{stage}.jsonl")}
        claims = json.load(open(cpath)) if cpath.exists() else {}
        skip = set()
        sp = OUT / f"skip_{stage}.txt"                  # keys another host owns (split queues); one per line
        if sp.exists():
            skip = {l.strip() for l in open(sp) if l.strip()}
        for j in jobs:
            if j["key"] in done or j["key"] in skip:
                continue
            if no_s3 and j["kind"] == "nearmiss" and j["params"]["style"] == "S3":
                continue
            c = claims.get(j["key"])
            if c and pid_alive(c["pid"]) and c["pid"] != os.getpid():
                continue
            att = (c or {}).get("attempts", 0) + 1
            if att > 3:
                append_jsonl(OUT / f"episodes_{stage}.jsonl", dict(key=j["key"], stage=stage, kind=j["kind"], error="gave up after 3 attempts"))
                continue
            claims[j["key"]] = dict(pid=os.getpid(), wid=wid, t=time.time(), attempts=att)
            json.dump(claims, open(cpath, "w"))
            return j
        return None
    finally:
        fcntl.flock(lk, fcntl.LOCK_UN); lk.close()


def next_seed():
    p = OUT / "seed_counter.txt"
    lk = _lock(p)
    try:
        k = int(open(p).read()) if p.exists() else 0
        open(p, "w").write(str(k + 1))
        return SEED_BASE_NM + int(os.environ.get("SLOW_SEED_OFFSET", "0")) + k
    finally:
        fcntl.flock(lk, fcntl.LOCK_UN); lk.close()


# ------------------------------------------------------------------------------------------------------ episode
def run_episode(env, args_rt, job, M, get_bc):
    import cv2
    rt_sim, D, NMX, G = M["rt_sim"], M["D"], M["NMX"], M["G"]
    t_ep = time.perf_counter()
    rng = np.random.default_rng(job["rs"])
    if job["kind"] == "nearmiss":
        tried = []
        while True:
            seed = next_seed()
            try:
                rt_sim.setup(env, args_rt, seed)
            except Exception as e:  # noqa: BLE001
                append_jsonl(OUT / "seeds.jsonl", dict(seed=seed, valid=False, reject=repr(e)[:200])); tried.append(seed)
                if len(tried) > 40:
                    raise
                continue
            ok = int(env.qpose_tag) == 0 and int(env.model_id) == 13
            append_jsonl(OUT / "seeds.jsonl", dict(seed=seed, valid=ok, key=job["key"] if ok else None)); tried.append(seed)
            if ok:
                break
    else:
        seed = int(job["src"]["seed"])
        rt_sim.setup(env, args_rt, seed)
        assert int(env.qpose_tag) == 0 and int(env.model_id) == 13, "source seed is not a left-arm / coke scene"
    drv = M["Drv"](env); drv.reset()
    rec = Recorder(env, drv, D, rt_sim, cv2, M["lo"], M["hi"])
    rec.close_idx = None
    r = dict(key=job["key"], kind=job["kind"], seed=seed)
    if job["kind"] in ("expert", "perturbed", "explore"):
        segs = load_path(job["src"])
        d0 = float(np.abs(segs[0][0] - drv.q_cmd).max())
        assert d0 < 0.02, f"expert path does not start at home ({d0:.3f} rad)"
        r["src"] = f"{job['src']['dir'].split('/')[1]}:{job['src']['src']}"
        if job["kind"] == "perturbed":
            segs = perturb_segs(segs, np.random.default_rng([int(job["rs"]), 7]), job["mode"], job["mag"])
            r.update(mode=job["mode"], mag=round(job["mag"], 4))
        if job["kind"] == "explore":
            r["mode"] = job["mode"]
            r["detail"] = run_explore(rec, env, segs, job["mode"], rng, G, D)
        else:
            r["detail"] = run_expert_path(rec, segs, rng, D)
    else:
        r["params"] = job["params"]; r["style"] = job["params"]["style"]
        r["detail"] = run_nearmiss(rec, env, job["params"], rng, NMX, get_bc)
    return finish(rec, env, job, r, time.perf_counter() - t_ep)


def finish(rec, env, job, r, wall):
    import h5py
    S = {k: np.asarray(v) for k, v in rec.S.items() if k != "frame"}
    Tt = {k: np.asarray(v) for k, v in rec.T.items()}
    ee, fp = S["ee8"], S["fp"]
    r["n_steps"] = int(rec.n)
    st = np.linalg.norm(np.diff(ee[:, :3], axis=0), axis=1) * 100
    mv = st[st >= 0.05]
    r["step_cm"] = dict(p50=round(float(np.median(st)), 3), p90=round(float(np.percentile(st, 90)), 3),
                        max=round(float(st.max()), 3), moving_p50=round(float(np.median(mv)), 3) if len(mv) else None)
    r["success_any"] = bool(Tt["succ_any"].any())
    r["success_end"] = bool(env.check_success())
    ci = rec.close_idx
    if ci is not None and ci < len(fp):
        r["close_step"] = int(ci)
        r["max_lift_cm"] = round(float((fp[ci:, 2].max() - fp[0, 2]) * 100), 3)
        r["lifted"] = bool(r["max_lift_cm"] > 3.0)
    r["fell_off_table"] = bool(fp[-1, 2] < 0.70)
    r["bottle_moved_cm"] = round(float(np.linalg.norm(fp[:, :2] - fp[0, :2], axis=1).max() * 100), 3)
    r["faults"] = dict(ik_nonconv=int((~Tt["ik_ok"].astype(bool)).sum()), guard=int(Tt["guard"].astype(bool).sum()),
                       track_gt10mm=int((Tt["track_mm"] > 10).sum()))
    sc, off = rec.D.load_normalizer()
    r["out_of_range_steps"] = int((np.abs(ee * sc + off) > 1.0 + 1e-6).any(1).sum())
    r["timing"] = dict(wall_s=round(wall, 2), ms_render_mean=round(float(Tt["ms_render"].mean()), 1))
    if job["kind"] == "perturbed":
        r["label"] = "perturbed_success" if r["success_end"] else "perturbed_fail"
    elif job["kind"] == "expert":
        r["label"] = "plain_success" if r["success_end"] else "plain_fail"
    elif job["kind"] == "explore":
        r["label"] = f"explore_{job['mode']}"
    else:
        r["label"] = f"nearmiss_{job['params']['style']}"
    ep_dir = OUT / "episodes"; ep_dir.mkdir(parents=True, exist_ok=True)
    path = ep_dir / f"{job['key']}.h5"
    tmp = str(path) + ".part"
    with h5py.File(tmp, "w") as h:
        dt = h5py.vlen_dtype(np.uint8)
        fr = h.create_dataset("frames_jpg", (len(rec.S["frame"]),), dtype=dt)
        for i, b in enumerate(rec.S["frame"]):
            fr[i] = b
        for k, v in S.items():
            h.create_dataset(k, data=v)
        for k, v in Tt.items():
            h.create_dataset(k, data=v)
        h.attrs["meta"] = json.dumps(r, default=float)
    os.replace(tmp, path)
    r["h5"] = str(path)
    return r


# ------------------------------------------------------------------------------------------------------ worker
def cmd_worker(a):
    import faulthandler
    import torch
    torch.set_num_threads(1)
    import rt_sim
    rt_sim.boot()
    import ee8_driver as D
    if NORM_JSON.exists():                               # hosts without the repo's data/dice dirs: cached normaliser
        nz = json.load(open(NORM_JSON))
        D._NORM = (np.asarray(nz["scale"], np.float64), np.asarray(nz["offset"], np.float64))
    import nearmiss as NMX
    sc, off = D.load_normalizer()
    M = dict(rt_sim=rt_sim, D=D, NMX=NMX, Drv=make_driver_cls(D), G=Guards(D),
             lo=(-1 - off[:3]) / sc[:3] + 0.015, hi=(1 - off[:3]) / sc[:3] - 0.015)
    import copy
    args_rt = copy.deepcopy(rt_sim.load_args("wm50_w0")); args_rt["camera"]["collect_wrist_camera"] = False
    env = rt_sim.make_env()
    bc = {}

    def get_bc():
        if not bc:
            import bc_policy as B
            import obs_recipe as R
            pol = B.load_bc(BC_RUN, BC_STATE, "cuda:0")
            assert np.array_equal(pol.bc_scale, sc) and np.array_equal(pol.bc_offset, off)
            bc.update(pol=pol, B=B, R=R)
        return bc["pol"], bc["B"], bc["R"]

    wd = float(os.environ.get("SLOW_EPISODE_TIMEOUT", "600"))
    out = OUT / f"episodes_{a.stage}.jsonl"
    n = 0; t0 = time.time()
    while True:
        job = claim(a.stage, a.wid, a.no_s3)
        if job is None:
            break
        faulthandler.dump_traceback_later(wd, exit=True)
        try:
            r = run_episode(env, args_rt, job, M, get_bc)
        except Exception as e:  # noqa: BLE001
            r = dict(key=job["key"], kind=job["kind"], error=repr(e)[:300], tb=traceback.format_exc()[-2000:])
            try:
                rt_sim.close(env)
            except Exception:  # noqa: BLE001
                pass
            env = rt_sim.make_env()
        faulthandler.cancel_dump_traceback_later()
        r.update(stage=a.stage, wid=a.wid, pid=os.getpid(), host=os.uname().nodename)
        append_jsonl(out, r)
        n += 1
        print(f"[w{a.wid}] {n} {r['key']} {r.get('label', r['kind'])} steps={r.get('n_steps')} "
              f"step_cm={r.get('step_cm')} succ={r.get('success_end')} lifted={r.get('lifted')} wall={r.get('timing', {}).get('wall_s')} "
              f"rate={n / (time.time() - t0) * 60:.2f}/min {('ERROR ' + r['error']) if 'error' in r else ''}", flush=True)
    open(OUT / f"DONE_{a.stage}_w{a.wid}", "w").write("ok\n")
    rt_sim.hard_exit(0)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan"); p.add_argument("--stage", required=True); p.add_argument("--n", required=True)
    p.add_argument("--exclude_s3", action="store_true")
    w = sub.add_parser("worker"); w.add_argument("--stage", required=True); w.add_argument("--wid", type=int, required=True)
    w.add_argument("--no_s3", action="store_true")
    a = ap.parse_args()
    return {"plan": cmd_plan, "worker": cmd_worker}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
