"""Keyboard teleoperation of the handover_block BIMANUAL world model, 8-d locked-orientation action (2026-10-30, user: "我想teleop一下
现在的stage3第一个ckpt").

Reuses collect/teleop_ee8_wm.py UNCHANGED (imported, not copied): SplitCache (the dataset cache the WM trained on), DreamModel (ckpt +
STAGE-2 run config; raw actions in, uint8 frames out; MATH attention, seeded steps), HeadCamera (the same L515 head camera as bottle /
laptop / lift_pot), make_key_reader (pynput, queued taps) and parse_script (--script ticks). New here: the two-arm action and keys, the
display and the recording.

Action (data/robotwin/hb_bim8_s20261027, code/convert_hb.py): act8 = [xL yL zL gL  xR yR zR gR] = the achieved EE (link6) position of
each arm in world metres + the commanded gripper (1 open, 0 closed); both orientations are locked horizontal (pointing +y), so there are
no rotation keys. Measured on the val split (58 episodes): moving steps (> 1 mm) p50 4.8 / 5.0 mm, p90 13.3 / 13.5 mm (left / right);
the gripper ramps exactly 0.125 per frame (8 frames to close). Defaults: jog 5 mm (cap 13.4 mm = the p90); a gripper key toggles that
arm's target and the command ramps 0.125 per step.

Keys -- split by screen side (the user's two-arm convention: the left-hand cluster drives the arm on the LEFT of the picture; screen
right = world +x, into the screen = +y, up = +z):
    left arm   w/s fwd/back   a/d left/right   r/f up/down   g gripper
    right arm  i/k fwd/back   j/l left/right   p/; up/down   h gripper
    .  hold (one step, nothing moves)   [ ]  jog scale x0.7 / x1.4
    x/Esc  scrap the take (back to the warm start)   n  next start (refused while unsaved: v or x first)   v  save   q  quit
Both arms may move in the same tick; each arm's held keys are summed and normalised.
Warm start: --start 0 (default) = the episode's REAL frames 0..8 (both arms at home, the block on the table); the WM needs 9 real frames
(never a fabricated warm-up). A stage-3 checkpoint must be built with the STAGE-2 run config (horizon 10) -- DreamModel asserts it.
Marker: a ring at each link6 position (filled while that gripper is closing / closed) and a dot at its TCP, 12 cm in front along +y.
Recordings: <out>/ep{N:03d}.hdf5 (/action (T,8) raw, /obs/images/head_camera (T,128,128,3); the first 9 rows real; attrs as the
single-arm teleop's, collector keyboard_bim8_wm). A session that ends with unsaved dreamed frames writes ep{N:03d}_autosave.hdf5.

    python teleop_hb.py                                   # interactive (needs a display)
    python teleop_hb.py --script "w*10 i*10 r*4 g .*8"    # headless: a strip image + json

CHANGED (2026-11-12, branch reward; user: "我希望你在reward branch增加一个teleop可以teleop不同环境，同时测试lora的最新ckpt的打分能力随着
teleop"): copy of outputs/diagnostics/handover_block_20261027/code/teleop_hb.py (the handover / lift_pot teleop, until now outside the
repo) as collect/teleop_hb_wm.py, with the live Robometer panel of rl/reward/teleop_advisor.py (as collect/teleop_wm.py and
teleop_ee8_wm.py have it):
    --rm_task robotwin_handover_block | robotwin_lift_pot   builds the panel (prompts: rl/reward/prompts.py); --robometer starts it ON
    keys   m  panel on / off      b  next prompt   (p is the right arm's "up" here)
    take   the panel's take = the warm window (the 9 real frames) + every dreamed frame; reset / n start a new take
    --title  the window's header text (HANDOVER WM / LIFT_POT WM)
Paths: the code is imported from this tree; data / outputs defaults stay in the main repository (DATA_REPO). Everything else unchanged.

CHANGED (2026-11-26; user: "给所有robotwin的iws都部署类似于adjust bottle那种low controller", "不允许让运动范围超过物理盒子"):
    box    every jog target stays inside the world model's training range AND the task's physics box (PHYSICS_BOX), always
    --local_ctrl robotwin_sim (default)   the RoboTwin simulator's own two arms (rl/dice/local_ctrl.RobotwinBimArm, a child process
           of the simulator's python: lp_sim.BiDriver, the task objects out of reach) execute each jog target; the world model gets
           the pose they REACH (as the bottle's RL env does), so a take moves at the physics arm's speed and stops where it stops.
           The next jog is added to the reached pose. Needs --sim_python / --sim_repo / --robotwin_root (or the env variables
           ROBOTWIN_SIM_PYTHON / ROBOTWIN_SIM_REPO / ROBOTWIN_ROOT). --local_ctrl none = the target taken as reached (as before).
    saved  /action = what the world model consumed (the reached link6 positions + the commanded grippers; = the datasets' act8),
           /cmd = the jog targets sent (the first 9 rows = /action); attrs local_ctrl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

# CHANGED (2026-11-12): code from this tree; data / outputs from IWS_REPO (default: this tree -- in a worktree,
# rl/reward/robometer_ft/teleop_lora.sh links data/ and outputs/ to the main repository)
CODE = Path(__file__).resolve().parents[1]
REPO = Path(os.environ.get("IWS_REPO", str(CODE)))
sys.path.insert(0, str(CODE))
from collect.teleop_ee8_wm import (OBS_KEY, DreamModel, HeadCamera, SplitCache, make_key_reader,  # noqa: E402
                                   parse_script)
from rl.reward.teleop_advisor import DEFAULT_SOCKET, RewardAdvisor  # noqa: E402  CHANGED (2026-11-12): live Robometer panel

HB = REPO / "outputs/robotwin_wm/hb_bim8_s20261027"
ARMS = (("L", slice(0, 3), 3), ("R", slice(4, 7), 7))      # name, position dims, gripper dim
GRIP_STEP = 0.125
JOG_MM, JOG_CAP_MM = 5.0, 13.4
MOVE = {"L": {"w": (0, 1, 0), "s": (0, -1, 0), "d": (1, 0, 0), "a": (-1, 0, 0), "r": (0, 0, 1), "f": (0, 0, -1)},
        "R": {"i": (0, 1, 0), "k": (0, -1, 0), "l": (1, 0, 0), "j": (-1, 0, 0), "p": (0, 0, 1), ";": (0, 0, -1)}}
GRIP_KEY = {"L": "g", "R": "h"}
TCP_OFFSET = np.array([0.0, 0.12, 0.0])                      # TCP 12 cm in front of link6 (locked orientation points +y)
COL = {"L": (255, 140, 30), "R": (30, 190, 255)}             # RGB; render() converts at the end
# CHANGED (2026-11-26; user: "我希望你检查所有的世界模型，不允许让运动范围超过物理盒子"): the PHYSICS workspace box of each task = the box
# the RoboTwin simulator line clips every command to (its sim/robotwin/specs/<task>.json box_lo / box_hi, written 2026-11-13 by
# `python -m sim.robotwin.build_assets specs <task>`), [xL yL zL gL xR yR zR gR], world m. A jog stays inside the world model's
# training range AND this box, always (no switch). The handover / lift_pot world models were trained on a wider range (up to 6 cm /
# 8 cm past the box), so a take could go where the physics arm cannot (the 11-24 lift_pot IWS demos: 9 mm below the box's z floor).
PHYSICS_BOX = {
    "handover_block": ((-0.45, -0.34, 0.8, 0.0, -0.12, -0.34, 0.781, 0.0), (0.04, 0.16, 1.16, 1.0, 0.45, 0.17, 1.11, 1.0)),
    "lift_pot": ((-0.55, -0.45, 0.90157, 0.0, -0.1, -0.45, 0.90157, 0.0), (0.1, 0.02, 1.21, 1.0, 0.49, 0.01, 1.2, 1.0)),
}


CTRL_TASK = {"handover_block": "hb", "lift_pot": "lp"}    # CHANGED (2026-11-26): the simulator's task names (RobotwinBimArm)


def manifest_task(data: Path) -> str:
    """CHANGED (2026-11-26): the --data manifest's task (handover_block | lift_pot)."""
    return json.load(open(Path(data) / "manifest.json")).get("task")


def physics_box(data: Path) -> tuple[np.ndarray, np.ndarray]:
    """CHANGED (2026-11-26): the box of the --data manifest's task; a task without one is refused."""
    task = manifest_task(data)
    if task not in PHYSICS_BOX:
        raise SystemExit(f"[teleop_hb] no physics box for task {task!r} ({Path(data) / 'manifest.json'}): add it to PHYSICS_BOX")
    lo, hi = PHYSICS_BOX[task]
    return np.asarray(lo, np.float64), np.asarray(hi, np.float64)


HELP_LINES = ("L arm: w/s fwd-back  a/d left-right  r/f up-down  g grip",
              "R arm: i/k fwd-back  j/l left-right  p/; up-down  h grip",
              ". hold  [ ] jog  x/Esc scrap  n next (v first)  v save  q quit",
              "m Robometer panel on/off  b next prompt")   # CHANGED (2026-11-12)


class BimSession:
    def __init__(self, wm: DreamModel, cache: SplitCache, out_dir: Path, *, box: tuple[np.ndarray, np.ndarray], episode: int = 0,
                 start: int = 0, warm: int = 9,
                 scale: float = 1.0, episodes: list[int] | None = None, show_ref: bool = False, view=None, view_limit: float | None = None,
                 advisor: "RewardAdvisor | None" = None, title: str = "HANDOVER WM", ctrl=None):   # CHANGED (2026-11-12): panel, header text
        # CHANGED (2026-11-10; user: "增加成运动范围限制"): view / view_limit = the head-camera view limit the world model is trained inside
        # (outputs/11-11/view_limit/view_geom.py: both finger tips of a gripper >= view_limit px inside the 128-px picture). None = off.
        self.view, self.view_limit, self._vl = view, view_limit, []
        self.ctrl = ctrl          # CHANGED (2026-11-26): rl/dice/local_ctrl.RobotwinBimArm (raw units) or None = the target taken as reached
        # CHANGED (2026-11-26): box = physics_box(--data), required; the jog range = the training range AND the physics box
        self.lo, self.hi = np.maximum(wm.a_min, box[0]), np.minimum(wm.a_max, box[1])
        assert np.all(self.lo <= self.hi), (self.lo, self.hi)
        self.advisor, self.title = advisor, title   # CHANGED (2026-11-12)
        assert warm == wm.n_ctx, f"--warm {warm} must equal the model context n_tokens-1 = {wm.n_ctx}"
        assert 0 <= int(episode) < len(cache), f"--episode {episode} out of range [0, {len(cache)})"
        self.ring = None if episodes is None else [int(e) for e in episodes]
        if self.ring is not None:
            assert self.ring and len(set(self.ring)) == len(self.ring), self.ring
            assert all(0 <= e < len(cache) for e in self.ring) and int(episode) in self.ring, (episode, self.ring)
        self.wm, self.cache, self.out = wm, cache, out_dir
        self.cam = HeadCamera()
        self.ep_i, self.start, self.warm, self.scale, self.show_ref = int(episode), int(start), warm, scale, show_ref
        self.flags: list[str] = []
        self._prev_keys: set[str] = set()
        self.ep_id = self._next_ep_id()
        self.reset()

    # -- episode lifecycle ---------------------------------------------------
    def _next_ep_id(self) -> int:
        self.out.mkdir(parents=True, exist_ok=True)
        ids = [int(h) for h in (p.stem[2:].split("_")[0] for p in self.out.glob("ep*.hdf5")) if h.isdigit()]
        return max(ids, default=-1) + 1

    def reset(self) -> None:
        frames, actions, meta = self.cache.read(self.ep_i)
        w = self.warm
        assert len(actions) >= w + 1, f"episode {self.ep_i} has {len(actions)} frames, need >= {w + 1}"
        s0 = int(np.clip(self.start, 0, len(actions) - w - 1))
        frames, actions = frames[s0:], actions[s0:]
        self.gt_frames, self.gt_actions, self.meta_ep, self.s0 = frames, actions, meta, s0
        self.z_ctx = list(self.wm.encode(frames[:w]))
        self.act_ctx = [a.copy() for a in actions[:w]]
        self.pose = actions[w - 1].astype(np.float64).copy()
        ctrl_ev = ""
        if self.ctrl is not None:          # CHANGED (2026-11-26): the simulator's arms rest at the warm pose; jogs start from there
            self.ctrl.reset(self.pose)
            self.pose = np.asarray(self.ctrl.reset_state, np.float64).copy()
            ctrl_ev = f" | arms rested {self.ctrl.reset_err_mm:.2f} mm from it ({self.ctrl.settle_steps} steps)"
        self.grip_target = {name: float(self.pose[gi]) for name, _, gi in ARMS}
        self.t = w
        self.frames = [fr.copy() for fr in frames[:w]]
        self.acts = [a.copy() for a in actions[:w]]
        self.cmds = [a.copy() for a in actions[:w]]     # CHANGED (2026-11-26): the targets sent (the real rows: = /action)
        self.rec = [{"real": True} for _ in range(w)]
        self.cur = frames[w - 1].copy()
        self.seed_base = (self.ep_id * 1_000_003 + self.ep_i * 1009 + s0) * 4096
        self.dirty = False
        self._update_flags(self.pose)
        if self.advisor is not None:      # CHANGED (2026-11-12): a new take = the warm window
            self.advisor.reset(self.frames)
        ring = "" if self.ring is None else f" [{self.ring.index(self.ep_i) + 1}/{len(self.ring)}]"
        self.last_ev = f"reset: {self.cache.split} ep{self.ep_i}{ring} ({meta['kind']}) frames {s0}..{s0 + w - 1} real{ctrl_ev}"

    def next_episode(self) -> None:
        if self.ring is not None:
            self.ep_i = self.ring[(self.ring.index(self.ep_i) + 1) % len(self.ring)]
        else:
            self.ep_i = (self.ep_i + 1) % len(self.cache)
        self.reset()

    def save(self, suffix: str = "") -> Path:
        path = self.out / f"ep{self.ep_id:03d}{suffix}.hdf5"
        with h5py.File(path, "w") as f:
            f.create_dataset("action", data=np.stack(self.acts).astype(np.float32))
            gi = f.create_group("obs").create_group("images")
            gi.create_dataset(OBS_KEY, data=np.stack(self.frames).astype(np.uint8), chunks=(1, self.wm.res, self.wm.res, 3),
                              compression="gzip")
            f.attrs["action_layout"] = "xL yL zL gL xR yR zR gR (link6 world position m, commanded gripper 1 open / 0 closed)"
            f.attrs["action_mode"] = "bim8"
            # CHANGED (2026-11-26): with a controller /action is the reached pose and /cmd the targets; without, they are equal
            f.create_dataset("cmd", data=np.stack(self.cmds).astype(np.float32))
            f.attrs["action_semantics"] = "achieved_by_local_controller" if self.ctrl is not None else "commanded_drive_target"
            f.attrs["local_ctrl"] = json.dumps(None if self.ctrl is None else {
                "kind": self.ctrl.kind, "task": self.ctrl.task, "reset_err_mm": round(float(self.ctrl.reset_err_mm), 3)})
            f.attrs["warm_frames"] = self.warm
            f.attrs["warm_source"] = json.dumps({"split": self.cache.split, "episode": self.ep_i, "start": self.s0,
                                                 "kind": self.meta_ep["kind"]})
            f.attrs["collector"] = "keyboard_bim8_wm"
            f.attrs["wm_ckpt"] = str(self.wm.core.spec.ckpt) if hasattr(self.wm.core.spec, "ckpt") else ""
            f.attrs["seed_base"] = self.seed_base
            f.attrs["meta"] = json.dumps(self.rec)
            f.attrs["jog_range"] = json.dumps({"lo": self.lo.tolist(), "hi": self.hi.tolist()})   # CHANGED (2026-11-26)
        self.ep_id += 1
        self.dirty = False
        return path

    # -- keys ------------------------------------------------------------------
    @staticmethod
    def intent(keys: set[str], arm: str) -> np.ndarray:
        d = np.zeros(3)
        for k, v in MOVE[arm].items():
            if k in keys:
                d += np.array(v, float)
        n = np.linalg.norm(d)
        return d / n if n > 0 else d

    def step_m(self) -> float:
        return min(JOG_MM * self.scale, JOG_CAP_MM) / 1000.0

    def _limit(self, name: str, pose: np.ndarray, sl: slice, new: np.ndarray) -> np.ndarray:
        """CHANGED (2026-11-10): --view_limit. The part of the step pose[sl] -> new that keeps this arm's gripper inside the view limit
        (largest fraction, bisection). An arm that starts outside may only move so that its margin grows."""
        import view_geom as G
        arm = "left" if name == "L" else "right"

        def margin(p):
            q = pose.copy(); q[sl] = p
            return float(G.gripper_margin(self.view, q[None], arm)[0][0])
        m_new = margin(new)
        if m_new >= self.view_limit:
            return new
        old = pose[sl].copy(); m_old = margin(old)
        self._vl.append(f"{name} AT VIEW LIMIT")
        if m_old < self.view_limit:
            return new if m_new > m_old else old
        lo, hi = 0.0, 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            if margin(old + mid * (new - old)) >= self.view_limit:
                lo = mid
            else:
                hi = mid
        return old + lo * (new - old)

    def _update_flags(self, pose: np.ndarray) -> None:
        f = []
        for name, sl, _ in ARMS:
            lo = pose[sl] <= self.lo[sl] + 1e-9     # CHANGED (2026-11-26): was the training range wm.a_min / a_max
            hi = pose[sl] >= self.hi[sl] - 1e-9
            if lo.any() or hi.any():
                f.append(f"{name} AT LIMIT " + "".join(f"{'xyz'[k]}{'-' if lo[k] else '+'}" for k in range(3) if lo[k] or hi[k]))
        self.flags = f

    def release(self) -> None:
        self._prev_keys = set()

    def tick(self, keys) -> str:
        keys = {k.lower() if len(k) == 1 else k for k in keys if isinstance(k, str)}
        pressed = keys - self._prev_keys
        self._prev_keys = keys
        if "q" in pressed:
            return "quit"
        if "v" in pressed:
            if not self.dirty:
                return "REFUSED: nothing new to save (drive first, or n for the next start)"
            return f"saved {self.save()}"
        if "x" in pressed or "Key.esc" in pressed:
            self.reset()
            return "reset"
        if "n" in pressed:
            if self.dirty:
                return f"REFUSED: {len(self.frames) - self.warm} unsaved dreamed frames -- v to save, x to scrap"
            self.next_episode()
            return "reset (next episode)"
        if "m" in pressed or "b" in pressed:   # CHANGED (2026-11-12): Robometer panel on / off, next prompt
            if self.advisor is None:
                return "robometer: not available in this session (--rm_task)"
            return self.advisor.toggle() if "m" in pressed else self.advisor.cycle_prompt()
        if "[" in pressed:
            self.scale = max(0.25, self.scale * 0.7)
            return f"scale {self.scale:.2f}"
        if "]" in pressed:
            self.scale = min(2.7, self.scale * 1.4)
            return f"scale {self.scale:.2f}"
        for name, _, _ in ARMS:
            if GRIP_KEY[name] in pressed:
                self.grip_target[name] = 0.0 if self.grip_target[name] > 0.5 else 1.0
        d = {name: self.intent(keys, name) for name, _, _ in ARMS}
        moving = any(np.linalg.norm(v) > 0 for v in d.values())
        grip_pending = any(abs(self.grip_target[name] - self.pose[gi]) > 1e-6 for name, _, gi in ARMS)
        if not (moving or grip_pending or "." in keys):
            return "idle"
        pose = self.pose.copy()
        self._vl = []
        for name, sl, gi in ARMS:
            if np.linalg.norm(d[name]) > 0:
                pose[sl] = np.clip(pose[sl] + d[name] * self.step_m(), self.lo[sl], self.hi[sl])   # CHANGED (2026-11-26)
                if self.view_limit is not None:   # CHANGED (2026-11-10): --view_limit
                    pose[sl] = self._limit(name, self.pose, sl, pose[sl])
            dg = np.clip(self.grip_target[name] - pose[gi], -GRIP_STEP, GRIP_STEP)
            pose[gi] = float(np.clip(pose[gi] + dg, 0.0, 1.0))
        cmd = pose.copy()                  # CHANGED (2026-11-26): the target; with a controller the WM gets what the arms reach
        if self.ctrl is not None:
            pose = np.asarray(self.ctrl.step(cmd), np.float64)
        self._update_flags(cmd)
        self.flags += self._vl   # CHANGED (2026-11-10): --view_limit
        if self.ctrl is not None:          # CHANGED (2026-11-26): how far each arm is behind its target after this step
            self.flags += [f"{name} {1000 * float(np.linalg.norm(cmd[sl] - pose[sl])):.1f} mm BEHIND" for name, sl, _ in ARMS
                           if np.linalg.norm(cmd[sl] - pose[sl]) > 1e-3]
        seed = self.seed_base + len(self.frames)
        z_ctx = torch.stack(self.z_ctx[-self.wm.n_ctx:])
        acts = np.stack(self.act_ctx[-self.wm.n_ctx:] + [pose.astype(np.float32)])
        z_new = self.wm.step(z_ctx, acts, seed=seed)
        self.cur = self.wm.decode(z_new, seed=seed)
        self.z_ctx.append(z_new)
        self.act_ctx.append(pose.astype(np.float32))
        del self.z_ctx[:-self.wm.n_ctx], self.act_ctx[:-self.wm.n_ctx]
        self.pose = pose
        self.frames.append(self.cur.copy())
        if self.advisor is not None:      # CHANGED (2026-11-12)
            self.advisor.push(self.cur)
        self.acts.append(pose.astype(np.float32))
        self.cmds.append(cmd.astype(np.float32))      # CHANGED (2026-11-26)
        self.rec.append({"real": False, "keys": sorted(k for k in keys if len(k) == 1), "scale": round(self.scale, 3),
                         "grip_target": dict(self.grip_target), "flags": list(self.flags), "seed": seed})
        self.t += 1
        self.dirty = True
        return "step"

    # -- display -------------------------------------------------------------
    def _draw_arms(self, img: np.ndarray, S: int) -> None:
        to_px = lambda uv: (int(round(uv[0] / self.cam.w * S)), int(round(uv[1] / self.cam.h * S)))   # 320x180 squeezed to SxS
        for name, sl, gi in ARMS:
            p = self.pose[sl]
            uv, z = self.cam.project(p)
            uv2, z2 = self.cam.project(p + TCP_OFFSET)
            if z <= 0:
                continue
            c = to_px(uv)
            if z2 > 0:
                e = to_px(uv2)
                cv2.line(img, c, e, COL[name], 2)
                cv2.circle(img, e, 4, COL[name], -1)
            closing = self.grip_target[name] < 0.5 or self.pose[gi] < 0.999
            cv2.circle(img, c, 9, COL[name], -1 if closing else 2)
            cv2.putText(img, name, (c[0] + 11, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COL[name], 2)

    def render(self, size: int = 512) -> np.ndarray:
        S = size
        dream = cv2.resize(self.cur, (S, S), interpolation=cv2.INTER_NEAREST)
        self._draw_arms(dream, S)
        PAD = 26
        top = cv2.copyMakeBorder(dream, PAD, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        n_dream = self.t - self.warm
        cv2.putText(top, f"{self.title}  frame {self.s0 + self.t - 1}  {'REAL' if n_dream <= 0 else f'DREAM +{n_dream}'}",   # CHANGED (2026-11-12): title
                    (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        strip = top
        if self.show_ref:
            t_gt = min(self.t - 1, len(self.gt_frames) - 1)
            gt = cv2.resize(self.gt_frames[t_gt], (S, S), interpolation=cv2.INTER_NEAREST)
            ref = cv2.copyMakeBorder(gt, PAD, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.putText(ref, f"recorded frame {t_gt + self.s0} (reference)", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            strip = np.hstack([top, ref])
        bar = np.full((166, strip.shape[1], 3), 32, np.uint8)   # CHANGED (2026-11-12): one more help line
        y = 18
        for name, sl, gi in ARMS:
            x_, y_, z_ = self.pose[sl]
            cv2.putText(bar, f"{name}  pos {x_:+.3f} {y_:+.3f} {z_:.3f} m   grip {self.pose[gi]:.2f}->{self.grip_target[name]:.0f}",
                        (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.47, COL[name], 1)
            y += 20
        flags = "  ".join(self.flags)
        cv2.putText(bar, f"{self.cache.split} ep{self.ep_i} {self.meta_ep['kind']}  rec ep{self.ep_id:03d}{'*' if self.dirty else ''}  "
                         f"jog {self.step_m() * 1000:.1f}mm  {flags}", (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (80, 200, 255) if flags else (235, 235, 235), 1)
        y += 18
        cv2.putText(bar, self.last_ev[:80], (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 230, 200), 1)
        y += 18
        for line in HELP_LINES:
            cv2.putText(bar, line, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
            y += 16
        out = cv2.cvtColor(np.vstack([strip, bar]), cv2.COLOR_RGB2BGR)
        panel = None if self.advisor is None else self.advisor.panel(out.shape[0])   # CHANGED (2026-11-12): None while off
        return out if panel is None else np.hstack([out, panel])


def parse() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default=str(HB / "s3/epoch=0-step=10000.ckpt"))
    ap.add_argument("--run_cfg", default=str(HB / "stage2_run"), help="the STAGE-2 run dir (horizon 10), also for a stage-3 ckpt")
    ap.add_argument("--data", default=str(REPO / "data/robotwin/hb_bim8_s20261027"))
    ap.add_argument("--split", default="val", choices=("val", "train"))
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--episodes", default=None, help="fixed ring of starts for n, e.g. '0,5,9'")
    ap.add_argument("--start", type=int, default=0, help="first warm frame (0 = both arms at home)")
    ap.add_argument("--warm", type=int, default=9)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fast_attn", action="store_true")
    ap.add_argument("--show_ref", action="store_true", help="also show the recorded frame at the same index")
    ap.add_argument("--out", default=str(REPO / "outputs/diagnostics/handover_block_20261027/teleop"))
    ap.add_argument("--view_limit", type=float, default=None, metavar="PX",   # CHANGED (2026-11-10)
                    help="keep both grippers inside the head-camera view limit of the trimmed datasets: finger tips >= PX px inside the "
                         "128-px picture (handover -3, lift_pot 0; gripper geometry from the --data manifest). Default: off")
    ap.add_argument("--script", default=None)
    ap.add_argument("--script_out", default="/tmp/teleop_hb_script.png")
    # CHANGED (2026-11-12): live Robometer panel (rl/reward/teleop_advisor.py) and the header text
    ap.add_argument("--title", default="HANDOVER WM")
    ap.add_argument("--rm_task", default=None, choices=("robotwin_handover_block", "robotwin_lift_pot"),
                    help="the prompt table of the panel (rl/reward/prompts.py); without it there is no panel")
    ap.add_argument("--robometer", action="store_true", help="start with the panel ON (refuses to start if the server is not up)")
    ap.add_argument("--rm_sock", default=DEFAULT_SOCKET, help="unix socket of the Robometer server")
    ap.add_argument("--rm_prompt", default=None, help="free-text instruction; becomes the first prompt (b steps through the task's own)")
    ap.add_argument("--rm_every", type=int, default=2, help="score a prefix every N frames (the newest first, older ones back-filled)")
    ap.add_argument("--rm_window", type=int, default=16, help="frames per query, spread uniformly over the take's prefix")
    ap.add_argument("--rm_threshold", type=float, default=0.5, help="success probability at which the panel flags SUCCESS")
    # CHANGED (2026-11-26): the local controller (module text)
    ap.add_argument("--local_ctrl", default="robotwin_sim", choices=("robotwin_sim", "none"),
                    help="robotwin_sim: the simulator's two arms execute each target, the WM gets what they reach; none: target = reached")
    ap.add_argument("--sim_python", default=os.environ.get("ROBOTWIN_SIM_PYTHON"), help="the RoboTwin simulator's python")
    ap.add_argument("--sim_repo", default=os.environ.get("ROBOTWIN_SIM_REPO"), help="the simulator code tree (holds sim/robotwin)")
    ap.add_argument("--robotwin_root", default=os.environ.get("ROBOTWIN_ROOT"), help="the RoboTwin 2.0 tree")
    return ap.parse_args()


def main() -> int:
    a = parse()
    cache = SplitCache(Path(a.data), a.split)
    ring = None if a.episodes is None else [int(t) for t in a.episodes.replace(",", " ").split()]
    if ring is not None and a.episode not in ring:
        a.episode = ring[0]
    ticks = parse_script(a.script) if a.script else None
    adv = None                                  # CHANGED (2026-11-12): built BEFORE the WM load so a missing server refuses early
    if a.rm_task:
        adv = RewardAdvisor(a.rm_task, a.rm_sock, a.rm_prompt, a.rm_window, a.rm_every, a.rm_threshold, goal_overlay=False)
        adv.prompt_key = "b"                    # the panel's key hint: p moves the right arm here
        if a.robometer:
            msg = adv.toggle()
            print(f"[teleop_hb] {msg}", flush=True)
            if not adv.enabled:
                raise SystemExit(msg)
    wm = DreamModel(a.ckpt, a.run_cfg, a.device, deterministic=not a.fast_attn)
    view = None
    if a.view_limit is not None:   # CHANGED (2026-11-10): --view_limit
        sys.path.insert(0, str(REPO / "outputs/11-11/view_limit"))
        import view_geom
        view = view_geom.View(manifest=Path(a.data) / "manifest.json")
    box = physics_box(Path(a.data))      # CHANGED (2026-11-26): the physics box; the local controller
    ctrl = None
    if a.local_ctrl == "robotwin_sim":
        miss = [k for k in ("sim_python", "sim_repo", "robotwin_root") if not getattr(a, k)]
        if miss:
            raise SystemExit(f"[teleop_hb] --local_ctrl robotwin_sim needs {', '.join('--' + k for k in miss)} (or ROBOTWIN_SIM_PYTHON / "
                             f"ROBOTWIN_SIM_REPO / ROBOTWIN_ROOT); --local_ctrl none = no controller")
        from rl.dice.local_ctrl import RobotwinBimArm
        # the scene of physics start 0: its objects are moved away, and the table / arms / lp pre-roll are the same for every start
        ctrl = RobotwinBimArm(CTRL_TASK[manifest_task(Path(a.data))], a.sim_python, a.sim_repo, a.robotwin_root)
        print(f"[teleop_hb] local controller: {ctrl.kind} {ctrl.task} (simulator {a.sim_repo})", flush=True)
    try:
        return _run(a, wm, cache, ring, ticks, adv, view, box, ctrl)
    finally:
        if ctrl is not None:
            ctrl.close()


def _run(a, wm, cache, ring, ticks, adv, view, box, ctrl) -> int:
    """CHANGED (2026-11-26): main()'s body after the model, panel and controller are built (so the controller is always closed)."""
    ses = BimSession(wm, cache, Path(a.out), box=box,   # CHANGED (2026-11-26): the physics box, the controller
                     episode=a.episode, start=a.start, warm=a.warm, scale=a.scale, episodes=ring,
                     show_ref=a.show_ref or bool(a.script), view=view, view_limit=a.view_limit,
                     advisor=adv, title=a.title, ctrl=ctrl)   # CHANGED (2026-11-12)
    print(f"[teleop_hb] ckpt={a.ckpt}\n[teleop_hb] n_ctx={wm.n_ctx} {a.split} episodes={len(cache)}  {ses.last_ev}\n"
          f"[teleop_hb] " + " | ".join(HELP_LINES), flush=True)
    print("[teleop_hb] jog range (training range AND physics box): " + "  ".join(   # CHANGED (2026-11-26)
        f"{n} [{ses.lo[i]:+.3f}, {ses.hi[i]:+.3f}]" for i, n in enumerate("xL yL zL gL xR yR zR gR".split()) if n[0] != "g"), flush=True)
    if ticks is not None:
        tiles, log, t0 = [], [], time.perf_counter()
        for i, keys in enumerate(ticks):
            ev = ses.tick(keys)
            ses.release()
            log.append({"tick": i, "keys": sorted(keys), "event": ev, "pose": [round(float(v), 4) for v in ses.pose]})
            tiles.append(cv2.resize(ses.render(256), None, fx=0.75, fy=0.75))
        dt = (time.perf_counter() - t0) / max(1, len(ticks))
        rm = None
        if adv is not None and adv.enabled:      # CHANGED (2026-11-12): let the panel score the whole take, keep its scores and last view
            adv.wait_idle()
            rm = adv.dump()
            tiles.append(cv2.resize(ses.render(256), None, fx=0.75, fy=0.75))
        rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
        w = max(r.shape[1] for r in rows)
        rows = [cv2.copyMakeBorder(r, 0, 0, 0, w - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
        cv2.imwrite(a.script_out, np.vstack(rows))
        json.dump({"script": a.script, "ticks": log, "ms_per_tick": round(dt * 1000, 1), "pose_start": [float(v) for v in ses.gt_actions[a.warm - 1]],
                   "pose_end": [float(v) for v in ses.pose], "robometer": rm}, open(os.path.splitext(a.script_out)[0] + ".json", "w"), indent=1)
        print(f"[script] {len(ticks)} ticks, {dt * 1000:.0f} ms/tick -> {a.script_out}")
        return 0
    reader = make_key_reader()
    win = f"{a.title} bimanual teleop"   # CHANGED (2026-11-12)
    try:
        while True:
            try:
                ev = ses.tick(reader.read())
            except Exception as e:                       # keep the session alive; the frames are intact
                ev = f"ERROR {type(e).__name__}: {e}"
            if ev == "quit":
                break
            if ev not in ("idle", "step"):
                ses.last_ev = ev
                print(f"[teleop_hb] {ev}", flush=True)
            cv2.imshow(win, ses.render())
            cv2.waitKey(1)
            if ev == "idle":
                time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        if adv is not None:                      # CHANGED (2026-11-12)
            adv.close()
        if ses.dirty and ses.t > ses.warm:
            print(f"[teleop_hb] unsaved dreamed frames -> {ses.save('_autosave')}", flush=True)
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
