#!/usr/bin/env python
"""teleop_mp_wm.py -- keyboard teleop of the move_pillbottle_pad world model. Actions are 4-d [x y z g] of the working (left) arm: link6 position in the world frame (metres) + gripper
0..1 (1 = open); the wrist is fixed (85 deg down) as in the data, so position + gripper is all there is to command.
Adapted from collect/teleop_yam_wm.py (same loop, warm-up and key reader).

    bash collect/run_teleop_mp.sh [--ckpt C] [--episode 0] [--step_mm 5]

The model is warmed up with the first 9 REAL frames (+ their recorded actions) of a val episode of mp_arm4_s20261129, then every tick
with a key held sends one action: pose = clip(pose + jog, training range). 10 Hz as the recordings (the data: p90 about 6 mm per step).
Keys (see KEYS below; their screen directions were measured with --script on this model):
    arm   w / s  away / toward (screen up / down, world y)   a / d  screen left / right (world x)   r / f  up / down (world z)
    gripper  o  open    c  close   (0.125 per tick; the data ramps it about 1/16 per step)
    .  hold still (the model still steps)   [ ]  smaller / larger jog   x  restart this episode   n  next episode   q  quit
--script "w*20 .*5 c*8" runs key ticks without a window and writes a contact sheet (--script_out); for smoke tests."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

R = Path(__file__).resolve().parents[1]
if str(R) not in sys.path:
    sys.path.insert(0, str(R))
from rl.dice.mp import paths as MPP  # noqa: E402
# key -> (action dim, sign); dims 0..2 = world x y z of the left arm's link6, dim 3 = gripper
# screen directions measured 11-30 with --script on stage-2 35k (smoke/jog_all.png): +y = up on screen (away from the camera),
# +x = screen right, +z = up (the gripper grows toward the camera)
KEYS = {"w": (1, +1), "s": (1, -1), "a": (0, -1), "d": (0, +1), "r": (2, +1), "f": (2, -1), "o": (3, +1), "c": (3, -1)}
NAMES = {0: "x", 1: "y", 2: "z"}
SCREEN = {"w": "away (+y)", "s": "toward (-y)", "a": "left (-x)", "d": "right (+x)", "r": "up (+z)", "f": "down (-z)"}
G_STEP = 0.125


def help_lines():
    return (f"arm: w/s {SCREEN['w']}/{SCREEN['s']}   a/d {SCREEN['a']}/{SCREEN['d']}   r/f {SCREEN['r']}/{SCREEN['f']}",
            "gripper: o open  c close     . hold   [ ] jog   x restart   n next   q quit")


class Cache:
    """<data>/val/cache.zarr.zip of convert_mp.py (data/head_camera (N,128,128,3), data/action (N,4), meta/episode_ends)."""

    def __init__(self, data: Path, split: str):
        import zarr
        from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
        register_codecs()
        self.z = zarr.open(zarr.ZipStore(str(data / split / "cache.zarr.zip"), mode="r"), mode="r")
        self.ends = self.z["meta/episode_ends"][:].astype(int)
        man = json.load(open(data / "manifest.json"))
        self.meta = [e for e in man["episodes"] if e["split"] == split]
        assert len(self.meta) == len(self.ends), (len(self.meta), len(self.ends))

    def __len__(self):
        return len(self.ends)

    def read(self, i: int, n: int):
        s = 0 if i == 0 else int(self.ends[i - 1])
        return self.z["data/head_camera"][s:s + n], self.z["data/action"][s:s + n].astype(np.float64), self.meta[i]


class Session:
    def __init__(self, core, cache: Cache, episode: int, step_mm: float, seed: int = 0):
        self.core, self.cache, self.ep, self.step_mm, self.seed = core, cache, episode % len(cache), step_mm, seed
        self.W = core.n_tokens - 1
        self.lo, self.hi = core.a_min.copy(), core.a_max.copy()
        self.lo[3], self.hi[3] = 0.0, 1.0
        self.last_ev = ""
        self.reset()

    def reset(self) -> str:
        fr, act, meta = self.cache.read(self.ep, self.W)
        self.z = self.core.encode(fr)                              # (W, C, h, w)
        self.a = act.copy()                                        # (W, 4) raw
        self.pose, self.frame, self.t, self.meta = act[-1].copy(), fr[-1].copy(), 0, meta
        self.last_ev = f"val episode {self.ep} ({meta.get('kind', '?')}), {self.W} real frames"
        return self.last_ev

    @torch.no_grad()
    def step(self, delta: np.ndarray) -> None:
        self.pose = np.clip(self.pose + delta, self.lo, self.hi)
        hist = np.concatenate([self.a[-self.W:], self.pose[None]], 0)
        A = self.core.model.normalizer["action"].normalize(torch.from_numpy(hist).float().to(self.core.device)[None])
        s = self.seed * 1_000_003 + self.t
        z_new = self.core.dynamics(self.z[None], A, seed=s)[0, -1]
        img = self.core.decode(z_new, seed=s)
        self.frame = (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        self.z = torch.cat([self.z[1:], z_new[None]], 0)
        self.a = np.concatenate([self.a[1:], self.pose[None]], 0)
        self.t += 1

    def tick(self, keys) -> str:
        keys = {k for k in keys if isinstance(k, str)}
        if "q" in keys or "Key.esc" in keys:
            return "quit"
        if "x" in keys:
            return self.reset()
        if "n" in keys:
            self.ep = (self.ep + 1) % len(self.cache)
            return self.reset()
        if "[" in keys or "]" in keys:
            self.step_mm = float(np.clip(self.step_mm + (1.0 if "]" in keys else -1.0), 1.0, 10.0))
            return f"jog {self.step_mm:.0f} mm"
        delta = np.zeros(4)
        for k in keys & set(KEYS):
            d, sgn = KEYS[k]
            delta[d] += sgn * (G_STEP if d == 3 else self.step_mm / 1000.0)
        if not delta.any() and "." not in keys:
            return "idle"
        self.step(delta)
        return "step"

    def render(self, size: int = 640) -> np.ndarray:
        img = cv2.cvtColor(cv2.resize(self.frame, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
        pad = np.full((96, size, 3), 24, np.uint8)
        p = self.pose
        lines = [f"step {self.t}   jog {self.step_mm:.0f} mm   {self.last_ev}",
                 f"left arm  x {p[0] * 100:6.1f}  y {p[1] * 100:6.1f}  z {p[2] * 100:6.1f} cm   gripper {p[3]:.2f} ({'open' if p[3] > 0.5 else 'closed'})",
                 *help_lines()]
        for i, s in enumerate(lines):
            cv2.putText(pad, s, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 235, 235) if i < 2 else (150, 150, 150), 1, cv2.LINE_AA)
        at = (np.isclose(self.pose, self.lo, atol=1e-6) | np.isclose(self.pose, self.hi, atol=1e-6))[:3]
        if at.any():
            cv2.putText(img, "at the training range: " + " ".join(NAMES[i] for i in range(3) if at[i]), (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
        return np.vstack([img, pad])


def parse_script(s: str):
    ticks = []
    for tok in s.split():
        tok, n = (tok.split("*") + ["1"])[:2]
        ticks += [set(tok)] * int(n)
    return ticks


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=None, help="default: rl/dice/mp/paths.py WM_CKPT")
    ap.add_argument("--run_cfg", default=str(MPP.WM_CFG))
    ap.add_argument("--data", default=str(R / "data/robotwin/mp_arm4_s20261129_teleop"))
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--step_mm", type=float, default=5.0, help="jog per tick and axis (the data: p90 about 6 mm per step)")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--script", default=None)
    ap.add_argument("--script_out", default="/tmp/teleop_mp_script.png")
    a = ap.parse_args()
    ckpt = a.ckpt or str(MPP.WM_CKPT)
    from env.wm_core import WMSpec, WorldModelCore
    core = WorldModelCore.get(WMSpec.robotwin(ckpt, a.run_cfg, True), a.device)
    assert core.action_dim == 4, core.action_dim
    ses = Session(core, Cache(Path(a.data), "val"), a.episode, a.step_mm, a.seed)
    print(f"[teleop_mp] ckpt {ckpt}\n[teleop_mp] context {ses.W} frames, val episodes {len(ses.cache)}; {ses.last_ev}\n[teleop_mp] "
          + " | ".join(help_lines()) + "\n[teleop_mp] training range (cm): "
          + "  ".join(f"{NAMES[i]} [{ses.lo[i] * 100:+.1f}, {ses.hi[i] * 100:+.1f}]" for i in range(3)), flush=True)
    if a.script:
        tiles, t0 = [], time.perf_counter()
        ticks = parse_script(a.script)
        for i, keys in enumerate(ticks):
            ses.tick(keys)
            if i % max(1, len(ticks) // 8) == 0 or i == len(ticks) - 1:
                tiles.append(cv2.resize(ses.render(), None, fx=0.5, fy=0.5))
        cv2.imwrite(a.script_out, np.hstack(tiles))
        print(f"[script] {len(ticks)} ticks, {(time.perf_counter() - t0) / len(ticks) * 1000:.0f} ms/tick, pose {np.round(ses.pose, 3).tolist()} -> {a.script_out}")
        return 0
    from collect.teleop_ee8_wm import make_key_reader
    reader, win, dt = make_key_reader(), "move_pillbottle_pad WM teleop", 1.0 / a.hz
    try:
        while True:
            t0 = time.perf_counter()
            try:
                ev = ses.tick(reader.read())
            except Exception as e:                                  # keep the session alive
                ev = f"ERROR {type(e).__name__}: {e}"
            if ev == "quit":
                break
            if ev not in ("idle", "step"):
                ses.last_ev = ev
                print(f"[teleop_mp] {ev}", flush=True)
            cv2.imshow(win, ses.render())
            cv2.waitKey(1)
            time.sleep(max(0.0, (0.02 if ev == "idle" else dt) - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
