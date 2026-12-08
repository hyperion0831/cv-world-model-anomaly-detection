#!/usr/bin/env python
"""teleop_yam_wm.py (2026-11-28) -- keyboard teleop of the YAM rope world model (6-d actions: the two fingertips' xyz, task frame).

    bash collect/run_teleop_yam.sh [--ckpt C] [--split val] [--episode 0] [--step_mm 5]

Default checkpoint / config / data: rl/dice/yam_rope/paths.py (ROPE_WM_CKPT, ROPE_WM_CFG, ROPE_DATA).

The model is warmed up with the first 9 REAL frames (+ their recorded fingertip positions) of an episode of data/yam/rope_v2_iws, then
every tick with a key held sends one action: pose = clip(pose + jog, training range) -- the same 6 numbers the model was trained on
(where the fingertips are, metres). 10 Hz as the recordings; the grippers are closed on the rope and their orientation is fixed, as in
the data, so position is all there is to command.

Keys follow the screen (measured on the data: arm 0 is the gripper on the screen's LEFT, arm 1 on the RIGHT; +x = away from the
camera = up on screen, +y = screen left, +z = up):
    left gripper  (arm 0):  w / s  away / toward     a / d  left / right     r / f  up / down
    right gripper (arm 1):  i / k  away / toward     j / l  left / right     p / ;  up / down
    .  hold still (the model still steps)      [ ]  smaller / larger jog      x  restart this episode      n  next episode      q  quit
--script "w*20 .*5 il*10" runs key ticks without a window and writes a contact sheet (--script_out); for smoke tests."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO), str(REPO / "external/dice-rl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from rl.dice.yam_rope import paths as RP  # noqa: E402
# key -> (action dim, sign): arm 0 = dims 0..2 (screen left), arm 1 = dims 3..5 (screen right)
JOG = {"w": (0, +1), "s": (0, -1), "a": (1, +1), "d": (1, -1), "r": (2, +1), "f": (2, -1),
       "i": (3, +1), "k": (3, -1), "j": (4, +1), "l": (4, -1), "p": (5, +1), ";": (5, -1)}
HELP = ("L: w/s away-toward  a/d left-right  r/f up-down", "R: i/k away-toward  j/l left-right  p/; up-down",
        ". hold   [ ] jog   x restart   n next   q quit")


class Cache:
    """<data>/<split>/cache.zarr.zip of scripts/data_collection/build_yam_iws_dataset.py."""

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
        return self.z["data/camera_0_color"][s:s + n], self.z["data/ee_actual_task"][s:s + n].astype(np.float64), self.meta[i]


class Session:
    def __init__(self, core, cache: Cache, episode: int, step_mm: float, seed: int = 0):
        self.core, self.cache, self.ep, self.step_mm, self.seed = core, cache, episode % len(cache), step_mm, seed
        self.W = core.n_tokens - 1
        self.lo, self.hi = core.a_min.copy(), core.a_max.copy()
        self.last_ev = ""
        self.reset()

    def reset(self) -> str:
        fr, act, meta = self.cache.read(self.ep, self.W)
        self.z = self.core.encode(fr)                              # (W, C, h, w)
        self.a = act.copy()                                        # (W, 6) raw
        self.pose, self.frame, self.t, self.meta = act[-1].copy(), fr[-1].copy(), 0, meta
        self.last_ev = f"episode {self.ep} ({meta.get('condition', '?')}), {self.W} real frames"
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
        delta = np.zeros(6)
        for k in keys & set(JOG):
            d, sgn = JOG[k]
            delta[d] += sgn * self.step_mm / 1000.0
        if not delta.any() and "." not in keys:
            return "idle"
        self.step(delta)
        return "step"

    def render(self, size: int = 640) -> np.ndarray:
        img = cv2.cvtColor(cv2.resize(self.frame, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
        pad = np.full((118, size, 3), 24, np.uint8)
        p = self.pose * 100
        lines = [f"step {self.t}   jog {self.step_mm:.0f} mm   {self.last_ev}",
                 f"L (arm 0) x {p[0]:5.1f} y {p[1]:6.1f} z {p[2]:4.1f} cm     R (arm 1) x {p[3]:5.1f} y {p[4]:6.1f} z {p[5]:4.1f} cm", *HELP]
        for i, s in enumerate(lines):
            cv2.putText(pad, s, (8, 20 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (235, 235, 235) if i < 2 else (150, 150, 150), 1, cv2.LINE_AA)
        at = np.isclose(self.pose, self.lo, atol=1e-6) | np.isclose(self.pose, self.hi, atol=1e-6)
        if at.any():
            cv2.putText(img, "at the training range: " + " ".join(n for n, f in zip("xL yL zL xR yR zR".split(), at) if f), (8, 22),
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
    ap.add_argument("--ckpt", default=str(RP.WM_CKPT))
    ap.add_argument("--run_cfg", default=str(RP.WM_CFG), help="the STAGE-2 config (horizon 10)")
    ap.add_argument("--data", default=str(RP.DATA))
    ap.add_argument("--split", default="val", choices=("val", "train"))
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--step_mm", type=float, default=5.0, help="jog per tick and axis (the data: p90 3-5 mm, p99 6-10 mm per step)")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--script", default=None)
    ap.add_argument("--script_out", default="/tmp/teleop_yam_script.png")
    a = ap.parse_args()
    ckpt = a.ckpt
    from env.wm_core import WMSpec, WorldModelCore
    core = WorldModelCore.get(WMSpec.robotwin(ckpt, a.run_cfg, True), a.device)
    assert core.action_dim == 6, core.action_dim
    ses = Session(core, Cache(Path(a.data), a.split), a.episode, a.step_mm)
    print(f"[teleop_yam] ckpt {ckpt}\n[teleop_yam] context {ses.W} frames, {a.split} episodes {len(ses.cache)}; {ses.last_ev}\n[teleop_yam] "
          + " | ".join(HELP) + "\n[teleop_yam] training range (cm): "
          + "  ".join(f"{n} [{ses.lo[i] * 100:+.1f}, {ses.hi[i] * 100:+.1f}]" for i, n in enumerate("xL yL zL xR yR zR".split())), flush=True)
    if a.script:
        tiles, t0 = [], time.perf_counter()
        ticks = parse_script(a.script)
        for i, keys in enumerate(ticks):
            ses.tick(keys)
            if i % max(1, len(ticks) // 8) == 0 or i == len(ticks) - 1:
                tiles.append(cv2.resize(ses.render(), None, fx=0.5, fy=0.5))
        cv2.imwrite(a.script_out, np.hstack(tiles))
        print(f"[script] {len(ticks)} ticks, {(time.perf_counter() - t0) / len(ticks) * 1000:.0f} ms/tick, pose (cm) {np.round(ses.pose * 100, 1).tolist()} -> {a.script_out}")
        return 0
    from collect.teleop_ee8_wm import make_key_reader
    reader, win, dt = make_key_reader(), "YAM rope WM teleop", 1.0 / a.hz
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
                print(f"[teleop_yam] {ev}", flush=True)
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
