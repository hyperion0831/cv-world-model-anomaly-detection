#!/usr/bin/env python
"""record_yam_bc.py (2026-11-30; user: "我希望在本地teleop BC，我希望起点选择20个绳子在上面位置的") -- record BC demos by keyboard teleop
of the YAM rope world model (stage 3, 20k) from the 20 starts in rl/dice/yam_rope/starts_top20.json (rope above both clamps).

    bash collect/run_record_yam_bc.sh                 interactive (needs a display)
    bash collect/run_record_yam_bc.sh --script "w*10 .*3 v" --out /tmp/yam_bc_smoke   headless

Default checkpoint / config / data / demo folder: rl/dice/yam_rope/paths.py (ROPE_WM_CKPT, ROPE_WM_CFG, ROPE_DATA, ROPE_DEMOS).

Each start = the episode's first 9 REAL frames + their recorded fingertip positions; the demo continues from frame 8. One recorded step per
tick with a jog key or "." held (10 Hz, as the data); an idle tick records nothing. Model, jog and drive keys are those of teleop_yam_wm.py
(imported): left arm w/s away-toward a/d left-right r/f up-down; right arm i/k j/l p/; ; "." hold; [ ] jog size.
    v  save this demo and go to the next start without one      x  scrap, restart this start      n / b  next / previous start
    q  quit (n / b are refused while there are unsaved steps: v or x first; an unsaved take is kept in <out>/autosave/ on quit)
Files: <out>/start<NN>_v<k>.hdf5 = /action (T,6) float32 [arm0 xyz, arm1 xyz] (m, task frame), /obs/images/camera_0_color (T,128,128,3)
uint8; the first 9 rows are the real warm-up. A second take of a start is a new version (use the newest). Starts that already have a demo
are skipped at launch."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import cv2
import h5py
import numpy as np

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from collect import teleop_yam_wm as T    # noqa: E402  (Cache, Session, JOG, HELP)
from rl.dice.yam_rope import paths as RP  # noqa: E402

CKPT, CFG, OUT = RP.WM_CKPT, RP.WM_CFG, RP.DEMOS
KEYS_HELP = ("v save + next   x scrap + restart   n/b next/prev start   q quit",)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Recorder:
    def __init__(self, core, starts: list, caches: dict, out: Path, step_mm: float, ckpt: Path, redo: bool, first: int | None):
        self.core, self.starts, self.caches, self.out, self.step_mm = core, starts, caches, out, step_mm
        self.ckpt, self.ck_sha = ckpt, sha256(ckpt)
        out.mkdir(parents=True, exist_ok=True)
        todo = [s["start"] for s in starts if redo or not self.versions(s["start"])]
        self.i = first if first is not None else (todo[0] if todo else 0)
        self._prev: set = set()
        self.msg = ""
        self.reset()

    def versions(self, i: int) -> list:
        return sorted(self.out.glob(f"start{i:02d}_v*.hdf5"))

    def n_done(self) -> int:
        return sum(bool(self.versions(s["start"])) for s in self.starts)

    def reset(self) -> None:
        s = self.starts[self.i]
        self.take = len(self.versions(self.i))
        self.ses = T.Session(self.core, self.caches[s["split"]], s["index"], self.step_mm, seed=self.i * 100 + self.take)
        fr, act, _ = self.caches[s["split"]].read(s["index"], self.ses.W)
        self.frames = [f.copy() for f in fr]
        self.acts = [a.astype(np.float32) for a in act]
        self.dirty = False
        self.msg = f"start {self.i:02d} (episode {s['episode']}), take {self.take}; {self.n_done()}/{len(self.starts)} starts have a demo"

    def save(self, autosave: bool = False) -> Path:
        s = self.starts[self.i]
        d = self.out / "autosave" if autosave else self.out
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"start{self.i:02d}_v{self.take}{time.strftime('_%m%d-%H%M%S') if autosave else ''}.hdf5"
        assert not path.exists(), path
        with h5py.File(path, "w") as f:
            f.create_dataset("action", data=np.stack(self.acts))
            f.create_group("obs").create_group("images").create_dataset("camera_0_color", data=np.stack(self.frames), chunks=(1, 128, 128, 3),
                                                                         compression="gzip")
            f.attrs.update(action_layout="arm0 xyz, arm1 xyz: fingertip centre, task frame, m (the world model's action)",
                           warm_frames=self.ses.W, start=self.i, episode=s["episode"], split=s["split"], collector="keyboard_yam_rope_wm",
                           wm_ckpt=str(self.ckpt), wm_ckpt_sha256=self.ck_sha, seed=self.ses.seed, hz=10.0)
        self.dirty = False
        return path

    def goto(self, step: int) -> None:
        self.i = (self.i + step) % len(self.starts)
        self.reset()

    def release(self) -> None:
        self._prev = set()

    def tick(self, keys) -> str:
        keys = {k.lower() if len(k) == 1 else k for k in keys if isinstance(k, str)}
        pressed, self._prev = keys - self._prev, keys
        if "q" in pressed or "Key.esc" in pressed:
            return "quit"
        if "v" in pressed:
            if not self.dirty:
                return "REFUSED: nothing new to save"
            n = len(self.frames) - self.ses.W
            p = self.save()
            left = [s["start"] for s in self.starts if not self.versions(s["start"])]
            if left:
                later = [j for j in left if j > self.i]
                self.i = (later or left)[0]
                self.reset()
                return f"saved {p.name} ({n} steps); next start {self.i:02d}; {self.n_done()}/{len(self.starts)} done"
            self.reset()
            return f"saved {p.name} ({n} steps); ALL {len(self.starts)} starts have a demo"
        if "x" in pressed:
            self.reset()
            return "scrapped, back to the start"
        for k, s in (("n", 1), ("b", -1)):
            if k in pressed:
                if self.dirty:
                    return f"REFUSED: {len(self.frames) - self.ses.W} unsaved steps -- v to save or x to scrap"
                self.goto(s)
                return self.msg
        if "[" in pressed or "]" in pressed:
            self.step_mm = float(np.clip(self.step_mm + (1.0 if "]" in pressed else -1.0), 1.0, 10.0))
            self.ses.step_mm = self.step_mm
            return f"jog {self.step_mm:.0f} mm"
        delta = np.zeros(6)
        for k in keys & set(T.JOG):
            d, sgn = T.JOG[k]
            delta[d] += sgn * self.step_mm / 1000.0
        if not delta.any() and "." not in keys:
            return "idle"
        self.ses.step(delta)
        self.frames.append(self.ses.frame.copy())
        self.acts.append(self.ses.pose.astype(np.float32))
        self.dirty = True
        return "step"

    def render(self, size: int = 640) -> np.ndarray:
        img = cv2.cvtColor(cv2.resize(self.ses.frame, (size, size), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
        pad = np.full((140, size, 3), 24, np.uint8)
        n = len(self.frames) - self.ses.W
        p = self.ses.pose * 100
        lines = [(f"start {self.i:02d}/{len(self.starts) - 1}   recorded {n} steps ({n / 10:.1f} s)   demos {self.n_done()}/{len(self.starts)}"
                  + ("   [has demo]" if self.versions(self.i) else ""), (80, 255, 255)),
                 (self.msg, (235, 235, 235)),
                 (f"L x {p[0]:5.1f} y {p[1]:6.1f} z {p[2]:4.1f}   R x {p[3]:5.1f} y {p[4]:6.1f} z {p[5]:4.1f} cm   jog {self.step_mm:.0f} mm", (235, 235, 235)),
                 (T.HELP[0], (150, 150, 150)), (T.HELP[1], (150, 150, 150)), (KEYS_HELP[0] + "   . hold   [ ] jog", (150, 150, 150))]
        for k, (s, c) in enumerate(lines):
            cv2.putText(pad, s[:95], (8, 18 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        at = np.isclose(self.ses.pose, self.ses.lo, atol=1e-6) | np.isclose(self.ses.pose, self.ses.hi, atol=1e-6)
        if at.any():
            cv2.putText(img, "at the training range: " + " ".join(m for m, f in zip("xL yL zL xR yR zR".split(), at) if f), (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
        return np.vstack([img, pad])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--run_cfg", default=str(CFG))
    ap.add_argument("--starts", default=str(RP.STARTS_DEMO))
    ap.add_argument("--data", default=str(RP.DATA), help="the dataset the starts are episodes of")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--start", type=int, default=None, help="begin at this start (default: the first without a demo)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--step_mm", type=float, default=5.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--script", default=None, help="headless: key ticks like 'w*10 .*3 v'")
    a = ap.parse_args()
    S = json.load(open(a.starts))
    from env.wm_core import WMSpec, WorldModelCore
    core = WorldModelCore.get(WMSpec.robotwin(a.ckpt, a.run_cfg, True), a.device)
    assert core.action_dim == 6, core.action_dim
    caches = {k: T.Cache(Path(a.data), k) for k in ("train", "val")}
    for s in S["starts"]:
        assert caches[s["split"]].meta[s["index"]]["id"] == s["episode"], s
    rec = Recorder(core, S["starts"], caches, Path(a.out), a.step_mm, Path(a.ckpt), a.redo, a.start)
    print(f"[bc] ckpt {a.ckpt}\n[bc] demos -> {rec.out}\n[bc] {rec.msg}\n[bc] {T.HELP[0]} | {T.HELP[1]} | {KEYS_HELP[0]}", flush=True)
    if a.script:
        t0, n = time.perf_counter(), 0
        for tok in a.script.split():
            tok, k = (tok.split("*") + ["1"])[:2]
            for _ in range(int(k)):
                ev = rec.tick(set(tok)); n += 1
                if ev not in ("idle", "step"):
                    rec.msg = ev; print(f"[bc] {ev}", flush=True)
            rec.release()
        cv2.imwrite(str(rec.out / "smoke.png"), rec.render())
        print(f"[bc] {n} ticks, {(time.perf_counter() - t0) / n * 1000:.0f} ms/tick")
        return 0
    from collect.teleop_ee8_wm import make_key_reader
    reader, win, dt = make_key_reader(), "YAM rope BC recording", 1.0 / a.hz
    try:
        while True:
            t0 = time.perf_counter()
            try:
                ev = rec.tick(reader.read())
            except Exception as e:                                  # keep the session (and the take) alive
                ev = f"ERROR {type(e).__name__}: {e}"
            if ev == "quit":
                break
            if ev not in ("idle", "step"):
                rec.msg = ev
                print(f"[bc] {ev}", flush=True)
            cv2.imshow(win, rec.render())
            cv2.waitKey(1)
            time.sleep(max(0.0, (0.02 if ev == "idle" else dt) - (time.perf_counter() - t0)))
    except KeyboardInterrupt:
        pass
    finally:
        if rec.dirty:
            print(f"[bc] unsaved take kept at {rec.save(autosave=True)}", flush=True)
        cv2.destroyAllWindows()
        print(f"[bc] {rec.n_done()}/{len(rec.starts)} starts have a demo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
