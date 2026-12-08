#!/usr/bin/env python
"""record_mp_bc.py -- record BC demos by keyboard teleop of the move_pillbottle_pad world model from the 20 train starts of bank.npz
(outputs/mp/bc_starts: pad fixed at x -25 y -20 cm, bottle 10-20 cm away, arm at READY with the gripper open; 9 real RoboTwin frames each).
= collect/record_yam_bc.py (YAM rope) with the mp model, keys and 4-d action of collect/teleop_mp_wm.py (imported).

    bash run_record_mp_bc.sh                                      interactive (needs a display)
    bash run_record_mp_bc.sh --script "f*6 c*8 r*4 v" --out /tmp/mp_bc_smoke      headless

One recorded step per tick with a jog key or "." held (10 Hz, as the data); an idle tick records nothing.
    arm   w / s  away / toward   a / d  screen left / right   r / f  up / down     gripper  o open  c close   . hold   [ ] jog size
    v  save this demo and go to the next start without one      x  scrap, restart this start      n / b  next / previous start
    q  quit (n / b are refused while there are unsaved steps: v or x first; an unsaved take is kept in <out>/autosave/ on quit)
Files: <out>/startNN_v<k>.hdf5 = /action (T,4) float32 [x y z g] (left link6, world m; gripper 1 open), /obs/images/head_camera
(T,128,128,3) uint8; the first 9 rows are the real warm-up. A second take of a start is a new version (use the newest). Starts that
already have a demo are skipped at launch. --heldout records on the 5 held-out starts instead (evaluation only, normally not used)."""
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

R = Path(__file__).resolve().parents[1]
for p in (str(R), str(R / "collect")):
    if p not in sys.path:
        sys.path.insert(0, p)
import teleop_mp_wm as T   # noqa: E402  (Session, KEYS, G_STEP, help_lines)

from rl.dice.mp import paths as MPP   # noqa: E402

HERE, CKPT, CFG, OUT = MPP.STARTS, MPP.WM_CKPT, MPP.WM_CFG, MPP.DEMOS
KEYS_HELP = "v save + next   x scrap + restart   n/b next/prev start   q quit"
# CHANGED (12-03; diagnostics/mp_demo_grip_20261203: demos replayed in physics succeed only with the hand within ~1.5 cm of the bottle centre
# in y at the close): the scripted expert's grasp spot = (bx, by - 1 cm), link6 z 99.7 cm (median of 150 plain_success episodes).
SPOT_DY, SPOT_Z = 0.01, 0.997


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


class Bank:
    """bank.npz / bank.json of bake_bank.py, with the Cache interface teleop_mp_wm.Session uses (read(i, n) -> frames, act, meta)."""

    def __init__(self, d: Path, split: str):
        z = np.load(d / "bank.npz"); info = json.load(open(d / "bank.json"))
        self.rows = [r for r in info["starts"] if r["split"] == split]
        self.F, self.A = z["frames"], z["act"]

    def __len__(self):
        return len(self.rows)

    def read(self, i: int, n: int):
        r = self.rows[i]; s = r["start"]
        assert n == self.F.shape[1], (n, self.F.shape)
        return self.F[s], self.A[s].astype(np.float64), dict(r, kind=f"BC start {s:02d}")


class Recorder:
    def __init__(self, core, bank: Bank, out: Path, step_mm: float, ckpt: Path, redo: bool, first: int | None,
                 show_spot: bool = False):   # CHANGED (12-03): show_spot
        self.core, self.bank, self.out, self.step_mm = core, bank, out, step_mm
        self.show_spot = show_spot
        self.ckpt, self.ck_sha = ckpt, sha256(ckpt)
        out.mkdir(parents=True, exist_ok=True)
        todo = [j for j in range(len(bank)) if redo or not self.versions(j)]
        self.i = first if first is not None else (todo[0] if todo else 0)
        self._prev: set = set()
        self.msg = ""
        self.reset()

    def sid(self, j: int) -> int:
        return self.bank.rows[j]["start"]

    def versions(self, j: int) -> list:
        return sorted(self.out.glob(f"start{self.sid(j):02d}_v*.hdf5"))

    def n_done(self) -> int:
        return sum(bool(self.versions(j)) for j in range(len(self.bank)))

    def reset(self) -> None:
        self.take = len(self.versions(self.i))
        self.ses = T.Session(self.core, self.bank, self.i, self.step_mm, seed=self.sid(self.i) * 100 + self.take)
        fr, act, _ = self.bank.read(self.i, self.ses.W)
        self.frames = [f.copy() for f in fr]
        self.acts = [a.astype(np.float32) for a in act]
        self.dirty = False
        r = self.bank.rows[self.i]
        self.msg = (f"start {self.sid(self.i):02d} (bottle {r['pad_dist_cm']} cm from the pad), take {self.take}; "
                    f"{self.n_done()}/{len(self.bank)} starts have a demo")

    def save(self, autosave: bool = False) -> Path:
        r = self.bank.rows[self.i]
        d = self.out / "autosave" if autosave else self.out
        d.mkdir(parents=True, exist_ok=True)
        path = d / f"start{self.sid(self.i):02d}_v{self.take}{time.strftime('_%m%d-%H%M%S') if autosave else ''}.hdf5"
        assert not path.exists(), path
        with h5py.File(path, "w") as f:
            f.create_dataset("action", data=np.stack(self.acts))
            f.create_group("obs").create_group("images").create_dataset("head_camera", data=np.stack(self.frames), chunks=(1, 128, 128, 3),
                                                                         compression="gzip")
            f.attrs.update(action_layout="x y z g: left arm link6 (world, m) + gripper (1 open), the world model's action",
                           warm_frames=self.ses.W, start=r["start"], split=r["split"], bottle=r["bottle"], pad=r["pad"],
                           collector="keyboard_mp_wm", wm_ckpt=str(self.ckpt), wm_ckpt_sha256=self.ck_sha, seed=self.ses.seed, hz=10.0)
        self.dirty = False
        return path

    def goto(self, step: int) -> None:
        self.i = (self.i + step) % len(self.bank)
        self.reset()

    def release(self) -> None:
        self._prev = set()

    def tick(self, keys) -> str:
        keys = {k.lower() if len(k) == 1 else k for k in keys if isinstance(k, str)}
        pressed, self._prev = keys - self._prev, keys
        quit_now = "q" in pressed or "Key.esc" in pressed
        if quit_now and not ("v" in pressed and self.dirty):
            return "quit"
        if "v" in pressed:          # CHANGED (12-01 18:5x): v before q -- a v and a q read in the same tick used to quit unsaved (autosave)
            if not self.dirty:
                return "REFUSED: nothing new to save"
            n = len(self.frames) - self.ses.W
            p = self.save()
            if quit_now:
                return "quit"
            left = [j for j in range(len(self.bank)) if not self.versions(j)]
            if left:
                later = [j for j in left if j > self.i]
                self.i = (later or left)[0]
                self.reset()
                return f"saved {p.name} ({n} steps); next start {self.sid(self.i):02d}; {self.n_done()}/{len(self.bank)} done"
            self.reset()
            return f"saved {p.name} ({n} steps); ALL {len(self.bank)} starts have a demo"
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
        delta = np.zeros(4)
        for k in keys & set(T.KEYS):
            d, sgn = T.KEYS[k]
            delta[d] += sgn * (T.G_STEP if d == 3 else self.step_mm / 1000.0)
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
        p = self.ses.pose
        lines = [(f"start {self.sid(self.i):02d}   recorded {n} steps ({n / 10:.1f} s)   demos {self.n_done()}/{len(self.bank)}"
                  + ("   [has demo]" if self.versions(self.i) else ""), (80, 255, 255)),
                 (self.msg, (235, 235, 235)),
                 (f"left arm  x {p[0] * 100:6.1f}  y {p[1] * 100:6.1f}  z {p[2] * 100:6.1f} cm   gripper {p[3]:.2f} "
                  f"({'open' if p[3] > 0.5 else 'closed'})   jog {self.step_mm:.0f} mm", (235, 235, 235)),
                 *[(s, (150, 150, 150)) for s in T.help_lines()], (KEYS_HELP, (150, 150, 150))]
        if self.show_spot:   # CHANGED (12-03): the hand vs the scripted expert's grasp spot (bottle START position: valid before the grasp)
            bx, by = self.bank.rows[self.i]["bottle"]
            dx, dy, dz = (p[0] - bx) * 100, (p[1] - (by - SPOT_DY)) * 100, (p[2] - SPOT_Z) * 100
            ok = abs(dx) <= 1.5 and abs(dy) <= 1.5
            hint = " ".join(k for k in ("a" if dx > 1.5 else "d" if dx < -1.5 else "", "s" if dy > 1.5 else "w" if dy < -1.5 else "") if k)
            lines.insert(3, (f"hand - grasp spot: dx {dx:+5.1f}  dy {dy:+5.1f}  dz {dz:+5.1f} cm   "
                             + ("centred (within 1.5 cm)" if ok else f"off centre: press {hint}"), (80, 255, 80) if ok else (0, 140, 255)))
            pad = np.full((162, size, 3), 24, np.uint8)
        for k, (s, c) in enumerate(lines):
            cv2.putText(pad, s[:100], (8, 18 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
        at = (np.isclose(p, self.ses.lo, atol=1e-6) | np.isclose(p, self.ses.hi, atol=1e-6))[:3]
        if at.any():
            cv2.putText(img, "at the training range: " + " ".join(T.NAMES[i] for i in range(3) if at[i]), (8, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2, cv2.LINE_AA)
        return np.vstack([img, pad])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--run_cfg", default=str(CFG))
    ap.add_argument("--bank", default=str(HERE))
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--heldout", action="store_true", help="record on the 5 held-out starts (normally only for evaluation)")
    ap.add_argument("--start", type=int, default=None, help="begin at this position in the start list (default: the first without a demo)")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--step_mm", type=float, default=5.0)
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--script", default=None, help="headless: key ticks like 'f*6 c*8 v'")
    ap.add_argument("--show_spot", action="store_true", help="CHANGED (12-03): show the hand's offset from the expert grasp spot (default off)")
    a = ap.parse_args()
    from env.wm_core import WMSpec, WorldModelCore
    core = WorldModelCore.get(WMSpec.robotwin(a.ckpt, a.run_cfg, True), a.device)
    assert core.action_dim == 4, core.action_dim
    bank = Bank(Path(a.bank), "heldout" if a.heldout else "train")
    rec = Recorder(core, bank, Path(a.out), a.step_mm, Path(a.ckpt), a.redo, a.start, show_spot=a.show_spot)
    print(f"[bc] ckpt {a.ckpt}\n[bc] {len(bank)} starts ({'held-out' if a.heldout else 'train'}), demos -> {rec.out}\n[bc] {rec.msg}\n[bc] "
          + " | ".join(T.help_lines()) + f" | {KEYS_HELP}", flush=True)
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
    reader, win, dt = make_key_reader(), "move_pillbottle_pad BC recording", 1.0 / a.hz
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
        print(f"[bc] {rec.n_done()}/{len(rec.bank)} starts have a demo")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
