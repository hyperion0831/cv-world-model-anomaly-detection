"""online.py (2026-12-06): the T-shape detector inside the PushT world-model env (rl/dice/wm_wrapper.py, env.specific.ood).

Every step, from SAM3's 128-px 0/1 mask of the T (the mask the reward's pose is read from):
  ENS    the mask -> VAE latent -> GRU of ood/mask_gru4.py (mean of 3 seeds, 3 rotations, the last 24 steps)
  RIGID  ood/rigid_check.py: how badly a rigid T explains the mask once the grippers may hide part of it
ALARM = ENS > 2.767 on 2 steps in a row (from the 6th step on)  or  RIGID > 0.02 on 3 steps in a row: the rule and thresholds of
ood/mask_eval4.py (outputs/diagnostics/ood_mask_gru4_20261206/eval4.log).

mode "log"  arm B: alarms are only recorded, training does not see them
mode "end"  arm C: an alarm ends the episode as a failure with reward `penalty`, also when the T is in the goal at that step.
            penalty -500 ~ a whole episode (400 steps) with the T left at the start: 100 chunks x 4 x -2.06, gamma 0.99 per chunk = -522. Every other
            reward is negative too, so a small penalty would make breaking the T a way OUT of a bad episode.

log_dir/episodes.jsonl  one line per finished episode; log_dir/alarms/*.npz  the 24 frames and masks before an alarm (the first 200, then 1 in 20)."""
from __future__ import annotations

import json
import sys
import threading
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

W = 24                                            # the GRU's window (steps)
THR = {"ENS": 2.767284631729126, "RIGID": 0.02}
NEED = {"ENS": 2, "RIGID": 3}                     # steps in a row over the threshold
FROM = {"ENS": 5, "RIGID": 2}                     # first step (0-based) that may alarm
ROT = (0.6, 2.2, 4.0)                             # mask_gru4.Det's three rotations
_DET = None
_LOCK = threading.Lock()
_N = {"alarms": 0}


class Detector:
    """The networks and templates, once per process. Same numbers as mask_gru4.Det.score / rigid_check.check, one step of n envs at a time."""

    def __init__(self):
        import ood.mask_gru as g, ood.mask_gru3 as g3, ood.mask_gru4 as m4, ood.rigid_check as rc
        self.g, self.g3, self.rc, self.dev = g, g3, rc, g.dev
        self.ae = m4.get_ae()
        self.nets = []
        for k in (0, 1, 2):
            net = g3.Clf().to(self.dev).eval()
            net.load_state_dict(torch.load(m4.weight(f"clf_s{k}.pt"), weights_only=True))
            self.nets.append(net)
        self.tD, self.tE = rc.tD.flatten(1).T, rc.tE.flatten(1).T     # (4096, templates)
        self.sE, self.area = rc.sE, torch.from_numpy(rc.AREA).float().to(self.dev)

    @torch.no_grad()
    def features(self, masks: np.ndarray) -> torch.Tensor:
        """(n,128,128) 0/1 -> (n, 3 rotations, FD) the GRU's per-step input"""
        g = self.g
        x, c = g.small(np.packbits(masks, axis=-1))
        x = torch.from_numpy(x).to(self.dev).float() / 255
        c = torch.from_numpy(c).to(self.dev)
        cx, cy = g.centre(x)
        one, out = torch.ones(len(x), device=self.dev), []
        for r in ROT:
            R = one * r
            y = (g.warp(x, R, one, one, cx, cy) > .5).float()
            d = c - 64
            k = 64 + torch.stack([torch.cos(R) * d[:, 0] - torch.sin(R) * d[:, 1], torch.sin(R) * d[:, 0] + torch.cos(R) * d[:, 1]], -1)
            y, k = g.recentre(y, k)
            out.append(self.g3.fvec(self.ae, y, k))
        return torch.stack(out, 1)

    @torch.no_grad()
    def ens(self, hists: list) -> np.ndarray:
        """per env the features so far (a list of (3, FD)) -> ENS of the last step; shorter than W = the first step repeated"""
        w = torch.stack([torch.stack(([h[0]] * W + list(h))[-W:], 1) for h in hists])          # (n, 3, W, FD)
        n = len(w)
        o = [net(w.flatten(0, 1))[:, -1].view(n, 3).mean(1) for net in self.nets]
        return torch.stack(o).mean(0).cpu().numpy()

    @torch.no_grad()
    def rigid(self, frames: np.ndarray, masks: np.ndarray) -> np.ndarray:
        """rigid_check.check()["score"], all 169 shifts in one product"""
        rc, P, S = self.rc, 40, self.rc.SH
        m = masks.astype(np.uint8)
        gr = np.stack([rc.gripper(np.ascontiguousarray(f)) for f in frames])
        c = np.array([(np.nonzero(x)[0].mean(), np.nonzero(x)[1].mean()) if x.sum() > 30 else (64, 64) for x in m]).round().astype(int)

        def patches(a):                           # (n, shifts, 4096) uint8 windows, dy outer, dx inner
            q = np.pad(a, ((0, 0), (P, P), (P, P)))
            big = np.stack([q[i, cy + P - 32 - S:cy + P + 32 + S, cx + P - 32 - S:cx + P + 32 + S] for i, (cy, cx) in enumerate(c)])
            t = torch.from_numpy(big).float().to(self.dev)
            return t.unfold(1, 64, 1).unfold(2, 64, 1).flatten(1, 2).flatten(2)

        tot = torch.from_numpy(m.reshape(len(m), -1).sum(1)).float().to(self.dev)
        s = (tot[:, None, None] - patches(m) @ self.tD) + (self.sE[None, None] - patches(np.maximum(m, gr)) @ self.tE)
        v, k = s.min(2)
        b, i = v.min(1)
        return (b / self.area[k.gather(1, i[:, None])[:, 0]]).cpu().numpy()


def detector() -> Detector:
    global _DET
    if _DET is None:
        _DET = Detector()
    return _DET


class Monitor:
    """One per env: the running episode's scores, the alarm rule, the log."""

    def __init__(self, mode: str = "log", penalty: float = -500.0, log_dir: str | None = None, keep: int = W):
        if mode not in ("log", "end"):
            raise ValueError(f"env.specific.ood.mode={mode!r}: log | end")
        self.mode, self.penalty, self.keep = mode, float(penalty), int(keep)
        self.dir = Path(str(log_dir)) if log_dir else None
        if self.dir:
            (self.dir / "alarms").mkdir(parents=True, exist_ok=True)
        detector()
        self.reset(-1)

    def reset(self, idx: int) -> None:
        self.start, self.feat, self.last = int(idx), deque(maxlen=W), deque(maxlen=self.keep)
        self.s = {"ENS": [], "RIGID": []}
        self.alarm = None                         # (step, which) of the episode's first alarm

    @staticmethod
    @torch.no_grad()
    def run(reqs: list) -> list:
        """[(monitor, frame uint8, mask 0/1)] of one step -> [(ENS, RIGID)]; a rl/dice/wm_batch.py runner"""
        det = detector()
        fr, mk = np.stack([r[1] for r in reqs]), np.stack([r[2] for r in reqs])
        f = det.features(mk)
        for (mon, frame, mask), x in zip(reqs, f):
            mon.feat.append(x)
            mon.last.append((frame, mask))
        return list(zip(det.ens([r[0].feat for r in reqs]), det.rigid(fr, mk)))

    def over(self) -> str | None:
        for k in ("ENS", "RIGID"):
            v, n = self.s[k], NEED[k]
            if len(v) - 1 >= max(FROM[k], n - 1) and min(v[-n:]) > THR[k]:
                return k
        return None

    def judge(self, scores, reward: float, success: bool, info: dict, cap_hit: bool):
        for k, v in zip(("ENS", "RIGID"), scores):
            self.s[k].append(float(v))
        t = len(self.s["ENS"])                    # steps so far
        first = None
        if self.alarm is None:
            first = self.over()
            if first:
                self.alarm = (t, first)
        end = self.mode == "end" and first is not None
        in_goal = bool(success)
        if end:
            reward, success = self.penalty, False
            info["ood_end"] = True
        info.update(ood_ens=self.s["ENS"][-1], ood_rigid=self.s["RIGID"][-1], ood_alarm=self.alarm is not None, success=bool(success))
        if self.dir:
            if first:
                self._dump(t, first, in_goal)
            if success or cap_hit or end:
                self._line(t, bool(success), in_goal)
        return reward, success, info

    def _line(self, t: int, success: bool, in_goal: bool) -> None:
        r = dict(time=round(time.time(), 1), start=self.start, steps=t, success=success, in_goal=in_goal, alarm=self.alarm,
                 ens_max=round(max(self.s["ENS"]), 3), rigid_max=round(max(self.s["RIGID"]), 4))
        with _LOCK, open(self.dir / "episodes.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")

    def _dump(self, t: int, which: str, in_goal: bool) -> None:
        with _LOCK:
            _N["alarms"] += 1
            n = _N["alarms"]
        if n <= 200 or n % 20 == 0:
            np.savez_compressed(self.dir / "alarms" / f"a{n:06d}_start{self.start:02d}_step{t:03d}_{which}.npz",
                                frames=np.stack([x[0] for x in self.last]), masks=np.packbits(np.stack([x[1] for x in self.last]), axis=-1),
                                ens=np.array(self.s["ENS"], np.float32), rigid=np.array(self.s["RIGID"], np.float32), in_goal=in_goal)


__all__ = ["Detector", "Monitor", "detector", "THR", "NEED", "W"]
