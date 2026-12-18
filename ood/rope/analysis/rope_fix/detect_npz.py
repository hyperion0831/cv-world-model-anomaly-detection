"""detect_npz.py (2026-12-16): detector v2 on evaluated rollouts, with the SAME measuring code the RL env uses (ood/rope/judge_server.py
Judge.measure: SAM3 on canvases of 9 consecutive frames of one episode) and the same rule (rope_detector.py thresholds; two consecutive
frames over the line, from frame 2 on), but on EVERY frame pair of the episode (offline, like detector_v2.py).
usage (SAM3 python): detect_npz.py NAME=path/to/eval.npz [...]   -> res/det/<NAME>.npz: area, conn, drift (E, T+1) signals;
first (E,) first alarm frame (-1 none), which (E, 3) first alarm frame per signal, last (E,) alarm on the last frame pair"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/yiru/Documents/iws_dice/ood/rope"); sys.path.insert(0, "/home/yiru/Documents/wt_rope_fix/rl/dice/yam_rope")
import judge_server as J
from rope_detector import THR
O = Path(__file__).resolve().parents[1] / "res/det"; O.mkdir(exist_ok=True)
NAMES = ("area", "conn", "drift")


def signals(m):
    area, conn, cy = m["area"].astype(float), m["conn"].astype(float), m["cy"].astype(float)
    ref = max(float(np.median(area[:5])), 1.0)
    with np.errstate(all="ignore"):
        cref = np.nanmedian(cy[:3], 0); dy = np.abs(cy - cref[None])
    return {"area": 1 - area / ref, "conn": conn, "drift": np.where(np.isnan(dy), 0, dy).max(1)}


def first(s, thr):
    p = np.minimum(s[:-1], s[1:]); p[:2] = 0; k = np.nonzero(p > thr)[0]; return int(k[0]) if len(k) else -1


if __name__ == "__main__":
    judge = None
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1); out = O / f"{name}.npz"
        if out.exists(): continue
        judge = judge or J.Judge(); F = np.load(path)["frames"]; S = {k: [] for k in NAMES}; fa, wh, last = [], [], []
        for ep in F:
            sig = signals(judge.measure(ep))
            for k in NAMES: S[k].append(sig[k])
            fs = [first(sig[k], THR[k]) for k in NAMES]; wh.append(fs); hits = [f for f in fs if f >= 0]; fa.append(min(hits) if hits else -1)
            last.append(any(min(sig[k][-2], sig[k][-1]) > THR[k] for k in NAMES))
        np.savez_compressed(out, **{k: np.array(v, np.float32) for k, v in S.items()}, first=np.array(fa), which=np.array(wh), last=np.array(last))
        print(f"{name}: episodes with an alarm {sum(x >= 0 for x in fa)}/{len(fa)}, on the last frame {sum(last)}", flush=True)
