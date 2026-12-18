"""online_check.py (2026-12-16): does the detector as the RL env runs it (rope_detector.RopeDetector over ood/rope/judge_server.py: every
8 steps, 9 consecutive frames on one SAM3 canvas) give the same alarms as the offline detector v2 (detector_v2.py)?  Replays stored
episodes frame by frame through RopeDetector, 8 episodes at a time (as the 8 env threads) -> res/rl_fix/online_check.json + printed:
per source, episodes with an alarm online / offline, and their first alarm frames."""
import json, sys, threading, zarr
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/yiru/Documents/wt_rope_fix/rl/dice/yam_rope"); from rope_detector import RopeDetector
O = Path(__file__).resolve().parents[1]; OR = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216")
SOCK = "/tmp/claude-1000/rope_judge.sock"


def episodes(name):
    if name == "real_val":
        from imagecodecs.numcodecs import register_codecs; register_codecs()
        g = zarr.open("/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws/val/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]
        F = g["data"]["camera_0_color"]; st = np.r_[0, e[:-1]]; return [np.asarray(F[a:b]) for a, b in zip(st, e)]
    F = np.load(str(np.load(OR / f"res/masks/{name}.npz")["src"]))["frames"]; return list(F)


def run(name):
    E = episodes(name); first = [None] * len(E); which = [None] * len(E)

    def go(ids):
        d = RopeDetector(SOCK)
        for i in ids:
            d.reset(E[i][0])
            for f in E[i][1:]:
                r = d.step(f)
                if r and r["alarm"] and first[i] is None:
                    first[i] = r["at"]; which[i] = r["which"]
        d.close()
    th = [threading.Thread(target=go, args=(list(range(k, len(E), 8)),)) for k in range(8)]; [t.start() for t in th]; [t.join() for t in th]
    return first, which


if __name__ == "__main__":
    out = {}
    for n in sys.argv[1:]:
        first, which = run(n); out[n] = dict(first=first, which=which)
        print(f"{n:34s} online: episodes with an alarm {sum(x is not None for x in first)}/{len(first)}  "
              f"{[(i, x, w) for i, (x, w) in enumerate(zip(first, which)) if x is not None]}", flush=True)
    f = O / "res/rl_fix/online_check.json"; old = json.load(open(f)) if f.exists() else {}; old.update(out); json.dump(old, open(f, "w"))
