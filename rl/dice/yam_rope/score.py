#!/usr/bin/env python
"""score.py (2026-11-30) -- score eval_rl.py rollouts: (1) the RL's own reward reader, exactly as the env reads it
(rl/reward/tracker FoundationRewardTracker: reset on frame 0, one step per frame, a query every 4 steps and at the end, 8-frame prefix clips,
the rope LoRA server of rm_server.sh, the task file's settings: threshold 0.90): first_fire = the first step the head is >= 0.90 (where the RL episode would have
ended), and the head / progress at the end (does the rope stay); (2) an INDEPENDENT cheap check on the last frame, the rope-height rule
(the rope beside each clamp at the slot height: left y 50-61, right 59-71 of 128 px; agrees with the labellers on 85.8% of cells, it
counts a rope lying across a clamp at slot height as seated). -> <npz>.score.json; prints success counts (train starts 0-19 / unseen u0-u4).
usage (iws python): score.py X.npz [...]   (the server's socket: $ROPE_RM_SOCK)"""
import json
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "external/dice-rl"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cv2
import numpy as np
from rl.reward.tracker import build_tracker  # noqa: E402
from rl.dice.yam_rope import paths as RP  # noqa: E402

FR = RP.reward_cfg()
RG = dict(left=(50, 61), right=(59, 71))
CX, DX = dict(left=53, right=83), 7


def rope_y(f):
    """Rope height where it passes each clamp, 128 px: blue pixels (HSV hue 95-125, sat >= 90, val >= 60). The clamp itself can hide the
    rope, so y is read just OUTSIDE the clamp, in two 3-px column strips left and right of it (centre -+ 7), and averaged (clamp centres:
    left x = 53, right x = 83 = raw 266 / 415 of the 640 px frame). nan = no rope at either side."""
    h = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2HSV)
    m = (h[..., 0] >= 95) & (h[..., 0] <= 125) & (h[..., 1] >= 90) & (h[..., 2] >= 60)
    out = []
    for k in ("left", "right"):
        side = []
        for x in (CX[k] - DX, CX[k] + DX):
            ys = np.nonzero(m[10:120, x - 1:x + 2])[0] + 10
            if len(ys) >= 2:
                side.append(float(ys.mean()))
        out.append(float(np.mean(side)) if len(side) == 2 else np.nan)
    return out


def rule(f):
    yl, yr = rope_y(f)
    return bool(yl is not None and RG["left"][0] <= yl <= RG["left"][1] and yr is not None and RG["right"][0] <= yr <= RG["right"][1])


rm = build_tracker("foundation", FR, allowed=("foundation",))
for p in map(Path, sys.argv[1:]):
    d = np.load(p); F, names, sets = d["frames"], d["start_name"], d["start_set"]; meta = json.loads(str(d["meta"]))
    eps = []
    for i in range(len(F)):
        rm.reset(F[i, 0]); fire = -1; T = F.shape[1] - 1
        for t in range(1, T + 1):
            _, info = rm.step(F[i, t], done=(t == T))
            if info["fr_queried"] and rm.rm_success and fire < 0:
                fire = t
        eps.append(dict(name=str(names[i]), set=str(sets[i]), first_fire=fire, P_end=round(rm.progress, 3), S_end=round(rm.success_prob, 3),
                        head_end=bool(rm.rm_success), rule_end=rule(F[i, -1])))
    summ = {}
    for s in ("train", "eval", "all"):
        e = [x for x in eps if s == "all" or x["set"] == s]
        ff = [x["first_fire"] for x in e if x["first_fire"] > 0]
        summ[s] = dict(n=len(e), fired=len(ff), head_end=sum(x["head_end"] for x in e), rule_end=sum(x["rule_end"] for x in e),
                       first_fire_median=float(np.median(ff)) if ff else None)
    res = dict(meta=meta, reward=FR, summary=summ, episodes=eps)
    p.with_suffix(".score.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"[score] {p.name} ({meta['strategy']}, step {meta['step']}, seed {meta['seed']}): " +
          " | ".join(f"{s} fired {v['fired']}/{v['n']} head@end {v['head_end']} rule@end {v['rule_end']} first-fire med {v['first_fire_median']}"
                     for s, v in summ.items()), flush=True)
