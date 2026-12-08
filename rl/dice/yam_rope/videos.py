#!/usr/bin/env python
"""videos.py (2026-12-01; user: "2k出来后，给我录制10个不同起点的rollout。放进12-04") -- videos of an evaluated rope RL checkpoint:
10 different starts (7 of the RL's training starts + 3 starts no demo used) from eval_rl.py's rollout (seed 0, max_q_min, run to the
cap 200, never ended early), each frame annotated with the step, the Robometer LoRA reading of the RL's own schedule (the tracker: a query
every 4 steps, 8-frame prefix clip; P = progress, S = success head) and the step where S first reached 0.90 (where the training episode
would have ended). Writes <out>/rollout_<start>.mp4 (one per start, 10 fps = real time, 384 px), <out>/grid.mp4 (all 10), <out>/strips.png
(9 frames per rollout) and <out>/readings.json.
usage (iws python): videos.py ROLLOUT.npz OUTDIR TAG   (the reward server's socket: $ROPE_RM_SOCK)"""
import json
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "external/dice-rl"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import cv2
import imageio.v2 as imageio
import numpy as np
from rl.reward.tracker import build_tracker  # noqa: E402
from rl.dice.yam_rope import paths as RP  # noqa: E402

STARTS = ["00", "03", "06", "09", "12", "15", "18", "u0", "u2", "u4"]   # 2 rows of 5 in grid.mp4
FR = RP.reward_cfg()

src, out, tag = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
out.mkdir(parents=True, exist_ok=True)
d = np.load(src); F, names, sets = d["frames"], [str(x) for x in d["start_name"]], [str(x) for x in d["start_set"]]
rm = build_tracker("foundation", FR, allowed=("foundation",))
read, cells_all = {}, {}
for nm in STARTS:
    i = names.index(nm); T = F.shape[1] - 1
    rm.reset(F[i, 0]); P, S, fire = [rm.progress], [rm.success_prob], -1
    for t in range(1, T + 1):
        _, info = rm.step(F[i, t], done=(t == T))
        P.append(rm.progress); S.append(rm.success_prob)
        if info["fr_queried"] and rm.rm_success and fire < 0:
            fire = t
    read[nm] = dict(set=sets[i], first_fire=fire, P_end=round(P[-1], 3), S_end=round(S[-1], 3))
    frames = []
    for t in range(T + 1):
        c = cv2.resize(F[i, t], (384, 384), interpolation=cv2.INTER_CUBIC).copy()
        bar = np.zeros((58, 384, 3), np.uint8)
        col = (80, 255, 80) if S[t] >= 0.9 else (255, 255, 255)
        cv2.putText(bar, f"start {nm} ({'train' if sets[i] == 'train' else 'unseen'})   step {t:3d}/{T}", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 0), 1, cv2.LINE_AA)
        cv2.putText(bar, f"Robometer  P {P[t]:.2f}  S {S[t]:.2f}" + (f"   S>=0.90 first at step {fire}" if 0 < fire <= t else ""), (6, 46),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 1, cv2.LINE_AA)
        frames.append(np.vstack([bar, c]))
    with imageio.get_writer(out / f"rollout_{nm}.mp4", fps=10, codec="libx264", quality=7, macro_block_size=2) as w:
        for f in frames:
            w.append_data(f)
    cells_all[nm] = frames
    print(f"[videos] {nm}: first S>=0.90 at step {fire}, end P {P[-1]:.2f} S {S[-1]:.2f}", flush=True)
T = F.shape[1] - 1
with imageio.get_writer(out / "grid.mp4", fps=10, codec="libx264", quality=7, macro_block_size=2) as w:
    for t in range(T + 1):
        cs = [cv2.resize(cells_all[nm][t], (256, 295)) for nm in STARTS]
        head = np.zeros((30, 256 * 5, 3), np.uint8)
        cv2.putText(head, f"rope DICE-RL {tag}, max_q_min, seed 0   step {t}/{T} (10 fps = real time)", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        w.append_data(np.vstack([head, np.hstack(cs[:5]), np.hstack(cs[5:])]))
rows = []
for nm in STARTS:
    ts = np.linspace(0, T, 9).astype(int)
    r = [cv2.resize(cells_all[nm][t], (192, 221))[:, :, ::-1] for t in ts]
    rows.append(np.hstack(r))
cv2.imwrite(str(out / "strips.png"), np.vstack(rows))
(out / "readings.json").write_text(json.dumps(dict(source=str(src), reward=FR, starts=read), indent=1) + "\n")
