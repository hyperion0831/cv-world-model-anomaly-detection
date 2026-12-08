#!/usr/bin/env python
"""relabel.py (2026-11-30) -- the rope BC dataset (convert_bc.py: rows k hold the observation BEFORE action k, row 0 = the last
real warm-up frame; final_images = the frame after the last action) with the RL's own reward: the rewards of every row from the SAME
tracker class the env uses (rl/reward/tracker.FoundationRewardTracker via build_tracker, the task's foundation_reward settings) against the
same server (rm_server.sh), on the env's schedule (reset on o_0, one step per row, a query every 4 steps and on the last row, level form); when the success
head fires on row i before the end, the episode is cut after row i (the online env ends the episode there). The last kept row is
terminal. Other arrays are sliced along; the other files copied; relabel.json records settings and per-episode results.
The reward settings are the task file's (rl/dice/cfg/finetune/task/yam_rope.yaml, read by paths.reward_cfg).
usage (iws python): relabel.py --src DIR --out DIR [--socket S]
   the run of record: --src $ROPE_BC_DIR/data/yam_rope_bc20_top_d10 --out $ROPE_RL_DIR/data/yam_rope_bc20_rm090_d10"""
import argparse, json, shutil
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
for _p in (str(REPO / "external/dice-rl"), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import numpy as np
from rl.reward.tracker import build_tracker  # noqa: E402
from rl.dice.yam_rope import paths as RP  # noqa: E402

PER_EP = ("traj_lengths", "final_images", "final_states")

ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--socket", default=RP.RM_SOCK)
a = ap.parse_args()
FR = RP.reward_cfg(a.socket); FR.pop("socket")
src, out = Path(a.src), Path(a.out); out.mkdir(parents=True, exist_ok=False)
d = dict(np.load(src / "train.npz"))
L = d["traj_lengths"].astype(int); starts = np.concatenate([[0], np.cumsum(L)[:-1]])
rm = build_tracker("foundation", dict(FR, socket=a.socket), allowed=("foundation",))
keep_rows, new_L, rew, term, fin_i, fin_s, eps = [], [], np.zeros(len(d["actions"]), np.float32), [], [], [], []
hwc = lambda x: np.ascontiguousarray(np.asarray(x, np.uint8).transpose(1, 2, 0))
for e, (s, n) in enumerate(zip(starts, L)):
    frames = [hwc(d["images"][s + i]) for i in range(n)] + [hwc(d["final_images"][e])]
    rm.reset(frames[0]); p0 = rm.progress
    head, q = -1, []
    for i in range(n):
        r, info = rm.step(frames[i + 1], done=(i == n - 1))
        rew[s + i] = r
        if info["fr_queried"]:
            q.append([i, round(rm.progress, 3), round(rm.success_prob, 3)])
        if info["fr_queried"] and rm.rm_success:
            head = i
            break
    k = (head + 1) if head >= 0 else n
    keep_rows.extend(range(s, s + k)); new_L.append(k)
    t = np.zeros(k, np.float32); t[-1] = 1.0; term.append(t)
    fin_i.append(d["final_images"][e] if k == n else d["images"][s + k]); fin_s.append(d["final_states"][e] if k == n else d["states"][s + k])
    eps.append(dict(ep=e, rows=int(n), kept=int(k), head_row=int(head), p0=round(p0, 3), last=q[-1] if q else None, reward_sum=round(float(rew[s:s + k].sum()), 2)))
    print(f"[relabel] ep {e:2d}: {n} rows -> {k}, P0 {p0:.3f}, last P/S {q[-1][1:] if q else None}, head row {head}", flush=True)
idx = np.asarray(keep_rows)
o = {k: (v[idx] if len(v) == len(d["actions"]) and k not in PER_EP else v) for k, v in d.items()}
o.update(rewards=rew[idx], terminals=np.concatenate(term), traj_lengths=np.asarray(new_L, np.int64), final_images=np.stack(fin_i),
         final_states=np.stack(fin_s))
np.savez_compressed(out / "train.npz", **o)
for f in src.iterdir():
    if f.name != "train.npz":
        shutil.copy2(f, out / f.name)
(out / "relabel.json").write_text(json.dumps(dict(source=str(src), foundation_reward=FR, server=a.socket, head="truncate",
                                                  rows_in=int(L.sum()), rows_out=int(len(idx)), episodes=eps), indent=1) + "\n")
print(f"[relabel] {len(L)} episodes, {int(L.sum())} rows -> {len(idx)}; fired {sum(x['head_row'] >= 0 for x in eps)}/{len(L)}")
