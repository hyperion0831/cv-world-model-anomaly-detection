"""render_starts.py (2026-12-01) -- the BC start set of move_pillbottle_pad, rendered in RoboTwin.
User 12-01: "我要用这个ckpt来采集BC了，我希望在选取起点的时候randomization加在瓶子上，然后目标的蓝色垫子不变" + answers: pad fixed at the
corner near the arm (x -0.25, y -0.20), bottle 10-20 cm from the pad (inside the data range x [-0.28, -0.06], y [-0.22, -0.05]),
20 train + 5 held-out starts, warm-up frames newly rendered.
Each start = mpcollect's own episode set-up (forced scene: bottle model 1 at (bx, by), pad at (px, py); preroll through VIA to READY with
the gripper open, unrecorded) then the Recorder holds READY for N_HOLD frames (the data's ready starts also begin with a hold).
Bottle spots: 4000 uniform candidates in the ring, then 25 by farthest-point sampling (spread out); the 5 held-out = a fixed random 5.
-> <out>/episodes/startNN.h5 (Recorder format) + <out>/starts.json. bake_bank.py turns them into the 9-frame warm-up bank."""
import json, os, sys
from pathlib import Path
import numpy as np
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
os.environ["MP_OUT"] = str(OUT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mpcollect as C   # noqa: E402
M = C.M
PAD = (-0.25, -0.20); RX, RY = (-0.28, -0.06), (-0.22, -0.05); DMIN, DMAX = 0.10, 0.20; N, N_HELD, N_HOLD = 25, 5, 12
SEED0 = 95_000_000                                  # outside the data's seeds (93000000 + k, eval 93900000 + k)
rng = np.random.default_rng(20261201)
cand = np.stack([rng.uniform(*RX, 4000), rng.uniform(*RY, 4000)], 1)
d = np.hypot(cand[:, 0] - PAD[0], cand[:, 1] - PAD[1]); cand = cand[(d >= DMIN) & (d <= DMAX)]
pick = [int(np.argmax(np.hypot(cand[:, 0] - cand[:, 0].mean(), cand[:, 1] - cand[:, 1].mean())))]
while len(pick) < N:
    dd = np.min(np.hypot(cand[:, None, 0] - cand[None, pick, 0], cand[:, None, 1] - cand[None, pick, 1]), 1); pick.append(int(np.argmax(dd)))
spots = cand[pick]; held = set(rng.choice(N, N_HELD, replace=False).tolist())
C.L.rt_sim.boot(); args = M.load_args(); env = M.make_env(); ws = C.workspace(); rows = []
for i, (bx, by) in enumerate(spots):
    pose = [1, float(bx), float(by), PAD[0], PAD[1]]; seed = SEED0 + i
    h5p = OUT / "episodes" / f"start{i:02d}.h5"
    if h5p.exists():                                # CHANGED: a rerun after a render hang (watchdog) keeps the finished starts
        import h5py
        with h5py.File(h5p, "r") as h:
            rows.append(json.loads(h.attrs["meta"]))
        continue
    M.setup(env, args, seed, pose)
    drv = M.BiDriver(env); drv.reset(); quat = M.WRIST_DEFAULT
    start = ws.clip(np.array([C.SX * C.READY[0], C.READY[1], C.READY[2]]))
    r = dict(key=f"start{i:02d}", kind="bc_start", seed=seed, pose=pose, arm=M.WORK, split="heldout" if i in held else "train",
             start=dict(p=[round(float(v), 4) for v in start], how="ready", g=1.0))
    r["preroll"] = M.preroll(env, drv, quat, start, via=np.array([C.SX * C.VIA[0], C.VIA[1], C.VIA[2]]), g=1.0)
    r["bottle_moved_in_preroll_cm"] = round(float(np.linalg.norm(M.bottle_state(env)["p"][:2] - np.asarray(pose[1:3])) * 100), 2)
    rec = M.Recorder(env, drv, quat, ws)
    M.hold(rec, N_HOLD, "start")
    M.episode_meta(rec, env, r)
    r["pad_dist_cm"] = round(float(np.hypot(bx - PAD[0], by - PAD[1]) * 100), 1)
    r["standing"] = bool(C.standing(env))
    r["h5"] = rec.write_h5(h5p, r)
    rows.append(r); print(i, r["split"], f"bottle ({bx:+.3f}, {by:+.3f}) d {r['pad_dist_cm']} cm", "preroll", r["preroll"],
                          "moved", r["bottle_moved_in_preroll_cm"], "standing", C.standing(env), flush=True)
json.dump(rows, open(OUT / "starts.json", "w"), indent=1, default=float)
