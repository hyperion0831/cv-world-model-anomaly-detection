"""rm_score.py (2026-12-16): the rope reward model's progress P and success S at EVERY query of every episode, exactly as the RL env reads it
(rl/reward/tracker.py: a query at t = 0 and every 4 steps, clip = 8 frames spread uniformly over the prefix 0..t, task text of yam_rope.yaml).
score.py of the RL only kept the first fire; here the whole curve is kept, so other success rules can be tried offline.
-> res/rm/<source>.npz  S (E,Q) P (E,Q) qt (Q,) ep_len (E,)   sources: the same names as ood_rope_20261216/res/masks + real_val / real_train.
~/venvs/sam3_est python code/rm_score.py [name substrings]   (server: ROPE_RM_SOCK)"""
import glob, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/yiru/Documents/interactive_world_sim")
from rl.reward.protocol import FoundationRewardClient  # noqa: E402
TASK = "use both arms to insert the blue rope into the two black clips on the table"
O = Path(__file__).resolve().parents[1] / "res/rm"; O.mkdir(parents=True, exist_ok=True)
EV = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval")
RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"
RUNS = ("noebm_s43_1201-202346", "noebm_s44_1202-140027", "ebm_matched_lam3_s42_1201-025855")


def prefix_idx(n, w=8):
    return np.arange(n) if n <= w else np.unique(np.round(np.linspace(0, n - 1, w)).astype(int))


def sources():
    yield "bc_base_s0", lambda: dream(EV / "bc_base_s0.npz")
    yield "bc_base_s1", lambda: dream(EV / "bc_base_s1.npz")
    order = [2000, 10000, 20000]                                  # the checkpoints of the labelled windows first, then the real data, then the rest
    for st in order:
        for run in RUNS:
            yield f"{run.split('_1')[0]}_step{st}_s0", (lambda r=run, s=st: dream(EV / f"yam_rope_bc2000_bcw2.5_{r}/step_{s}_s0.npz"))
    yield "real_val", lambda: real("val")
    yield "real_train", lambda: real("train")
    for st in [s for s in range(2000, 20001, 2000) if s not in order]:
        for run in RUNS:
            yield f"{run.split('_1')[0]}_step{st}_s0", (lambda r=run, s=st: dream(EV / f"yam_rope_bc2000_bcw2.5_{r}/step_{s}_s0.npz"))


def dream(f):
    return list(np.load(f)["frames"])


def real(sp):
    import zarr
    from imagecodecs.numcodecs import register_codecs; register_codecs()
    g = zarr.open(f"{RD}/{sp}/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]; F = g["data"]["camera_0_color"][:]
    return [F[a:b] for a, b in zip(np.r_[0, e[:-1]], e)]


if __name__ == "__main__":
    cl = FoundationRewardClient(os.environ.get("ROPE_RM_SOCK", "/tmp/claude-1000/rm_rope_fix.sock"), request_timeout=3600)
    only = sys.argv[1:]
    for name, get in sources():
        if (only and not any(o in name for o in only)) or (O / f"{name}.npz").exists():
            continue
        t0 = time.time(); eps = get(); T = max(len(e) for e in eps); qt = np.arange(0, T, 4)
        S = np.full((len(eps), len(qt) + 1), np.nan, np.float32); P = S.copy()
        for i, fr in enumerate(eps):
            ts = sorted(set(list(range(0, len(fr), 4)) + [len(fr) - 1]))   # the env also queries at the last step
            res = cl.score([(fr[prefix_idx(t + 1)], TASK) for t in ts])
            for j, (t, r) in enumerate(zip(ts, res)):
                k = t // 4 if t % 4 == 0 else len(qt)
                S[i, k], P[i, k] = float(r["success"][-1]), float(r["progress"][-1])
        np.savez_compressed(O / f"{name}.npz", S=S, P=P, qt=np.r_[qt, -1], ep_len=np.array([len(e) for e in eps]))
        fire = [(np.nonzero(s[:-1] >= .9)[0][:1] * 4).tolist() for s in S]
        print(name, len(eps), "eps", f"{time.time() - t0:.0f} s", "fired", sum(bool(f) for f in fire), flush=True)
