"""energy_at_squeeze.py (2026-12-18): does the ASM energy gap max(0, E_exec - E_bc) of energy-guided RL rise when the T is squeezed?
On the 264 recorded PushT dreams of "Stay in Your Comfort Zone" (interactive_world_sim/outputs/12-17/comfort_zone_pusht/pusht: BC, lambda 0, lambda 10, 88 each;
squeeze = their rule-based label, meta.json squeezed / squeeze_t_first). User 12-18: follow that paper's narrative and compare how we patch the holes.
Run with any python that has numpy.  -> stdout (energy_at_squeeze.txt)"""
import json, glob, numpy as np
from pathlib import Path
R = Path("/home/yiru/Documents/interactive_world_sim/outputs/12-17/comfort_zone_pusht/pusht")
rows = []
for m in sorted(R.glob("*/*/*/*/meta.json")):
    meta = json.loads(m.read_text()); p = np.load(m.parent / "policy_log.npz")
    cs = p["chunk_start"].astype(bool); gap = np.maximum(0, p["E_exec"] - p["E_bc"])
    fs = meta.get("first_success_step"); fs = 400 if fs is None or fs < 0 else fs
    rows.append(dict(src=str(m.parent.relative_to(R)), method=meta["method"], sq=meta["squeezed"], t=meta["squeeze_t_first"], fs=fs,
                     gap=gap, cs=cs))
print(len(rows), {k: sum(r["method"] == k for r in rows) for k in ("bc", "rl_noE", "ours")})
for k in ("bc", "rl_noE", "ours"):
    R_ = [r for r in rows if r["method"] == k]; n = len(R_); s = sum(r["sq"] for r in R_)
    g = np.concatenate([r["gap"][r["cs"]][: max(1, r["fs"] // 4)] for r in R_])
    print(f"{k:7s} episodes {n} squeezed {s}  mean gap before success {g.mean():.3f}")
# squeezed RL episodes: chunk gap within +-8 steps of the squeeze onset vs the rest (before first success)
near, rest, ranks = [], [], []
for r in rows:
    if not (r["sq"] and r["method"] == "rl_noE" and r["t"] >= 0): continue
    idx = np.nonzero(r["cs"])[0]; idx = idx[idx < max(r["fs"], r["t"] + 9)]
    g = r["gap"][idx]; w = np.abs(idx - r["t"]) <= 8
    near += list(g[w]); rest += list(g[~w])
    if w.any() and (~w).any(): ranks.append((g[w].max() > g[~w]).mean())
near, rest = np.array(near), np.array(rest)
print(f"rl_noE squeezed: chunks near onset {len(near)} mean {near.mean():.3f}; other chunks {len(rest)} mean {rest.mean():.3f}")
# AUROC of chunk gap: near-onset chunks of squeezed episodes vs all chunks of unsqueezed episodes (before success)
neg = np.concatenate([r["gap"][r["cs"]][: max(1, r["fs"] // 4)] for r in rows if not r["sq"]])
def auroc(p, n):
    a = np.r_[p, n]; o = a.argsort().argsort() + 1.0; return (o[: len(p)].sum() - len(p) * (len(p) + 1) / 2) / (len(p) * len(n))
print(f"AUROC near-onset chunk vs unsqueezed-episode chunks: {auroc(near, neg):.3f} (n {len(near)} vs {len(neg)})")
print(f"AUROC near-onset vs other chunks of the same squeezed episodes: {auroc(near, rest):.3f}")
# episode level: max gap before success, squeezed vs not, all methods
ep = np.array([r["gap"][r["cs"]][: max(1, r["fs"] // 4)].max() for r in rows]); y = np.array([r["sq"] for r in rows])
print(f"episode-level AUROC of max gap (squeezed vs not, all {len(rows)}): {auroc(ep[y], ep[~y]):.3f}")
print("--- RL episodes only (BC has gap 0 by construction) ---")
RL = [r for r in rows if r["method"] != "bc"]
neg = np.concatenate([r["gap"][r["cs"]][: max(1, r["fs"] // 4)] for r in RL if not r["sq"]])
print(f"AUROC near-onset chunk vs unsqueezed RL chunks: {auroc(near, neg):.3f} (n {len(near)} vs {len(neg)})")
negn = np.concatenate([r["gap"][r["cs"]][: max(1, r["fs"] // 4)] for r in RL if not r["sq"] and r["method"] == "rl_noE"])
print(f"AUROC near-onset chunk vs unsqueezed rl_noE chunks: {auroc(near, negn):.3f} (n {len(near)} vs {len(negn)})")
ep = np.array([r["gap"][r["cs"]][: max(1, r["fs"] // 4)].max() for r in RL]); y = np.array([r["sq"] for r in RL])
print(f"episode-level AUROC of max gap, RL only ({len(RL)}, {y.sum()} squeezed): {auroc(ep[y], ep[~y]):.3f}")
for thr in (np.quantile(neg, 0.95), np.quantile(neg, 0.99)):
    print(f"chunk thr {thr:.3f}: near-onset chunks over {np.mean(near > thr):.2f}, unsqueezed RL chunks over {np.mean(neg > thr):.3f}")
