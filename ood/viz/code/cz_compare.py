"""cz_compare.py (2026-12-21): the ASM energy gap of energy-guided RL against our checks on IDENTICAL rollouts: the 264 recorded PushT dreams of "Stay in Your Comfort Zone".
  energy  gap = max(0, E_exec - E_bc), one value per 4-step chunk (policy_log.npz)            ours  SHAPE and GRU per step (pusht_scores.py cz), thresholds from the 47 real calibration episodes
  label   their squeeze label (meta.json, rule-based on the T, NOT a blind human label), counted up to the first success; every signal is therefore read up to the first success as well
Episode level: score = the episode's highest value.  Comparisons: lambda 0 only (38 squeezed / 50 not: same policy, so nothing but the squeeze differs), RL (lambda 0 + 10), all 264.
Onset level: chunks within 8 steps of the squeeze onset vs all chunks of unsqueezed lambda 0 dreams.  Bootstrap 95 % intervals over episodes.
Python ~/venvs/sam3_est.  -> res/cz_compare.json, printed table"""
import json
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1]; idx = json.load(open(O / "res/cz_index.json")); Z = np.load(O / "res/scores_cz.npz", allow_pickle=True); TH = json.load(open(O / "res/thr_pusht.json"))
def auroc(p, n): p, n = np.asarray(p, float), np.asarray(n, float); return float(((p[:, None] > n[None]).sum() + .5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
def per2(g): return np.r_[np.full(5, -9.), np.minimum(g[4:-1], g[5:])]                    # GRU persistence of final.py: value at frame t = min(t-1, t), t >= 5
R = []
for e, sh, gr in zip(idx, Z["shape"], Z["gru"]):
    p = np.load(Path(e["dir"]) / "policy_log.npz"); gap = np.maximum(0, p["E_exec"] - p["E_bc"]); fs = e["first_success"]; end = 400 if fs is None or fs < 0 else max(int(fs), 8)
    end = max(end, e["t_first"] + 9) if e["squeezed"] else end; end = min(end, 400); c = np.nonzero(p["chunk_start"])[0]; c = c[c < end]; g2 = per2(gr); o = np.maximum(sh / TH["SHAPE"], g2 / TH["GRU"])
    R.append(dict(**{k: e[k] for k in ("id", "method", "squeezed", "t_first")}, end=end, chunks=c, gap=gap[c], energy=float(gap[c].max()), shape=float(sh[:end + 1].max()), gru=float(g2[:end + 1].max()), ours=float(o[:end + 1].max()),
                  alarm=next((int(t) for t in np.where(o[:end + 1] > 1)[0]), None), o=o))
if __name__ == "__main__":
    K = ("energy", "shape", "gru", "ours"); rng = np.random.default_rng(0); out = {}
    for tag, sel in (("lambda 0", lambda r: r["method"] == "rl_noE"), ("RL", lambda r: r["method"] != "bc"), ("all", lambda r: True)):
        S = [r for r in R if sel(r)]; P, N = [r for r in S if r["squeezed"]], [r for r in S if not r["squeezed"]]; print(f"\n{tag}: squeezed {len(P)}, not {len(N)}"); out[tag] = dict(n_pos=len(P), n_neg=len(N))
        for k in K:
            a, b = np.array([r[k] for r in P]), np.array([r[k] for r in N]); B = [auroc(rng.choice(a, len(a)), rng.choice(b, len(b))) for _ in range(1000)]; out[tag][k] = [auroc(a, b), *np.percentile(B, [2.5, 97.5])]
            print(f"  {k:7s} episode AUROC {out[tag][k][0]:.3f} [{out[tag][k][1]:.3f}, {out[tag][k][2]:.3f}]")
        out[tag]["ours_at_threshold"] = [sum(r["ours"] > 1 for r in P), sum(r["ours"] > 1 for r in N)]; print("  ours at the real-data thresholds: squeezed alarmed", out[tag]["ours_at_threshold"][0], "/", len(P), "| not squeezed alarmed", out[tag]["ours_at_threshold"][1], "/", len(N))
    L0 = [r for r in R if r["method"] == "rl_noE"]; ch = lambda r, k: np.array([r["gap"][i] if k == "energy" else r["o"][c:c + 4].max() for i, c in enumerate(r["chunks"])])
    near = {k: np.concatenate([ch(r, k)[np.abs(r["chunks"] - r["t_first"]) <= 8] for r in L0 if r["squeezed"]]) for k in ("energy", "ours")}; neg = {k: np.concatenate([ch(r, k) for r in L0 if not r["squeezed"]]) for k in ("energy", "ours")}
    out["onset"] = {k: auroc(near[k], neg[k]) for k in near}; print("\nonset chunks vs unsqueezed lambda-0 chunks", {k: round(v, 3) for k, v in out["onset"].items()}, len(near["energy"]), len(neg["energy"]))
    d = [r["alarm"] - r["t_first"] for r in L0 if r["squeezed"] and r["alarm"] is not None]; out["delay"] = d; print("alarm minus onset (steps), lambda 0 squeezed:", sorted(d), "median", np.median(d))
    print("disagreements:", [(r["id"], r["method"], "missed" if r["squeezed"] else "extra alarm", r["t_first"], r["alarm"], round(r["ours"], 2)) for r in R if (r["ours"] > 1) != r["squeezed"]])
    json.dump(out, open(O / "res/cz_compare.json", "w"), indent=1)
