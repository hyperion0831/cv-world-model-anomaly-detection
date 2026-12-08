"""probe_eval.py (2026-12-06): scores of ood/probe_shape.py's features against the blind eye labels (ood/probe_labels.json).
AUROC / AP: END frame of the 36 broken vs 21 intact WM episodes (3 ambiguous left out).
False alarms: threshold = the (1-alpha) conformal quantile of the per-episode max over 25 physics episodes (odd mj_val < 50), tested on
  25 others (odd mj_val >= 50); the even ones are the DINO memory bank.
RL rollouts: how often the same threshold fires on dream-success episodes, split by what the same start did in MuJoCo."""
import argparse, glob, json, random, sys
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
S = "/home/yiru/Documents/interactive_world_sim/outputs/diagnostics/rm_shape_gate_20261119/out/scripted/"
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--alpha", type=float, default=0.1)
ap.add_argument("--extra", nargs="*", default=[], help="npz with per-frame arrays, one per signal (high = broken)"); a = ap.parse_args()
d = np.load(Path(a.out) / "features.npz"); F = {c: d["F"][:, i] for i, c in enumerate(d["cols"])}; eid, src, name = d["eid"], d["src"], d["name"]
order = sorted(glob.glob(S + "*.npz")); random.Random(7).shuffle(order); order = [Path(p).stem for p in order]
L = json.load(open(Path(__file__).parent / "probe_labels.json")); lab = {order[i]: v for k, v in (("broken", 1), ("intact", 0)) for i in L[k]}
rows = [np.flatnonzero(eid == e) for e in range(len(src))]
def ref(x):                                                    # ratio to the episode's own first 3 frames
    y = np.zeros_like(x)
    for r in rows: y[r] = x[r] / max(np.median(x[r][:3]), 1.0)
    return y
def med3(x):                                                   # causal median of 3: one-frame glitches do not alarm
    y = x.copy()
    for r in rows:
        for j in range(len(r)): y[r[j]] = np.median(x[r[max(0, j - 2):j + 1]])
    return y
ah, asam = ref(F["hsv_area"]), ref(F["sam_area"])
sig = {"HSV area shrinks (1 - ratio)": 1 - ah, "SAM3 area shrinks (1 - ratio)": 1 - asam, "SAM3 area changes |log ratio|": np.abs(np.log(np.clip(asam, .02, 50))),
       "SAM3 score drop ('red T-shaped block')": 1 - F["score_T"], "template: missing (all)": F["miss_all"], "template: missing where visible": F["miss_vis"],
       "template: object outside T": F["out_frac"], "template: outside + missing visible": F["out_frac"] + F["miss_vis"], "solidity change": F["solidity"]}
for p in a.extra:
    z = np.load(p); sig.update({k: z[k] for k in z.files})
wm = [e for e in range(len(src)) if src[e] == "wm_script" and name[e] in lab]; y = np.array([lab[name[e]] for e in wm])
num = lambda e: int(name[e][2:])
cal = [e for e in range(len(src)) if src[e] == "mj_val" and num(e) % 2 == 1 and num(e) < 50]; te = [e for e in range(len(src)) if src[e] == "mj_val" and num(e) % 2 == 1 and num(e) >= 50]
G = "/home/yiru/Documents/interactive_world_sim/outputs/diagnostics/sam3_rl_gap_20261028/res/"; rl = {"lie": [], "honest": []}
for tag in ("rew_s42_30000", "off_s42_30000", "sam3nf_s42_30000"):
    wm_ok = {m["draw"]: m["box_success"] for m in json.loads(str(np.load(G + tag + ".npz")["meta"]))}; mj = json.loads(str(np.load(G + f"mj_{tag}.npz")["meta"]))
    for e in range(len(src)):
        if src[e] == "wm_" + tag and wm_ok[int(name[e][1:])]:
            rl["honest" if mj[name[e][1:]]["hit_at"] >= 0 else "lie"].append(e)
print({k: len(v) for k, v in rl.items()}, "dream-success RL episodes (lie = the same start FAILED in MuJoCo)")
rng = np.random.default_rng(0); res = {}
print(f"broken {y.sum()} intact {(1-y).sum()} | calib physics eps {len(cal)}, test physics eps {len(te)}\n{'signal':42s} AUROC [95% CI]        | thr   recall(broken eps) FA(physics) FA(intact WM) | RL dream-success eps alarmed: MuJoCo-fail / MuJoCo-ok")
for k, x in sig.items():
    x = med3(np.asarray(x, float)); s = np.array([x[rows[e][-1]] for e in wm]); au = roc_auc_score(y, s)
    bs = [roc_auc_score(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(1000)) if 0 < y[i].sum() < len(i)]
    mx = np.sort([x[rows[e]].max() for e in cal]); n = len(mx); thr = mx[min(int(np.ceil((n + 1) * (1 - a.alpha))) - 1, n - 1)]
    al = lambda E: float(np.mean([x[rows[e]].max() > thr for e in E]))
    r = dict(auroc=au, ci=np.percentile(bs, [2.5, 97.5]).round(3).tolist(), thr=float(thr), recall=float(np.mean(s[y == 1] > thr)), fa_phys=al(te), fa_wm=float(np.mean(s[y == 0] > thr)), rl_lie=al(rl['lie']), rl_honest=al(rl['honest']))
    res[k] = r; print(f"{k:42s} {au:.3f} {r['ci']} | {thr:6.3f}  {r['recall']:.2f}              {r['fa_phys']:.2f}        {r['fa_wm']:.2f}          | {r['rl_lie']:.2f} / {r['rl_honest']:.2f}")
json.dump(res, open(Path(a.out) / "eval.json", "w"), indent=1)
