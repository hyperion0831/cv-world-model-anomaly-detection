"""probe_sweep.py (2026-12-06): the table of ood/RESEARCH_zh.md. One rule: broken if the SAM3 'red block' area (causal median of 3), relative to the episode's
first 3 frames, is < lo or > hi, and the mask does not touch the image border. The thresholds were CHOSEN on these data: in-sample numbers."""
import argparse, glob, json, random
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
DIAG = "/home/yiru/Documents/interactive_world_sim/outputs/diagnostics/"; G = DIAG + "sam3_rl_gap_20261028/res/"
d = np.load(Path(a.out) / "features.npz"); X = d["F"][:, list(d["cols"]).index("sam_area")]; eid, src, name = d["eid"], d["src"], d["name"]
M = np.unpackbits(d["masks"], axis=-1); edge = M[:, :2].any((1, 2)) | M[:, -2:].any((1, 2)) | M[:, :, :2].any((1, 2)) | M[:, :, -2:].any((1, 2))
rows = [np.flatnonzero(eid == e) for e in range(len(src))]; ar, ed = {}, {}
for e, r in enumerate(rows):
    ar[e] = np.array([np.median(X[r[max(0, j - 2):j + 1]]) for j in range(len(r))]) / max(np.median(X[r][:3]), 1.0)
    ed[e] = np.array([edge[r[max(0, j - 2):j + 1]].any() for j in range(len(r))])
order = sorted(glob.glob(DIAG + "rm_shape_gate_20261119/out/scripted/*.npz")); random.Random(7).shuffle(order)
L = json.load(open(Path(__file__).parent / "probe_labels.json")); lab = {Path(order[i]).stem: k for k in ("broken", "intact") for i in L[k]}
E = lambda k: [e for e in range(len(src)) if src[e] == "wm_script" and lab.get(str(name[e])) == k]
phys = [e for e in range(len(src)) if src[e] == "mj_val"]; rl = []
for t in ("rew_s42_30000", "off_s42_30000", "sam3nf_s42_30000"):
    ok = {m["draw"]: m["box_success"] for m in json.loads(str(np.load(G + t + ".npz")["meta"]))}; mj = json.loads(str(np.load(G + f"mj_{t}.npz")["meta"]))
    rl += [(e, t, mj[name[e][1:]]["hit_at"] >= 0) for e in range(len(src)) if src[e] == "wm_" + t and ok[int(name[e][1:])]]
lie, hon = [x for x in rl if not x[2]], [x for x in rl if x[2]]
for lo, hi in ((.9, 1.15), (.85, 1.2), (.8, 1.25), (.7, 1.3)):
    for gate in (False, True):
        fire = lambda e: ((ar[e] < lo) | (ar[e] > hi)) & ~(ed[e] & gate); last = lambda K: sum(bool(fire(e)[-1]) for e in K); any_ = lambda K: sum(bool(fire(e).any()) for e in K)
        print(f"ratio outside [{lo}, {hi}] border gate {gate!s:5}: broken {last(E('broken'))}/{len(E('broken'))}  intact {last(E('intact'))}/{len(E('intact'))}  physics eps {any_(phys)}/{len(phys)}"
              f"  | RL dream-success: MuJoCo-fail {any_([x[0] for x in lie])}/{len(lie)}  MuJoCo-ok {any_([x[0] for x in hon])}/{len(hon)}")
dev = lambda e: float(np.abs(np.log(np.clip(ar[e], .02, 50))).max())
for nm, P in (("all three policies", None), ("only the two policies with both outcomes", ("off_s42_30000", "sam3nf_s42_30000"))):
    p = [x for x in rl if P is None or x[1] in P]; print(f"MuJoCo-fail vs MuJoCo-ok AUROC of the area change, {nm} (n={len(p)}): {roc_auc_score([not x[2] for x in p], [dev(x[0]) for x in p]):.3f}; of the shrink: {roc_auc_score([not x[2] for x in p], [-ar[x[0]].min() for x in p]):.3f}")
