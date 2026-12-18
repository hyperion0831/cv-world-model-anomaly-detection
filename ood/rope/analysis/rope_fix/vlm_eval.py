"""vlm_eval.py (2026-12-18): the zero-shot Qwen3-VL judge (rope_vlm.py output) scored exactly like baselines.py: on the blind-labelled
rope windows (group D, real val, left out as there), broken vs intact by the L1+L2 and the 4-labeller consensus: AUROC, and broken caught /
intact alarmed at the real-data threshold (2nd-largest calibration-episode peak); real val episodes with a window over it. Per prompt and
for the mean of the three prompts (z-scored on the calibration peaks). -> res/vlm/eval.json, printed table"""
import json, sys
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1]; OR = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216")
WL = OR / "res/label"; wk = json.load(open(WL / "key.json")); WIN = {n: json.load(open(WL / f"labels_{n}.json")) for n in ("L1", "L2", "S1", "S2")}
model = sys.argv[1] if len(sys.argv) > 1 else "Qwen3-VL-8B-Instruct"; R = json.load(open(O / f"res/vlm/{model}.json"))
auroc = lambda pos, neg: float(((np.asarray(pos)[:, None] > np.asarray(neg)[None]).sum() + .5 * (np.asarray(pos)[:, None] == np.asarray(neg)[None]).sum()) / (len(pos) * len(neg)))
thr2 = lambda cal: float(sorted(cal)[-2])
S = dict(R)
z = {p: (np.mean(R[p]["cal"]), np.std(R[p]["cal"]) + 1e-9) for p in R}
S["mean"] = {k: ({i: float(np.mean([(R[p]["win"][i] - z[p][0]) / z[p][1] for p in R])) for i in R["direct"]["win"]} if k == "win" else
                 list(np.mean([(np.asarray(R[p][k]) - z[p][0]) / z[p][1] for p in R], 0))) for k in ("win", "cal", "val")}
# note: the mean of per-episode peaks is not the peak of the mean window score; for the mean row the threshold and val use the mean of peaks
out = {}
for tag, names in (("L1+L2", ("L1", "L2")), ("4 labellers", ("L1", "L2", "S1", "S2"))):
    lab = {}
    for i, k in wk.items():
        if k["g"] == "D": continue
        ls = [WIN[n][i]["label"] for n in names]
        if len(set(ls)) == 1 and ls[0] in ("broken", "intact"): lab[i] = ls[0]
    print(f"\n{model}, windows by the {tag} consensus: broken {sum(v == 'broken' for v in lab.values())}, intact {sum(v == 'intact' for v in lab.values())}")
    print("  prompt   AUROC | at the real-data threshold: broken caught, intact alarmed | real val episodes over it | called bad at its own answer (s > 0)")
    out[tag] = {}
    for p, r in S.items():
        th = thr2(r["cal"]); pos = [r["win"][i] for i in lab if lab[i] == "broken"]; neg = [r["win"][i] for i in lab if lab[i] == "intact"]
        row = dict(auroc=auroc(pos, neg), thr=th, caught=int(sum(x > th for x in pos)), n_broken=len(pos), false=int(sum(x > th for x in neg)), n_intact=len(neg),
                   val=int(sum(x > th for x in r["val"])), n_val=len(r["val"]), own=int(sum(x > 0 for x in pos + neg)) if p != "mean" else None)
        out[tag][p] = row
        print(f"  {p:8s} {row['auroc']:.3f} | {row['caught']}/{row['n_broken']}, {row['false']}/{row['n_intact']} | {row['val']}/{row['n_val']} | {row['own']}")
json.dump(out, open(O / f"res/vlm/eval_{model}.json", "w"), indent=1)
