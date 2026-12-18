"""label_set.py (2026-12-16): the blind test windows (8 frames t0..t0+7). Groups (fixed before labelling, seed 1216):
  A  RL, the 8 frames up to and including the first success-head fire (what RL training sees last)      40
  B  RL, around the first alarm of the detector (t0 = alarm - 3), any signal                              30
  C  RL, after the fire, 8 frames with no alarm of any signal                                             25
  D  real val: 15 random windows + the windows of its 3 false alarms                                      18
  E  BC, random windows                                                                                   10
-> res/label/windows.json (id, src, ep, t0; shuffled) and res/label/key.json (id -> group, signals over the line). Labellers see only the sheets."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import evaluate as EV
O = Path(__file__).resolve().parents[1]; ev = json.load(open(O / "res/eval.json")); thr = ev["thr"]; rng = np.random.default_rng(1216)
RL = [n for n in ev["src"] if not n.startswith(("real", "bc"))]; W = []


def over(src, ep, t0):                                  # which signals are over the line (with the 2-frame rule) inside the window
    e = EV.eps(src)[ep]; return sorted(k for k in EV.SIG if (EV.pers(e[k])[max(2, t0):t0 + 8] > thr[k]).any())


A = [(n, i, r["fire"]) for n in RL for i, r in enumerate(ev["src"][n]) if r["fire"] is not None]
for j in rng.choice(len(A), 40, replace=False):
    n, i, f = A[j]; W.append(dict(src=n, ep=i, t0=max(0, f - 7), g="A"))
B = [(n, i, r["any"]) for n in RL for i, r in enumerate(ev["src"][n]) if r["any"] is not None]
for j in rng.choice(len(B), min(30, len(B)), replace=False):
    n, i, a = B[j]; W.append(dict(src=n, ep=i, t0=int(np.clip(a - 3, 0, 193)), g="B"))
c = 0
while c < 25:
    n = RL[rng.integers(len(RL))]; i = int(rng.integers(25)); r = ev["src"][n][i]
    if r["fire"] is None: continue
    t0 = int(rng.integers(r["fire"] + 1, 194))
    if not over(n, i, t0): W.append(dict(src=n, ep=i, t0=t0, g="C")); c += 1
for _ in range(15):
    W.append(dict(src="real_val", ep=int(rng.integers(24)), t0=int(rng.integers(0, 193)), g="D"))
for i, r in enumerate(ev["src"]["real_val"]):
    if r["any"] is not None: W.append(dict(src="real_val", ep=i, t0=int(np.clip(r["any"] - 3, 0, 192)), g="D"))
for _ in range(10):
    W.append(dict(src=["bc_base_s0", "bc_base_s1"][int(rng.integers(2))], ep=int(rng.integers(25)), t0=int(rng.integers(0, 194)), g="E"))
for w in W:
    w["over"] = over(w["src"], w["ep"], w["t0"])
o = rng.permutation(len(W)); W = [dict(W[k], id=f"W{n:03d}") for n, k in enumerate(o)]
(O / "res/label/key.json").write_text(json.dumps({w["id"]: w for w in W}, indent=0))
(O / "res/label/windows.json").write_text(json.dumps([dict(id=w["id"], src=w["src"], ep=w["ep"], t0=w["t0"]) for w in W]))
print(len(W), {g: sum(w["g"] == g for w in W) for g in "ABCDE"}, "windows with any signal over the line:", sum(bool(w["over"]) for w in W))
