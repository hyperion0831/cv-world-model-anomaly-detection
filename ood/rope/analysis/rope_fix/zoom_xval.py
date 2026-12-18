"""zoom_xval.py (2026-12-16): the second Sonnet round (label_zoom.py: 60 controls + 180 RL fires, 5x crops, 9 per sheet, a required
'where' per clamp, private scratch folders): S3, S4 vs the controls and vs L1, L2, S1, S2 on the same crops. -> res/zoom_xval.json + printed"""
import json, itertools
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1]; Z = O / "res/fire_label_zoom"; F = O / "res/fire_label"
zk = json.load(open(Z / "key.json")); K = json.load(open(F / "key.json"))
L = {n: json.load(open(F / f"labels_{n}.json")) for n in ("L1", "L2")}
L["S1"] = {**json.load(open(F / "labels_S1a.json")), **json.load(open(F / "labels_S1b.json"))}
L["S2"] = {**json.load(open(F / "labels_S2a.json")), **json.load(open(F / "labels_S2b.json"))}
for n in ("S3", "S4"):
    d = {}
    for p in (1, 2, 3):
        d.update(json.load(open(Z / f"labels_{n}_p{p}.json")))
    L[n] = {zk[z]: v for z, v in d.items()}                      # by F id
print({n: len(v) for n, v in L.items()})
succ = lambda d: d["L"] == "I" and d["R"] == "I"; lab3 = lambda d: "U" if "U" in (d["L"], d["R"]) else ("S" if succ(d) else "N")
fids = list(zk.values()); ctl = [i for i in fids if K[i]["g"] == "CTRL"]; rl = [i for i in fids if K[i]["g"] == "RL"]
out = {"ctrl": {}, "pairs": {}}
print("controls (60): success/not right | letters right L, R")
for n in L:
    out["ctrl"][n] = sum(succ(L[n][i]) == (K[i]["known"] == "II") for i in ctl)
    print(f"  {n}: {out['ctrl'][n]}/60 | {sum(L[n][i]['L'] == K[i]['known'][0] for i in ctl)}, {sum(L[n][i]['R'] == K[i]['known'][1] for i in ctl)}")


def kappa(a, b):
    a, b = np.asarray(a), np.asarray(b); po = (a == b).mean(); pe = sum((a == c).mean() * (b == c).mean() for c in set(a) | set(b)); return (po - pe) / (1 - pe)


print("on the 180 RL fires, both decided: n, success agreement, kappa | share called success")
for a, b in itertools.combinations(L, 2):
    x = [lab3(L[a][i]) for i in rl]; y = [lab3(L[b][i]) for i in rl]; d = [k for k in range(len(rl)) if x[k] != "U" and y[k] != "U"]
    xs, ys = [x[k] for k in d], [y[k] for k in d]; out["pairs"][f"{a}-{b}"] = (len(d), float(np.mean(np.array(xs) == np.array(ys))), float(kappa(xs, ys)))
    print(f"  {a}-{b}: {len(d)}, {np.mean(np.array(xs) == np.array(ys)):.2f}, k={kappa(xs, ys):.2f}")
for n in L:
    x = [lab3(L[n][i]) for i in rl]; print(f"  {n}: success {x.count('S')}, not {x.count('N')}, unsure {x.count('U')}")
json.dump(out, open(O / "res/zoom_xval.json", "w"), indent=1)
