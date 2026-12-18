"""What each part of the detector catches on the 300-clip test set WITHOUT the turn rule, read from the stored per-step scores."""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/home/yiru/Documents/iws_dice"); V = R / "outputs/vlm_testset_20261207"
C = json.load(open(V / "testset.json"))
src = {}
for c in C:
    e = src.setdefault(c["src"], json.load(open(R / c["src"])))["episodes"][c["ep"]]
    ens, rg = np.array(e["ens"]), np.array(e["rigid"])
    c["ens_first"] = next((t for t in range(5, len(ens)) if ens[t-1:t+1].min() > 2.767284631729126), None)
    c["rig_first"] = next((t for t in range(2, len(rg)) if rg[t-2:t+1].min() > .02), None)
S = [c for c in C if c["label"] == "squeezed"]; I = [c for c in C if c["label"] == "intact"]
for nm, q in (("GRU only", lambda c: c["ens_first"] is not None), ("T template only", lambda c: c["rig_first"] is not None), ("GRU + template", lambda c: c["ens_first"] is not None or c["rig_first"] is not None), ("stored alarm", lambda c: bool(c["alarm"]))):
    print(f"{nm:16s} squeezed {sum(map(q,S))}/{len(S)}  intact {sum(map(q,I))}/{len(I)}", {k: (sum(q(c) for c in S if c["kind"]==k), sum(c["kind"]==k for c in S)) for k in ("互换","融化","缺块")})
import collections
print(collections.Counter((c["label"], c["policy"]) for c in C))
print("starts of the misses", collections.Counter(c["start"] for c in S if not c["alarm"]), [c["policy"] for c in S if not c["alarm"]])
print(C[0])
