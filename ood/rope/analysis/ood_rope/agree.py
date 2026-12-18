"""agree.py (2026-12-16): the two blind labellers vs each other and vs the detector. Consensus = both say the same; otherwise 'disputed' (left out of the detector numbers).
Detector call of a window = any signal over its line (2 frames in a row) inside the window; also per signal."""
import json, sys
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1]; LB = O / "res/label"; K = json.load(open(LB / "key.json"))
A, B = (json.load(open(LB / f"labels_{n}.json")) for n in ("L1", "L2")); ids = sorted(K)
miss = [i for i in ids if i not in A or i not in B]; print("missing labels", miss)
lab = lambda D, i: D.get(i, {}).get("label", "none")
agree = sum(lab(A, i) == lab(B, i) for i in ids); print(f"agreement {agree}/{len(ids)}")
cons = {i: (lab(A, i) if lab(A, i) == lab(B, i) else "disputed") for i in ids}
G = {"A": "RL, 8 frames up to the first fire", "B": "RL, around the detector's first alarm", "C": "RL after the fire, no alarm", "D": "real val", "E": "BC"}
for g, nm in G.items():
    I = [i for i in ids if K[i]["g"] == g]; c = {k: sum(cons[i] == k for i in I) for k in ("broken", "intact", "unsure", "disputed")}
    print(f"{g} {nm:40s} n {len(I):3d} | consensus {c} | detector over the line {sum(bool(K[i]['over']) for i in I)}")
dream = [i for i in ids if K[i]["g"] in "ABCE" and cons[i] in ("broken", "intact")]
for sig in [None, "rope_area", "rope_jump", "rope_shape", "rope_shape8", "clip_shape"]:
    hit = lambda i: bool(K[i]["over"]) if sig is None else sig in K[i]["over"]
    tp = sum(hit(i) and cons[i] == "broken" for i in dream); fp = sum(hit(i) and cons[i] == "intact" for i in dream); fn = sum(not hit(i) and cons[i] == "broken" for i in dream); tn = sum(not hit(i) and cons[i] == "intact" for i in dream)
    print(f"dream windows with consensus, detector = {sig or 'any':12s}: alarm & broken {tp:3d} | alarm & intact {fp:3d} | no alarm & broken {fn:3d} | no alarm & intact {tn:3d}")
print("real windows called broken by L1 / L2:", [i for i in ids if K[i]["g"] == "D" and lab(A, i) == "broken"], [i for i in ids if K[i]["g"] == "D" and lab(B, i) == "broken"])
print("disagreements:"); [print(" ", i, K[i]["g"], K[i]["src"], "ep", K[i]["ep"], "t0", K[i]["t0"], K[i]["over"], "| L1", lab(A, i), A.get(i, {}).get("what", ""), "| L2", lab(B, i), B.get(i, {}).get("what", "")) for i in ids if cons[i] == "disputed"]
print("consensus broken in group A (before the fire):"); [print(" ", i, K[i]["src"], "ep", K[i]["ep"], "t0", K[i]["t0"], K[i]["over"], "|", A[i].get("what", ""), "|", B[i].get("what", "")) for i in ids if K[i]["g"] == "A" and cons[i] == "broken"]
print("consensus broken with no alarm:"); [print(" ", i, K[i]["g"], K[i]["src"], "ep", K[i]["ep"], "t0", K[i]["t0"], "|", A[i].get("what", ""), "|", B[i].get("what", "")) for i in ids if K[i]["g"] in "ABCE" and cons[i] == "broken" and not K[i]["over"]]
print("alarm but consensus intact:"); [print(" ", i, K[i]["g"], K[i]["src"], "ep", K[i]["ep"], "t0", K[i]["t0"], K[i]["over"], "|", A[i].get("what", ""), "|", B[i].get("what", "")) for i in ids if K[i]["over"] and cons[i] == "intact"]
json.dump(cons, open(LB / "consensus.json", "w"), indent=0)
