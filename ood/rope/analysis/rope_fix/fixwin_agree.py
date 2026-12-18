"""fixwin_agree.py (2026-12-18): the two blind window labellers (W1, W2; the L1 / L2 window instructions of ood_rope) on res/fix_win.
Consensus as ood_rope agree.py: the label both give (broken / intact / unsure), disputed otherwise. Then, per run (V, VHD)
and group: how many windows are broken, and does the detector (signals over the line in the window, key.json 'over') still separate
broken from intact on a policy that was trained against it (VHD)? -> res/fix_win/consensus.json, printed tables"""
import json
from collections import Counter
from pathlib import Path
O = Path(__file__).resolve().parents[1] / "res/fix_win"; K = json.load(open(O / "key.json"))
A, B = (json.load(open(O / f"labels_{n}.json")) for n in ("W1", "W2"))
miss = [i for i in K if i not in A or i not in B]; print("missing", len(miss), miss[:10])
cons = {}
for i in K:
    if i in miss: continue
    a, b = A[i]["label"], B[i]["label"]
    cons[i] = dict(c=a if a == b else "disputed", W1=a, W2=b, f1=A[i].get("frames", ""), f2=B[i].get("frames", ""),
                   w1=A[i].get("what", ""), w2=B[i].get("what", ""))
json.dump(cons, open(O / "consensus.json", "w"), indent=0)
dec = [i for i in cons if A[i]["label"] != "unsure" and B[i]["label"] != "unsure"]
agree = sum(A[i]["label"] == B[i]["label"] for i in dec); pa = sum(A[i]["label"] == "broken" for i in dec) / len(dec); pb = sum(B[i]["label"] == "broken" for i in dec) / len(dec)
pe = pa * pb + (1 - pa) * (1 - pb); print(f"decided by both {len(dec)}, agreement {agree / len(dec):.2f}, kappa {(agree / len(dec) - pe) / (1 - pe):.2f}")
print("\nrun     group  n | broken intact disputed unsure | detector over the line: broken caught, intact alarmed")
for run in ("fixV", "fixVHD"):
    for g in ("A", "B", "C", "all"):
        I = [i for i in cons if K[i]["run"] == run and (g == "all" or K[i]["g"] == g)]; c = Counter(cons[i]["c"] for i in I)
        br = [i for i in I if cons[i]["c"] == "broken"]; it = [i for i in I if cons[i]["c"] == "intact"]
        print(f"{run:7s} {g:5s} {len(I):3d} | {c['broken']:6d} {c['intact']:6d} {c['disputed']:8d} {c['unsure']:6d} | "
              f"{sum(bool(K[i]['over']) for i in br)}/{len(br)}, {sum(bool(K[i]['over']) for i in it)}/{len(it)}")
