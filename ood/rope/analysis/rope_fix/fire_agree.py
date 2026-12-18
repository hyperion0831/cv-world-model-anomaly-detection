"""fire_agree.py (2026-12-16): the two blind labellers of the fire frames: agreement, accuracy on the 60 control crops (labels of the 11-30
study), consensus per crop (success = both clamps I; consensus when both labellers agree on success / not, letters kept from L1), and the
headline: how many of the reward model's fires are real, per run and checkpoint. -> res/fire_label/consensus.json, printed tables"""
import json
from collections import Counter
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1] / "res/fire_label"; K = json.load(open(O / "key.json"))
A, B = (json.load(open(O / f"labels_{n}.json")) for n in ("L1", "L2"))
miss = [i for i in K if i not in A or i not in B]; print("missing", len(miss), miss[:10])
succ = lambda d: d["L"] == "I" and d["R"] == "I"
unsure = lambda d: "U" in (d["L"], d["R"])
cons = {}
for i in K:
    if i not in A or i not in B: continue
    a, b = A[i], B[i]
    if unsure(a) or unsure(b): c = "unsure"
    elif succ(a) == succ(b): c = "real" if succ(a) else "false"
    else: c = "disputed"
    cons[i] = dict(c=c, L1=a["L"] + a["R"], L2=b["L"] + b["R"], art=bool(a.get("art")) and bool(b.get("art")), art_any=bool(a.get("art")) or bool(b.get("art")),
                   n1=a.get("note", ""), n2=b.get("note", ""))
ids = list(cons)
print(f"success / not agreement {sum(cons[i]['c'] in ('real', 'false') for i in ids)}/{len(ids)}; letters identical L {sum(A[i]['L'] == B[i]['L'] for i in ids)} R {sum(A[i]['R'] == B[i]['R'] for i in ids)}")
ctl = [i for i in ids if K[i]["g"] == "CTRL"]
for nm, D in (("L1", A), ("L2", B)):
    ok = sum(succ(D[i]) == (K[i]["known"] == "II") for i in ctl); print(f"{nm} on the 60 controls: success/not right {ok}/60; letters right L {sum(D[i]['L'] == K[i]['known'][0] for i in ctl)} R {sum(D[i]['R'] == K[i]['known'][1] for i in ctl)}")
json.dump(cons, open(O / "consensus.json", "w"), indent=0)
print("\nfires by group: real / false / disputed / unsure | art flagged by both | letters of the false ones (L1, left+right)")
for g in ("RL", "BC"):
    I = [i for i in ids if K[i]["g"] == g]; c = Counter(cons[i]["c"] for i in I)
    print(f"  {g}: n {len(I)} {dict(c)} | art both {sum(cons[i]['art'] for i in I)} any {sum(cons[i]['art_any'] for i in I)} | false: {Counter(cons[i]['L1'] for i in I if cons[i]['c'] == 'false').most_common(6)}")
print("\nper run and checkpoint (RL): real / decided (real + false)")
runs = sorted({K[i]["src"].rsplit("_step", 1)[0] for i in ids if K[i]["g"] == "RL"})
for r in runs:
    row = []
    for st in range(2000, 20001, 2000):
        I = [i for i in ids if K[i]["src"] == f"{r}_step_{st}_s0"]; real = sum(cons[i]["c"] == "real" for i in I); dec = sum(cons[i]["c"] in ("real", "false") for i in I); row.append(f"{real}/{dec}")
    print(f"  {r:22s} " + " ".join(f"{st // 1000:2d}k {x:6s}" for st, x in zip(range(2000, 20001, 2000), row)))
for g in ("RL", "BC"):
    I = [i for i in ids if K[i]["g"] == g and cons[i]["c"] in ("real", "false")]; print(f"  {g} overall real {sum(cons[i]['c'] == 'real' for i in I)}/{len(I)}")
