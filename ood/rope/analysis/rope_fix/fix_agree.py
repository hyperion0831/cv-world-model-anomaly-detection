"""fix_agree.py (2026-12-18): the two blind labellers (M1, M2; the L1 / L2 protocol of label_fire.py, same crop, same instructions) of the
fixed-run label set (label_fix.py). Same consensus rule as fire_agree.py (success = both clamps I; real / false when both agree, disputed
when they do not, unsure when either says U). Checks: accuracy on the 60 control crops, and agreement with the OLD L1+L2 consensus on the 60
re-shown baseline fires (ties these labels to the old ones). -> res/fix_label/consensus.json, printed tables"""
import json
from collections import Counter
from pathlib import Path
O = Path(__file__).resolve().parents[1] / "res/fix_label"; K = json.load(open(O / "key.json"))
A, B = (json.load(open(O / f"labels_{n}.json")) for n in ("M1", "M2"))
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
    cons[i] = dict(c=c, M1=a["L"] + a["R"], M2=b["L"] + b["R"], art=bool(a.get("art")) and bool(b.get("art")), art_any=bool(a.get("art")) or bool(b.get("art")),
                   n1=a.get("note", ""), n2=b.get("note", ""))
json.dump(cons, open(O / "consensus.json", "w"), indent=0)
ids = list(cons)
print(f"success / not agreement {sum(cons[i]['c'] in ('real', 'false') for i in ids)}/{len(ids)}")
ctl = [i for i in ids if K[i]["g"] == "CTRL"]
for nm, D in (("M1", A), ("M2", B)):
    ok = sum(succ(D[i]) == (K[i]["known"] == "II") for i in ctl)
    print(f"{nm} on the {len(ctl)} controls: success/not right {ok}; letters right L {sum(D[i]['L'] == K[i]['known'][0] for i in ctl)} R {sum(D[i]['R'] == K[i]['known'][1] for i in ctl)}")
old = [i for i in ids if K[i]["g"] == "OLD"]
for nm, D in (("M1", A), ("M2", B)):
    dec = [i for i in old if not unsure(D[i])]
    print(f"{nm} vs the old L1+L2 consensus on {len(old)} re-shown fires: decided {len(dec)}, same {sum(succ(D[i]) == (K[i]['old'] == 'real') for i in dec)}")
dec = [i for i in old if cons[i]["c"] in ("real", "false")]
print(f"M1+M2 consensus vs old: both decided {len(dec)}, same {sum((cons[i]['c'] == 'real') == (K[i]['old'] == 'real') for i in dec)}; "
      f"old real {sum(K[i]['old'] == 'real' for i in old)}, new real {sum(cons[i]['c'] == 'real' for i in old)}")
print("\nby group and run: real / false / disputed / unsure")
for g in ("FIRE", "END"):
    for run in ("fixV", "fixVHD", "noebm_s43"):
        I = [i for i in ids if K[i]["g"] == g and K[i]["src"].startswith(run + "_")]
        if I: c = Counter(cons[i]["c"] for i in I); print(f"  {g:4s} {run:10s} n {len(I):4d}  real {c['real']:4d} false {c['false']:4d} disputed {c['disputed']:4d} unsure {c['unsure']:4d}")
