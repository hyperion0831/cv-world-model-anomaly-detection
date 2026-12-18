"""VLM on object-independent windows; threshold chosen on the OTHER start states (leave one start out), 5 % false alarms on their intact clips."""
import json, sys
from pathlib import Path
import numpy as np
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); O = R / "outputs/diagnostics/ood_general_20261208"; V = R / "outputs/vlm_testset_20261207"
from ood.vlm.report import auc
T = json.load(open(V/"testset.json")); A = json.load(open(O/"signals.json")); sh = {i: max(p["AE"]) for i, p in A["per_step"].items()}; gr = {i: max(p["GRU"]) for i, p in A["per_step"].items()}
for nm, f in (("8B, old windows", V/"zeroshot/Qwen3-VL-8B-Instruct.json"), ("8B, general windows", O/"vt/zeroshot/Qwen3-VL-8B-Instruct.json")):
    D = json.load(open(f))
    for p, Rr in D.items():
        s = {i: max(v) for i, v in Rr.items()}; S = [c for c in T if c["label"]=="squeezed"]; I = [c for c in T if c["label"]=="intact"]; fl = {}
        for st in {c["start"] for c in T}:
            t = np.sort([s[c["id"]] for c in I if c["start"] != st])[::-1][int(.05*sum(c["start"]!=st for c in I))]
            for c in T:
                if c["start"] == st: fl[c["id"]] = s[c["id"]] > t
        m = [c for c in S if not c["alarm"]]; gm = [c for c in S if gr[c["id"]] <= 2.767]; n = lambda Y: sum(fl[c["id"]] for c in Y)
        print(f"{nm:20s} {p:8s} AUC {auc(np.array([s[c['id']] for c in S]), np.array([s[c['id']] for c in I])):.3f} | squeezed {n(S)}/{len(S)} | GRU misses {n(gm)}/{len(gm)} | old-detector misses {n(m)}/{len(m)} | intact false alarms {n(I)}/{len(I)}")
