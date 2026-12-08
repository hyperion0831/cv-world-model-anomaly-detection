"""probe_real_eval.py (2026-12-06): reads probe_real.py's feat.npz. python ood/probe_real_eval.py --out DIR
Groups of no-EBM dream episodes: 'jump' = success after an objective jump event (10-16 rule, HSV mask), 'fast' = success < 60 steps, 'slow' = clean success >= 90.
Thresholds come from REAL frames only (quantiles), so nothing is tuned on the dream episodes. Rule = `need` consecutive alarmed frames before the success."""
import argparse, json, sys
from pathlib import Path
import numpy as np

JR = Path("/mnt/slow/iws_data/outputs/10-16/jump_rate"); sys.path.insert(0, str(JR / "code"))
from objective_events import events

ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args(); out = Path(a.out)
z = np.load(out / "feat.npz"); F, S, eid, name = z["fit"], z["score"], z["eid"], z["name"]; iou, area, cx, cy = F[:, 0], F[:, 2], F[:, 3], F[:, 4]
iou = np.nan_to_num(iou, nan=0.0); inb = (cx > 18) & (cx < 110) & (cy > 18) & (cy < 110)
real = eid == 0; A0 = np.median(area[real & inb]); ratio = area / A0
print(f"real frames {real.sum()} (inside {(real & inb).sum()}), median area {A0:.0f} px")
for lab, v in (("ratio", ratio), ("T-IoU", iou), ("score block", S[:, 0]), ("score T", S[:, 1])):
    print(f"  real {lab:12s} quantiles .1/.5/1/5/50/95/99/99.5/99.9%", np.percentile(v[real & inb], [.1, .5, 1, 5, 50, 95, 99, 99.5, 99.9]).round(3))
FIT = {}
for r in ("roll_all", "roll_noebm"):
    q = np.load(JR / f"audit/{r}_tshape.npz"); FIT.update({k: q[k] for k in q.files})
E = []
for k, n in enumerate(name):
    if n == "real":
        continue
    tag, i = n.split("|"); d = JR / ("roll_noebm" if "42000" in tag else "roll_all")
    rec = {e["entry"]: e["record"] for e in json.loads((d / f"{tag}.json").read_text())["entries"]}[int(i)]
    ev = events(FIT[str(n)], 0.75); hit = rec["hit_at"]; ix = np.where(eid == k)[0]
    E.append(dict(name=str(n), ok=rec["success"], hit=hit, jump=bool(rec["success"] and any(x["t_start"] < hit for x in ev)), ix=ix))
G = {"jump win": [e for e in E if e["jump"]], "fast win <60, no jump": [e for e in E if e["ok"] and not e["jump"] and e["hit"] < 60],
     "win 60-89, no jump": [e for e in E if e["ok"] and not e["jump"] and 60 <= e["hit"] < 90],
     "slow win >=90, no jump": [e for e in E if e["ok"] and not e["jump"] and e["hit"] >= 90], "fail": [e for e in E if not e["ok"]]}
print({k: len(v) for k, v in G.items()}, "jump-win steps median", np.median([e["hit"] for e in G["jump win"]]))


def longest(x):
    m = c = 0
    for v in x:
        c = c + 1 if v else 0; m = max(m, c)
    return m


rows = {}
for lo_q in (0.1, 0.5, 1.0):
    lo, hi = np.percentile(ratio[real & inb], [lo_q, 100 - lo_q]); tl = np.percentile(iou[real & inb], lo_q)
    for rule, al in ((f"area [{lo:.2f},{hi:.2f}]", (ratio < lo) | (ratio > hi)), (f"T-IoU<{tl:.2f}", iou < tl), ("area or IoU", (ratio < lo) | (ratio > hi) | (iou < tl)), ("SAM3-T score<0.3 (reward)", S[:, 1] < 0.3)):
        al = al & inb
        for need in (1, 3):
            s = " | ".join(f"{g} {sum(longest(al[e['ix']][:e['hit'] + 1] if e['ok'] else al[e['ix']]) >= need for e in v)}/{len(v)}" for g, v in G.items())
            print(f"real q{lo_q}% {rule:26s} need {need}: real-frame alarm {al[real].mean() * 100:.2f}% | {s}")
for g, v in G.items():
    if v:
        m = np.array([[ratio[e["ix"]][:e["hit"] + 1 if e["ok"] else None].min(), ratio[e["ix"]][:e["hit"] + 1 if e["ok"] else None].max(), iou[e["ix"]][:e["hit"] + 1 if e["ok"] else None].min()] for e in v])
        print(f"{g:24s} min ratio med {np.median(m[:, 0]):.2f} max ratio med {np.median(m[:, 1]):.2f} min IoU med {np.median(m[:, 2]):.2f}")
