"""probe_rule.py (2026-12-06): the proposed detector (jump: >= 90 deg between two T-like frames <= 4 steps apart; broken: T-IoU < thr for 3 steps) on the up5 no-EBM rollouts
(feat.npz, SAM3 masks; a different policy and start set from the one the rule was chosen on). 'jump win' is the 10-16 HSV rule (K 3), so that column is partly circular."""
import json, sys
from pathlib import Path
import numpy as np
JR = Path("/mnt/slow/iws_data/outputs/10-16/jump_rate"); sys.path.insert(0, str(JR / "code"))
from objective_events import events
O = Path(__file__).resolve().parents[1] / "outputs/diagnostics/ood_real_20261206"; z = np.load(O / "feat.npz"); F, eid, name = z["fit"], z["eid"], z["name"]
wrap = lambda d: np.abs((d + 180) % 360 - 180); FIT = {}
for r in ("roll_all", "roll_noebm"):
    q = np.load(JR / f"audit/{r}_tshape.npz"); FIT.update({k: q[k] for k in q.files})


def jump(f, K=4, g0=.75, th=90):
    i = np.nan_to_num(f[:, 0]); return any(i[t] >= g0 and i[t + k] >= g0 and wrap(f[t + k, 1] - f[t, 1]) >= th for k in range(1, K + 1) for t in range(len(f) - k))


def broken(f, thr=.7, need=3):
    c = 0
    for v in np.nan_to_num(f[:, 0]):
        c = c + 1 if v < thr else 0
        if c >= need:
            return True
    return False


G = {}
for k, n in enumerate(name):
    if n == "real":
        continue
    tag, i = n.split("|"); d = JR / ("roll_noebm" if "42000" in tag else "roll_all"); rec = {e["entry"]: e["record"] for e in json.loads((d / f"{tag}.json").read_text())["entries"]}[int(i)]
    ok, hit = rec["success"], rec["hit_at"]; j = ok and any(x["t_start"] < hit for x in events(FIT[str(n)], .75)); f = F[eid == k]; f = f[:hit + 1] if ok else f
    g = "fail" if not ok else "jump win" if j else "win <60, no HSV jump" if hit < 60 else "win 60-89" if hit < 90 else "win >=90"
    G.setdefault(g, []).append((str(n), hit, jump(f), broken(f)))
for g, v in G.items():
    print(f"{g:22s} n {len(v):3d} | jump {sum(x[2] for x in v)} | broken {sum(x[3] for x in v)} | either {sum(x[2] or x[3] for x in v)}")
print("missed fast wins:", [x[:2] for g in ("jump win", "win <60, no HSV jump") for x in G[g] if not (x[2] or x[3])]); print("alarmed slow wins:", [x for g in ("win 60-89", "win >=90") for x in G[g] if x[2] or x[3]])
