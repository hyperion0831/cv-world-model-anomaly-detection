"""detector_v2.py (2026-12-16): the object-agnostic detector after this study = AREA (ood_rope) OR CONNECTIVITY (conn.py, occluders = arm +
white gripper fingers + clips) OR DRIFT (clamp_drift.py); each with its own threshold from the 36 real calibration episodes, 2 frames in a row.
-> res/detector_v2.md: per source, episodes (of 25) with an alarm at or before the first fire / anywhere / on the last frame, by signal."""
import json, glob, os, sys
from pathlib import Path
import numpy as np
os.environ["CONN_WHITE"] = "1"; sys.path.insert(0, str(Path(__file__).parent)); import conn as CN, clamp_drift as DR
E, O, OR = CN.E, CN.O, CN.OR
_, _, tr, cal = CN.V.split()
tc = float(sorted(max(E.pers(e)[2:]) for e, c in zip(CN.eps("real_train"), cal) if c)[-2]); ta = E.thresholds()["rope_area"]
td = float(sorted(max(E.pers(e)[2:]) for e, c in zip(DR.drift("real_train"), cal) if c)[-2])
ev = json.load(open(OR / "res/eval.json"))["src"]; lines = [f"thresholds: area {ta:.3f}, conn {tc:.3f}, drift {td:.2f} px", "",
     "| source | eps | before / at the fire: area, conn, drift, any | anywhere: any | last frame: any |", "|---|---|---|---|---|"]
tot = dict(pre=0, n=0)
for f in sorted(glob.glob(str(O / "res/white/*.npz"))):
    n = Path(f).stem
    if n == "real_train": continue
    A, Cc, D = E.eps(n), CN.eps(n), DR.drift(n); fire = [r["fire"] for r in ev[n]] if n in ev else [None] * len(A)
    pre = np.zeros(4, int); anyw = last = 0
    for a, c, d, fi in zip(A, Cc, D, fire):
        sig = [a["rope_area"], c, d]; th = [ta, tc, td]; fs = [E.first(s, t) for s, t in zip(sig, th)]
        if fi is not None:
            for k in range(3): pre[k] += fs[k] is not None and fs[k] <= fi
            pre[3] += any(x is not None and x <= fi for x in fs)
        anyw += any(x is not None for x in fs); last += any(E.pers(s)[-2] > t for s, t in zip(sig, th))
    if not n.startswith(("real", "bc")): tot["pre"] += pre[3]; tot["n"] += len(A)
    lines.append(f"| {n} | {len(A)} | {pre[0]}, {pre[1]}, {pre[2]}, **{pre[3]}** | {anyw} | {last} |")
lines.append(""); lines.append(f"RL episodes with any alarm at or before the first fire: {tot['pre']}/{tot['n']}")
(O / "res/detector_v2.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
