"""probe_delta_eval.py (2026-12-06): which SAM3-mask rule separates the blind-labelled squeeze flips from intact episodes? Thresholds from real robot frames.
jump(k): largest template-angle change between two T-like frames (IoU >= 0.75) at most k steps apart. Real limits: 10-16/jump_rate/audit/real_tshape.npz (92,427 frames, HSV masks)."""
import json
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]; O = REPO / "outputs/diagnostics/ood_real_20261206"
wrap = lambda d: np.abs((d + 180) % 360 - 180)
r = np.load("/mnt/slow/iws_data/outputs/10-16/jump_rate/audit/real_tshape.npz"); R, ends = r["fit"], r["ends"]; ep = np.searchsorted(ends, np.arange(len(R)), side="right")
L = json.load(open(REPO / "ood/probe_delta_labels.json")); order = json.load(open(O / "blind_order.json")); z = np.load(O / "delta_feat.npz"); F, eid = z["fit"], z["eid"]
Riou = np.nan_to_num(R[:, 0])
print("real T-IoU quantiles .1/.5/1%:", np.percentile(Riou, [.1, .5, 1]).round(3)); run = 0; best = {}
for thr in (.7, .72, .75):
    for need in (1, 3, 5):
        low = Riou < thr; c = np.zeros(len(low), int)
        for t in range(len(low)):
            c[t] = (c[t - 1] + 1 if t and ep[t] == ep[t - 1] else 1) if low[t] else 0
        d = {g: sum(max([len(x) for x in "".join("1" if v < thr else "0" for v in np.nan_to_num(F[eid == order[k]][:, 0])).split("0")]) >= need for k in L[g]) for g in ("squeeze", "broken_other", "intact")}
        print(f"IoU<{thr} for {need}: real episodes alarmed {len(set(ep[c >= need]))}/{len(ends)} | {d}")
for g0 in (.75, .70):
    for K in (1, 2, 3, 4, 5, 6, 8):
        rm = []
        for k in range(1, K + 1):
            a, b = np.arange(len(R) - k), np.arange(k, len(R)); ok = (ep[a] == ep[b]) & (Riou[a] >= g0) & (Riou[b] >= g0); rm.append(wrap(R[b, 1] - R[a, 1])[ok])
        rm = np.concatenate(rm); J = {}
        for g in ("squeeze", "broken_other", "ambiguous", "intact"):
            J[g] = []
            for q in L[g]:
                f = F[eid == order[q]]; i = np.nan_to_num(f[:, 0]); J[g].append(max([wrap(f[t + k, 1] - f[t, 1]) for k in range(1, K + 1) for t in range(len(f) - k) if i[t] >= g0 and i[t + k] >= g0] or [0]))
        print(f"IoU>={g0} K={K}: real max {rm.max():.0f} p99.99 {np.percentile(rm, 99.99):.0f} n>=75 {(rm >= 75).sum()} n>=90 {(rm >= 90).sum()} | squeeze {sorted(int(x) for x in J['squeeze'])} | other {[int(x) for x in J['broken_other']]} amb {[int(x) for x in J['ambiguous']]} intact max {max(J['intact']):.0f}")
