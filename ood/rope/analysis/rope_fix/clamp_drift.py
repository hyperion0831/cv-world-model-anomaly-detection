"""clamp_drift.py (2026-12-16): DRIFT, does a fixed object move in the dream?  The 'black clip' instances of SAM3 (ood_rope res/masks ci_*,
score >= 0.5) nearest to each static component (res/static_map.npz, the clamps) give that clamp's centroid per frame; drift_k(t) =
|centroid(t) - centroid at frame 0| in 128-px pixels, the vertical part only (dy: occlusion by the rope / gripper mostly trims a clamp
sideways or from the top, and the anomaly the labeller saw was a clamp ~12 px higher).  No instance within 12 px of the anchor = not seen (0).
Threshold / alarm as conn.py.  -> printed per source + res/drift_eval.json"""
import json, glob, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import conn as CN
OR, O, E, V = CN.OR, CN.O, CN.E, CN.V


def drift(name):
    m = np.load(OR / f"res/masks/{name}.npz"); lab = np.load(O / "res/static_map.npz")["lab"]; L = m["ep_len"]; N = int(L.sum())
    anc = [np.argwhere(lab == k).mean(0)[::-1] for k in range(1, lab.max() + 1)]          # (x, y) of each clamp
    fr, cx, cy, sc = m["ci_frame"], m["ci_cx"], m["ci_cy"], m["ci_score"]; ok = sc >= .5; fr, cx, cy = fr[ok], cx[ok], cy[ok]
    pos = np.full((N, len(anc), 2), np.nan)
    order = np.argsort(fr); fr, cx, cy = fr[order], cx[order], cy[order]; bounds = np.searchsorted(fr, np.arange(N + 1))
    for t in range(N):
        a, b = bounds[t], bounds[t + 1]
        for k, (ax, ay) in enumerate(anc):
            d = np.hypot(cx[a:b] - ax, cy[a:b] - ay)
            if len(d) and d.min() < 12: j = a + int(d.argmin()); pos[t, k] = (cx[j], cy[j])
    st = np.r_[0, np.cumsum(L)[:-1]]; out = []
    for s0, l in zip(st, L):
        p = pos[s0:s0 + l]; ref = np.nanmedian(p[:3], 0); dy = np.abs(p[..., 1] - ref[:, 1]); out.append(np.nan_to_num(np.nanmax(np.where(np.isnan(dy), -1, dy), 1).clip(0)))
    return out


if __name__ == "__main__":
    _, _, tr, cal = V.split(); C = [e for e, c in zip(drift("real_train"), cal) if c]; pk = sorted(max(E.pers(e)[2:]) for e in C); thr = float(pk[-2])
    print(f"drift threshold {thr:.2f} px (top 5 calibration peaks {np.round(pk[-5:], 2)})"); ev = json.load(open(OR / "res/eval.json"))["src"]; res = {}
    for f in sorted(glob.glob(str(OR / "res/masks/*.npz"))):
        n = Path(f).stem
        if n == "real_train": continue
        D = drift(n); fa = [E.first(d, thr) for d in D]; res[n] = fa
        if n.startswith(("real", "bc")): print(f"  {n:34s} episodes with an alarm {sum(x is not None for x in fa)}/{len(fa)} | per-frame p99 {np.percentile(np.concatenate(D), 99):.1f}")
        else:
            fire = [r["fire"] for r in ev[n]]; pre = sum(x is not None and fi is not None and x <= fi for x, fi in zip(fa, fire))
            print(f"  {n:34s} alarm anywhere {sum(x is not None for x in fa):2d}/25 | at or before the first fire {pre:2d} | eps {[i for i, x in enumerate(fa) if x is not None]}")
    json.dump(dict(thr=thr, first=res), open(O / "res/drift_eval.json", "w"))
