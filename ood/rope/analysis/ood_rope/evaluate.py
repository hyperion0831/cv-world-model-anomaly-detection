"""evaluate.py (2026-12-16): thresholds from the 36 real CALIBRATION episodes only (the PushT rule: 2nd largest episode peak; a peak = the larger of min(s_t, s_t+1), t >= 2,
so an alarm needs 2 frames in a row), then per episode of every source: first alarm step per signal, and for dreams the first step the success head fired (RL ends its
training episodes there). -> res/eval.json, printed table"""
import sys, glob, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); import vae as V
S = V.O / "res/scores"; SIG = ("rope_shape", "rope_shape8", "rope_jump", "clip_shape", "rope_area")
# rope_shape8 = mean rope_shape over the 8 frames ending at t;  rope_area = 1 - rope area / its median over the first 5 frames (so that, like the rest, higher = worse)


def eps(name):
    z = np.load(S / f"{name}.npz"); L = z["ep_len"]; st = np.r_[0, np.cumsum(L)[:-1]]; out = []
    for s, l in zip(st, L):
        e = {k: z[k][s:s + l].astype(np.float64) for k in ("rope_shape", "rope_jump", "clip_shape", "rope_rel")}; c = np.cumsum(np.r_[0, e["rope_shape"]]); k = np.arange(1, l + 1)
        e["rope_shape8"] = (c[k] - c[np.maximum(k - 8, 0)]) / np.minimum(k, 8); e["rope_area"] = 1 - e["rope_rel"]; out.append(e)
    return out


def pers(s): return np.r_[np.minimum(s[:-1], s[1:]), 0]          # alarm at t needs s_t and s_t+1 over the line


def first(s, thr):
    p = pers(s); p[:2] = 0; k = np.where(p > thr)[0]; return int(k[0]) if len(k) else None


def thresholds():
    _, _, tr, cal = V.split(); E = eps("real_train"); C = [E[i] for i in np.where(cal)[0]]
    return {k: float(sorted(max(pers(e[k])[2:]) for e in C)[-2]) for k in SIG}


if __name__ == "__main__":
    thr = thresholds(); print("thresholds", {k: round(v, 3) for k, v in thr.items()}); out = dict(thr=thr, src={})
    for f in sorted(glob.glob(str(S / "*.npz"))):
        n = Path(f).stem
        if n == "real_train": continue
        E = eps(n); fire = [None] * len(E)
        if not n.startswith("real"):
            src = str(np.load(V.M / f"{n}.npz")["src"]); fire = [e["first_fire"] if e["first_fire"] is not None and e["first_fire"] >= 0 else None for e in json.load(open(src.replace(".npz", ".score.json")))["episodes"]]
        rows = []
        for e, ff in zip(E, fire):
            a = {k: first(e[k], thr[k]) for k in SIG}; any_ = min([v for v in a.values() if v is not None], default=None); rows.append(dict(first=a, any=any_, fire=ff))
        out["src"][n] = rows; N = len(rows); pre = lambda r: r["any"] is not None and (r["fire"] is None or r["any"] <= r["fire"])
        print(f"{n:36s} eps {N:3d} | alarm at all: " + " ".join(f"{k} {sum(r['first'][k] is not None for r in rows):3d}" for k in SIG) + f" any {sum(r['any'] is not None for r in rows):3d}"
              + (f" | fired {sum(r['fire'] is not None for r in rows):2d} (median {np.median([r['fire'] for r in rows if r['fire'] is not None]):.0f}) | alarm before / at the first fire {sum(pre(r) for r in rows if r['fire'] is not None):2d}"
                 f" | median first alarm {np.median([r['any'] for r in rows if r['any'] is not None]) if any(r['any'] is not None for r in rows) else float('nan'):.0f}" if not n.startswith("real") else ""))
    (V.O / "res/eval.json").write_text(json.dumps(out))
