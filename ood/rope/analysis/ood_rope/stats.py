"""stats.py: plain per-frame mask statistics (no learning), real vs dream, to see what the dream does to the rope and the clips.
  rope area / its median over the first 5 frames of the episode; rope pieces = connected components of the 3x3-dilated mask with >= 8 px; clip instances with score >= 0.5"""
import sys, glob
from pathlib import Path
import numpy as np, cv2
O = Path(__file__).resolve().parents[1]; M = O / "res/masks"


def per_frame(name):
    z = np.load(M / f"{name}.npz"); R = np.unpackbits(z["rope"], -1)[..., :128]; L = z["ep_len"]; a = R.reshape(len(R), -1).sum(1).astype(float); k = np.ones((3, 3), np.uint8); pcs = np.zeros(len(R), int)
    for i, m in enumerate(R):
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(m, k)); pcs[i] = int((st[1:, 4] >= 8).sum())
    cn = np.bincount(z["ci_frame"][z["ci_score"] >= .5], minlength=len(R)); st0 = np.r_[0, np.cumsum(L)[:-1]]; rel = np.zeros(len(R))
    for s, l in zip(st0, L):
        rel[s:s + l] = a[s:s + l] / max(np.median(a[s:s + 5]), 1)
    return dict(area=a, rel=rel, pieces=pcs, clips=cn, L=L, st=st0, rope_n=z["rope_n"], rope_s=z["rope_s"])


if __name__ == "__main__":
    for f in sorted(glob.glob(str(M / "*.npz"))):
        n = Path(f).stem; d = per_frame(n); T = d["L"][0]; ph = lambda q, lo, hi: np.concatenate([q[s + lo:s + min(hi, l)] for s, l in zip(d["st"], d["L"])])
        for lo, hi in ((0, 30), (30, 100), (100, 201)):
            r, p, c = ph(d["rel"], lo, hi), ph(d["pieces"], lo, hi), ph(d["clips"], lo, hi)
            print(f"{n:34s} t {lo:3d}-{hi:3d} | rope area/start p5 {np.percentile(r, 5):.2f} median {np.median(r):.2f} | <0.5: {(r < .5).mean():.3f} | pieces 0/1/2/3+: {(p == 0).mean():.3f} {(p == 1).mean():.3f} {(p == 2).mean():.3f} {(p >= 3).mean():.3f} | clips>=.5 mean {c.mean():.2f}")
