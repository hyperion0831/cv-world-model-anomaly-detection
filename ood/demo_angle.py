"""demo_angle.py (2026-12-06): the T's turn in a folder of dream demos, read from the SAM3 masks of ood/check_demos.py (rigid-T template fit, not the HSV reading). iws python: ood/demo_angle.py DEMO_DIR"""
import glob, json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); sys.path.insert(0, "/mnt/slow/iws_data/outputs/10-16/jump_rate/code")
import ood.mask_gru as g
from tshape import fit
OUT = REPO / "outputs/diagnostics/ood_demo_check_20261206"; d = Path(sys.argv[1]); q = np.load(OUT / f"{d.name}.masks.npz"); o = np.r_[0, np.cumsum(q["lens"])]; x, c = g.small(q["M"]); W = lambda a: (a + 180) % 360 - 180; R = {}
for i, n in enumerate(q["names"]):
    F = np.array([fit(m) for m in np.asarray(x[o[i]:o[i + 1]]) > 127]); ok = F[:, 0] >= .6; ix = np.where(ok)[0]; th = F[ix, 1]; dt = W(np.diff(th)); un = np.r_[0, np.cumsum(dt)]; z = np.load(d / f"{n}.meta.npz")["pose_cxcytheta"]; hj = np.abs(W(np.diff(z[:, 2])))
    s = json.load(open(d / f"{n}.summary.json"))
    R[str(n)] = dict(iou=F[:, 0], ang=F[:, 1], ix=ix, un=un); print(f"{n} T {len(F):3d} net {un[-1]:7.1f} max {un.max():6.1f} min {un.min():7.1f} | biggest step {np.abs(dt).max():5.1f} at {ix[np.argmax(np.abs(dt)) + 1]:3d} (gap {np.diff(ix).max()}) | IoU min {F[:, 0].min():.2f} p5 {np.percentile(F[:, 0], 5):.2f} <.75: {(F[:, 0] < .75).sum():3d} <.6: {(F[:, 0] < .6).sum()} | HSV steps >60 deg: {(hj > 60).sum()} | template-HSV offset start {W(F[0, 1] - z[0, 2]):.0f} end {W(F[-1, 1] - z[-1, 2]):.0f}")
np.save(OUT / f"{d.name}.angle.npy", R, allow_pickle=True)
