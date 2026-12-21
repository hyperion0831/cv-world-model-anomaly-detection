"""calib_pusht.py (2026-12-21): how many REAL episodes does the PushT detector need for its thresholds?  n of the 47 calibration episodes without replacement, thresholds
= 2nd largest episode peak of SHAPE and GRU (final.py), 200 draws; measured on the 300 labelled clips and the 51 real validation episodes.  The other real training episodes
trained the VAE and the GRU, so they cannot serve as calibration episodes; near n = 47 the draws are almost the same set and the band shrinks for that reason alone.
-> res/calib_pusht.json"""
import json
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[1]; V = Path("/home/yiru/Documents/iws_dice/outputs/vlm_testset_20261207"); D = {k: np.load(O / f"res/scores_{k}.npz", allow_pickle=True) for k in ("cal", "val", "clips")}
pk = lambda z: np.array([[a.max(), np.minimum(b[4:-1], b[5:]).max()] for a, b in zip(z["shape"], z["gru"])]); C, VA, Q = (pk(D[k]) for k in ("cal", "val", "clips")); lab = np.array([c["label"] for c in json.load(open(V / "testset.json"))])
thr = lambda X: np.sort(X, 0)[-2]; ev = lambda t: [float((Q[lab == "squeezed"] > t).any(1).mean()), float((Q[lab == "intact"] > t).any(1).mean()), float((VA > t).any(1).mean())]; print("paper", thr(C), ev(thr(C)))
rng = np.random.default_rng(0); out = dict(paper=ev(thr(C)), n_broken=int((lab == "squeezed").sum()), n_intact=int((lab == "intact").sum()), n_val=len(VA), pools={"cal": {}})
for n in (2, 3, 5, 10, 15, 20, 30, 40, 47):
    R = np.array([ev(thr(C[rng.choice(47, n, replace=False)])) for _ in range(200)]); out["pools"]["cal"][n] = R.tolist(); q = lambda j: f"{np.median(R[:, j]):.2f} [{np.percentile(R[:, j], 5):.2f}, {np.percentile(R[:, j], 95):.2f}]"; print(f"n {n:2d} | caught {q(0)} | intact clips {q(1)} | real val {q(2)}")
json.dump(out, open(O / "res/calib_pusht.json", "w"))
