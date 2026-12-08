"""turn_rate.py EVAL_NPZ... (2026-12-06): a check that does not use the GRU: how fast the T turns (rigid-template angle of rigid_check.py, 4-deg grid), largest turn within 6 steps of each episode, next to the alarm. A pushed T turns
< 45 deg in 0.6 s in the 20 demos (printed first); a squeeze flips it by ~90 deg or more."""
import json, sys
from pathlib import Path
import h5py, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ood.rigid_check as rc
from ood.mask_gru4 import CHK
REPO = Path(__file__).resolve().parents[1]; un = lambda M: np.unpackbits(M, axis=-1)[..., :128]; w = lambda d: (d + 180) % 360 - 180


def turn(fr, m, n=6):
    a = rc.check(fr, m)["ang"]; d = np.abs(w(a[n:] - a[:-n])) if len(a) > n else np.zeros(1); s = np.abs(w(np.diff(a))); return int(d.max()), int(d.argmax()) + n + 1, int(s.max()), int(s.argmax()) + 2


if __name__ == "__main__":
    q = np.load(CHK / "ours_medium_up11_20261206.masks.npz"); o = np.r_[0, np.cumsum(q["lens"])]; R = []
    for i, n in enumerate(q["names"]):
        with h5py.File(REPO / f"data/wm_demos/ours_medium_up11_20261206/{n}.hdf5") as h:
            R.append(turn(h["obs/images/top_pov"][:], un(q["M"][o[i]:o[i + 1]]))[0])
    print("20 demos, largest turn in 6 steps:", sorted(R))
    for f in sys.argv[1:]:
        z, J = np.load(f), json.load(open(f.replace(".npz", ".json")))["episodes"]
        for i, e in enumerate(J):
            t = turn(z[f"f{i}"], un(z[f"m{i}"])); print(Path(f).stem, i, "WIN" if e["success"] else "fail", e["steps"], "alarm", e["alarm"], f"| largest turn in 6 steps {t[0]} deg at {t[1]}, in 1 step {t[2]} at {t[3]}")
