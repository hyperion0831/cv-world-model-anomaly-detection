"""fig_fires.py: held-out run noebm_s44, fire frames the reward model called success (S >= 0.90): verifier V1 (seed 0) right and wrong,
real and false (labeller consensus) -> fig/fires_verifier.png (clamp crop x3, caption = consensus letters, verifier p)"""
import sys, json
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); import verifier as VF; from label_fire import crop
O = VF.O; K = json.load(open(O / "res/fire_label/key.json")); C = json.load(open(O / "res/fire_label/consensus.json"))
Xb, Yb, Cb = VF.bc_data(); R = VF.fire_data(); trn = [r for r in R if r["run"] in ("noebm_s43", "ebm_matched_lam3_s42")]; test = [r for r in R if r["run"] == "noebm_s44"]
Xr = np.array([r["crops"][c] for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])]); Yr = np.array([r["lab"][c] for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])], np.float32)
Cr = np.array([c for r in trn for c in (0, 1) if not np.isnan(r["lab"][c])])
m = VF.train(np.r_[Xb, Xr], np.r_[Yb, Yr], np.r_[Cb, Cr], np.r_[np.ones(len(Xb)), np.full(len(Xr), len(Xb) / len(Xr) / 2)], 0); p = VF.p_success(m, test)
cache = {}
def frame(i):
    k = K[i]; a, b = k["src"].rsplit("_step_", 1)
    if k["src"] not in cache: cache[k["src"]] = np.load(VF.EV / VF.RUNS[a] / f"step_{b}.npz")["frames"]
    return cache[k["src"]][k["ep"], k["t"]]
groups = [("false fire, verifier rejects", [r for r, q in zip(test, p) if not r["real"] and q < .5][:6]),
          ("false fire, verifier accepts", [r for r, q in zip(test, p) if not r["real"] and q >= .5][:3]),
          ("real fire, verifier keeps", [r for r, q in zip(test, p) if r["real"] and q >= .5][:6]),
          ("real fire, verifier rejects", [r for r, q in zip(test, p) if r["real"] and q < .5][:3])]
pp = {r["id"]: q for r, q in zip(test, p)}; rows = []
for title, rs in groups:
    cells = []
    for r in rs:
        c = crop(frame(r["id"]), r["id"]); cv2.rectangle(c, (0, c.shape[0] - 30), (c.shape[1], c.shape[0] - 12), (0, 0, 0), -1)
        cv2.putText(c, f"L1 {C[r['id']]['L1']} L2 {C[r['id']]['L2']}  verifier {pp[r['id']]:.2f}", (3, c.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, .42, (255, 255, 255), 1, cv2.LINE_AA); cells.append(c)
    while len(cells) < 6: cells.append(np.zeros_like(cells[0]) if cells else np.zeros((198, 204, 3), np.uint8))
    bar = np.zeros((24, 6 * cells[0].shape[1], 3), np.uint8); cv2.putText(bar, f"{title} ({len(rs)} shown)", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 1, cv2.LINE_AA)
    rows += [bar, np.hstack(cells)]
cv2.imwrite(str(O / "fig/fires_verifier.png"), np.vstack(rows))
print("false rejected", sum(1 for r, q in zip(test, p) if not r["real"] and q < .5), "/", sum(not r["real"] for r in test), "| real kept", sum(1 for r, q in zip(test, p) if r["real"] and q >= .5), "/", sum(r["real"] for r in test))
