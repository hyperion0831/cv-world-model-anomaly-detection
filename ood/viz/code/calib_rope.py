"""calib_rope.py (2026-12-21): how many REAL episodes does the rope detector need for its thresholds? (user 12-21: visualizations for our method; CPU)
n real episodes drawn without replacement, thresholds by the paper's rule (2nd largest episode peak of AREA, CONN, DRIFT; an alarm = two frames in a
row over the line), 200 draws per n.  Two pools: "cal" = the paper's 36 calibration episodes; "all" = all real training episodes (none of the three
signals is a trained network; the clamp map of DRIFT / CONN is built from real frames) so that n is not close to the whole pool.
Measured per draw: labelled 8-frame windows (L1+L2 consensus, baselines.py) broken caught / intact alarmed; real_val episodes and BC dreams with an alarm.
Python ~/venvs/sam3_est.  -> res/calib_rope.json"""
import json, os, sys
from pathlib import Path
import numpy as np
os.environ["CONN_WHITE"] = "1"; O = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(O.parent / "rope_fix_20261216/code")); import conn as CN, clamp_drift as DR
E, V, OR = CN.E, CN.V, CN.OR; WL = OR / "res/label"; wk = json.load(open(WL / "key.json")); WIN = {n: json.load(open(WL / f"labels_{n}.json")) for n in ("L1", "L2")}
K = ("area", "conn", "drift"); C = {}


def sig(name):
    if name not in C: C[name] = dict(area=[a["rope_area"] for a in E.eps(name)], conn=CN.eps(name), drift=DR.drift(name))
    return C[name]


def pers(s): p = E.pers(np.asarray(s, float)); p[:2] = 0; return p
def peaks(name): S = sig(name); return np.array([[pers(S[k][i]).max() for k in K] for i in range(len(S["area"]))])


_, _, tr, cal = V.split(); RT = peaks("real_train"); P = {"cal": RT[cal], "all": RT}; val = peaks("real_val"); bc = np.concatenate([peaks("bc_base_s0"), peaks("bc_base_s1")])
lab = {i: WIN["L1"][i]["label"] for i, k in wk.items() if k["g"] != "D" and WIN["L1"][i]["label"] == WIN["L2"][i]["label"] and WIN["L1"][i]["label"] in ("broken", "intact")}
W = np.array([[pers(sig(wk[i]["src"])[k][wk[i]["ep"]])[wk[i]["t0"]:wk[i]["t0"] + 8].max() for k in K] for i in lab]); br = np.array([lab[i] == "broken" for i in lab])
thr = lambda X: np.sort(X, 0)[-2]; ev = lambda t: [float((W[br] > t).any(1).mean()), float((W[~br] > t).any(1).mean()), float((val > t).any(1).mean()), float((bc > t).any(1).mean())]
print("paper thresholds", thr(P["cal"]).round(3), "windows broken", br.sum(), "intact", (~br).sum(), "| real val", len(val), "BC", len(bc), "| at the paper's thresholds", np.round(ev(thr(P["cal"])), 3), "| pool sizes", {k: len(v) for k, v in P.items()})
rng = np.random.default_rng(0); out = dict(paper_thr=thr(P["cal"]).tolist(), paper=ev(thr(P["cal"])), n_broken=int(br.sum()), n_intact=int((~br).sum()), n_val=len(val), n_bc=len(bc), cols=["broken caught", "intact alarmed", "real val alarmed", "BC dreams alarmed", "other real episodes alarmed"], paper_rest=float((RT[~cal] > thr(P["cal"])).any(1).mean()), pools={})
for nm, X in P.items():
    out["pools"][nm] = {}
    for n in (2, 3, 5, 10, 15, 20, 30, 36, 50, 75, 100, 150, 200):
        if n > len(X): continue
        R = []
        for _ in range(200):                                 # + column 4: the real training episodes that were not drawn (out of all 276): false alarms on many more real episodes than the 24 of real_val
            ix = rng.choice(len(X), n, replace=False); t = thr(X[ix]); rest = np.setdiff1d(np.arange(len(RT)), np.where(cal)[0][ix] if nm == "cal" else ix); R.append(ev(t) + [float((RT[rest] > t).any(1).mean())])
        R = np.array(R); out["pools"][nm][n] = R.tolist()
        q = lambda j: f"{np.median(R[:, j]):.2f} [{np.percentile(R[:, j], 5):.2f}, {np.percentile(R[:, j], 95):.2f}]"; print(f"{nm:3s} n {n:3d} | caught {q(0)} | intact {q(1)} | real val {q(2)} | BC {q(3)} | other real {q(4)}")
json.dump(out, open(O / "res/calib_rope.json", "w"))
