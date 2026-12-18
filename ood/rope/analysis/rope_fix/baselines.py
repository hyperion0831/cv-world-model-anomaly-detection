"""baselines.py (2026-12-16): our object-level signals vs generic pixel-level anomaly signals, on the same footing (for the report's
method comparison). Every signal is a per-frame score; its alarm threshold = the second-largest per-episode peak over the 36 real
calibration episodes, an alarm needs two consecutive frames over it (ood_rope evaluate.pers) -- exactly as AREA / CONN / DRIFT.
  DIFF   mean |gray_t - gray_t-1| (0-1)                                  "something changed fast"
  FLOW   mean |gray_t - warp(gray_t-1, Farneback flow t-1 -> t)|        appearance change that motion does not explain
  PCA    reconstruction error of the 64x64 gray frame by 32 principal components of the real training frames (not the calibration
         episodes)                                                         "not like the real frames"
  AREA, CONN (+ white fingers), DRIFT, OURS = any of the three (score = max of score / threshold)
Evaluated on: the 123 blind-labelled 8-frame windows of ood_rope (broken vs intact by the L1+L2 consensus and by the 4-labeller
consensus): AUROC of the window score (max over the window), caught / false alarms at the threshold; real_val and BC episodes with an
alarm.  -> res/baselines.json, printed table"""
import json, os, sys
from pathlib import Path
import numpy as np, cv2, zarr
os.environ["CONN_WHITE"] = "1"
sys.path.insert(0, str(Path(__file__).parent)); import conn as CN, clamp_drift as DR
from imagecodecs.numcodecs import register_codecs; register_codecs()
O = CN.O; OR = CN.OR; E = CN.E; RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"
WL = OR / "res/label"; wk = json.load(open(WL / "key.json")); WIN = {n: json.load(open(WL / f"labels_{n}.json")) for n in ("L1", "L2", "S1", "S2")}
_, _, tr, cal = CN.V.split()


def frames(name):
    if name.startswith("real_"):
        g = zarr.open(f"{RD}/{name[5:]}/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]; F = g["data"]["camera_0_color"][:]
        return [F[a:b] for a, b in zip(np.r_[0, e[:-1]], e)]
    return list(np.load(str(np.load(OR / f"res/masks/{name}.npz")["src"]))["frames"])


def gray(F): return np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in F]).astype(np.float32) / 255


def diff_flow(F):
    G = gray(F); U = (G * 255).round().astype(np.uint8); d = np.zeros(len(G)); fl = np.zeros(len(G)); h, w = G.shape[1:]; yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    for t in range(1, len(G)):
        d[t] = np.abs(G[t] - G[t - 1]).mean()
        f = cv2.calcOpticalFlowFarneback(U[t], U[t - 1], None, .5, 3, 9, 3, 5, 1.1, 0)       # for each pixel of t: where it was in t-1 (8-bit input)
        wp = cv2.remap(G[t - 1], xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fl[t] = np.abs(G[t] - wp).mean()
    return d, fl


C = O / "res/baselines"; C.mkdir(exist_ok=True)
REAL_TRAIN = frames("real_train")
small = lambda F: np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (64, 64), interpolation=cv2.INTER_AREA) for f in F]).reshape(len(F), -1).astype(np.float32) / 255
Xfit = np.concatenate([small(e[::4]) for e, c in zip(REAL_TRAIN, cal) if not c]); mu = Xfit.mean(0)
_, _, Vt = np.linalg.svd(Xfit - mu, full_matrices=False); P = Vt[:32]
pca = lambda F: (lambda X: (((X - mu) - ((X - mu) @ P.T) @ P) ** 2).mean(1))(small(F))


def scores(name):
    f = C / f"{name}.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True); return {k: list(z[k]) for k in ("diff", "flow", "pca")}
    Es = REAL_TRAIN if name == "real_train" else frames(name); out = {"diff": [], "flow": [], "pca": []}
    for F in Es:
        d, fl = diff_flow(F); out["diff"].append(d); out["flow"].append(fl); out["pca"].append(pca(F))
    np.savez(f, **{k: np.array(v, dtype=object) for k, v in out.items()}); return out


def ours(name):
    return {"area": [a["rope_area"] for a in E.eps(name)], "conn": CN.eps(name), "drift": DR.drift(name)}


def thr_of(eps_cal): return float(sorted(max(E.pers(np.asarray(e, float))[2:]) for e in eps_cal)[-2])


S = {}
def allsig(name):
    if name not in S:
        S[name] = {**scores(name), **ours(name)}
    return S[name]


rt = allsig("real_train"); SIGS = ("diff", "flow", "pca", "area", "conn", "drift")
TH = {k: thr_of([e for e, c in zip(rt[k], cal) if c]) for k in SIGS}
print("thresholds", {k: round(v, 4) for k, v in TH.items()})


def comb(sig):     # OURS = max over area / conn / drift of score / threshold
    return [np.max([np.asarray(sig[k][i], float) / TH[k] for k in ("area", "conn", "drift")], 0) for i in range(len(sig["area"]))]


def win_score(name, k, ep, t0):
    sig = allsig(name); s = comb(sig)[ep] if k == "ours" else np.asarray(sig[k][ep], float)
    p = E.pers(s); p[:2] = 0; return float(p[t0:t0 + 8].max())


def auroc(pos, neg):
    pos, neg = np.asarray(pos), np.asarray(neg); return float(((pos[:, None] > neg[None]).sum() + .5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg)))


res = {}
for tag, names in (("L1+L2", ("L1", "L2")), ("4 labellers", ("L1", "L2", "S1", "S2"))):
    lab = {}
    for i, k in wk.items():
        if k["g"] == "D": continue
        ls = [WIN[n][i]["label"] for n in names]
        if len(set(ls)) == 1 and ls[0] in ("broken", "intact"): lab[i] = ls[0]
    res[tag] = {}
    print(f"\nwindows by the {tag} consensus: broken {sum(v == 'broken' for v in lab.values())}, intact {sum(v == 'intact' for v in lab.values())}")
    print(f"  {'signal':6s} AUROC | at the threshold: broken caught, intact alarmed")
    for k in SIGS + ("ours",):
        sc = {i: win_score(wk[i]["src"], k, wk[i]["ep"], wk[i]["t0"]) for i in lab}; th = 1.0 if k == "ours" else TH[k]
        pos = [sc[i] for i in lab if lab[i] == "broken"]; neg = [sc[i] for i in lab if lab[i] == "intact"]
        r = dict(auroc=auroc(pos, neg), caught=int(sum(x > th for x in pos)), n_broken=len(pos), false=int(sum(x > th for x in neg)), n_intact=len(neg)); res[tag][k] = r
        print(f"  {k:6s} {r['auroc']:.3f} | {r['caught']}/{r['n_broken']}, {r['false']}/{r['n_intact']}")
print("\nepisodes with an alarm (real / BC: false alarms by construction)")
fa = {}
for n in ("real_val", "bc_base_s0", "bc_base_s1"):
    sig = allsig(n); row = {}
    for k in SIGS + ("ours",):
        ss = comb(sig) if k == "ours" else [np.asarray(x, float) for x in sig[k]]; th = 1.0 if k == "ours" else TH[k]
        row[k] = sum(E.first(s, th) is not None for s in ss)
    fa[n] = row; print(f"  {n:12s} " + " ".join(f"{k} {v}/{len(sig['area'])}" for k, v in row.items()))
json.dump(dict(thr=TH, windows=res, false_alarm_eps=fa), open(O / "res/baselines.json", "w"), indent=1)
