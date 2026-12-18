"""label_fixwin.py (2026-12-18): blind broken / intact windows of the rope RL runs WITH the fixes (V, VHD; eval seed 0, checkpoints 2k-20k),
to ask whether the detector still works on a policy that was trained against it (VHD ends episodes on its alarms; V never saw it).
Same window and sheet format as ood_rope label_set.py / sheets.py (8 consecutive frames t0..t0+7, 224 px each, 4 windows per sheet) and the
same labeller instructions. Groups, fixed before labelling (seed 1218), per run:
  A  the 8 frames up to and including the first success-head fire (what training sees last)                    20
  B  around the first detector alarm (t0 = alarm frame - 3), any signal                                       15 (or all, if fewer)
  C  after the fire, 8 frames with no detector pair over the line (signals from res/det, detect_npz.py)       25
-> res/fix_win/windows.json, key.json (id -> run, step, ep, t0, group, signals over the line), sheet_NN.png"""
import json
from pathlib import Path
import numpy as np, cv2
O = Path(__file__).resolve().parents[1]; W_ = O / "res/fix_win"; W_.mkdir(parents=True, exist_ok=True)
FX = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_fix_20261216/eval")
RUNS = {"fixV": FX / "yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828", "fixVHD": FX / "yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658"}
THR = {"area": 0.297, "conn": 0.237, "drift": 7.99}           # = rope_detector.THR (checked below)
PX, N = 224, dict(A=20, B=15, C=25)


def pairs(D, k):                                               # p[j] = min(s[j], s[j+1]) (pair ending at frame j+1), as detect_npz.first
    s = D[k]; p = np.minimum(s[:, :-1], s[:, 1:]); p[:, :2] = 0; return p


if __name__ == "__main__":
    import sys; sys.path.insert(0, "/home/yiru/Documents/wt_rope_fix/rl/dice/yam_rope"); from rope_detector import THR as T0
    assert all(abs(T0[k] - THR[k]) < 1e-3 for k in THR), T0
    rng = np.random.default_rng(1218); W = []
    for run, d in RUNS.items():
        A, B, C = [], [], []
        for st in range(2000, 20001, 2000):
            sc = json.load(open(d / f"step_{st}_s0.score.json"))["episodes"]; D = np.load(O / f"res/det/{run}_step{st}_s0.npz")
            P = {k: pairs(D, k) for k in THR}; over = np.any([P[k] > THR[k] for k in THR], 0)           # (E, T)
            for i, e in enumerate(sc):
                f = e["first_fire"]
                if f > 0: A.append((st, i, max(0, f - 7)))
                if D["first"][i] >= 0: B.append((st, i, int(np.clip(D["first"][i] + 1 - 3, 0, 193))))
                if f > 0:
                    ok = [t0 for t0 in range(f + 1, 194) if not over[i, max(t0 - 1, 0):t0 + 7].any()]
                    if ok: C.append((st, i, int(rng.choice(ok))))
        for g, L in (("A", A), ("B", B), ("C", C)):
            for j in rng.choice(len(L), min(N[g], len(L)), replace=False):
                st, i, t0 = L[j]; W.append(dict(run=run, step=st, ep=i, t0=t0, g=g))
        print(run, "candidates A", len(A), "B", len(B), "C", len(C))
    rng.shuffle(W); key = {}; sheets = []
    for n, w in enumerate(W):
        wid = f"X{n:03d}"; D = np.load(O / f"res/det/{w['run']}_step{w['step']}_s0.npz")
        w["over"] = sorted(k for k in THR if (pairs(D, k)[w["ep"], max(w["t0"] - 1, 0):w["t0"] + 7] > THR[k]).any()); key[wid] = w
    cache = {}
    for s in range(0, len(W), 4):
        rows = []
        for wid in list(key)[s:s + 4]:
            w = key[wid]; p = RUNS[w["run"]] / f"step_{w['step']}_s0.npz"
            fr = cache.setdefault(str(p), np.load(p)["frames"])[w["ep"]]
            r = np.concatenate([np.pad(cv2.resize(fr[min(t, len(fr) - 1)], (PX, PX), interpolation=cv2.INTER_CUBIC), ((0, 0), (0, 4), (0, 0)), constant_values=255)
                                for t in range(w["t0"], w["t0"] + 8)], 1)
            bar = np.full((26, r.shape[1], 3), 255, np.uint8); cv2.putText(bar, f"{wid}   (frames 1-8, 0.1 s apart)", (6, 19), 0, .65, (0, 0, 0), 2)
            rows += [bar, r, np.full((10, r.shape[1], 3), 255, np.uint8)]                      # as ood_rope sheets.py
        cv2.imwrite(str(W_ / f"sheet_{s // 4:02d}.png"), np.vstack(rows)[:, :, ::-1])
    json.dump([dict(id=i, run=w["run"], step=w["step"], ep=w["ep"], t0=w["t0"]) for i, w in key.items()], open(W_ / "windows.json", "w"), indent=0)
    json.dump(key, open(W_ / "key.json", "w"), indent=0)
    print(len(W), "windows,", (len(W) + 3) // 4, "sheets; groups", {g: sum(w["g"] == g for w in W) for g in "ABC"})
