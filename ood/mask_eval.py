"""mask_eval.py (2026-12-06): score the mask-latent-GRU prototypes (ood/mask_gru.py). iws python: ood/mask_eval.py
Thresholds: the largest episode score over the 47 REAL calibration episodes (held out of training), per method -- no dream frame is used. An alarm needs `NEED` steps in a row.
Tested on: 51 real val episodes (false alarms), the dream episodes up to their success, and corrupted real val episodes where the change takes m steps."""
import glob, json, sys
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); sys.path.append("/mnt/slow/iws_data/outputs/10-16/jump_rate/code")   # objective_events
import ood.mask_gru as g
import ood.mask_gru2 as g2
from ood.tshape import fit
from objective_events import events
D, OLD, JR = g.D, REPO / "outputs/diagnostics/ood_real_20261206", Path("/mnt/slow/iws_data/outputs/10-16/jump_rate")
NEED = {"AE": 3, "predN": 2, "predA": 2, "clfN": 2, "clfA": 2, "JUMP": 1}
wrap = lambda d: np.abs((d + 180) % 360 - 180)


def jump(x):                                          # per step: largest T-template angle change against the last 4 steps (both T-like), deg
    f = np.array([fit(m) for m in x > 127]); i = np.nan_to_num(f[:, 0]); s = np.zeros(len(f), np.float32)
    for k in range(1, 5):
        ok = (i[k:] >= .75) & (i[:-k] >= .75); s[k:] = np.maximum(s[k:], np.where(ok, wrap(np.nan_to_num(f[k:, 1] - f[:-k, 1])), 0))
    return s


def run(x, c, a=None):
    x, c = np.asarray(x), np.asarray(c); s = g2.score(x, c, a); s["JUMP"] = jump(x)
    for k, n in NEED.items():                         # episode-ready score: the min of the last n steps
        if k in s:
            v = s[k]; s[k] = np.array([v[max(0, t - n + 1):t + 1].min() if t >= n - 1 else v.min() for t in range(len(v))])
    return s


if __name__ == "__main__":
    X, C, A, st, ends, tr, cal, val, (mu, sd) = g.load(); xn, cn = X.cpu().numpy(), C.cpu().numpy()
    real = lambda k: run(xn[st[k]:ends[k]], cn[st[k]:ends[k]], A[st[k]:ends[k]])
    S_cal, S_val = [real(k) for k in cal], [real(k) for k in val]; M = list(NEED); pk = lambda s, m: float(s[m].max()) if m in s and len(s[m]) else np.nan
    thr = {m: max(pk(s, m) for s in S_cal) for m in M}; thr["JUMP"] = 90.0
    print("thresholds", {m: round(thr[m], 3) for m in M}); print("cal median/90%", {m: np.percentile([pk(s, m) for s in S_cal], [50, 90]).round(3).tolist() for m in M})
    print("real val alarmed of", len(val), {m: sum(pk(s, m) > thr[m] for s in S_val) for m in M})
    G = {}

    def add(group, name, s, hit): G.setdefault(group, []).append((name, hit, s))
    L = json.load(open(REPO / "ood/probe_delta_labels.json")); order = json.load(open(OLD / "blind_order.json")); z = np.load(OLD / "delta_feat.npz"); ep = json.load(open(OLD / "delta_noebm14k_train30.json"))["episodes"]
    for lab in ("squeeze", "broken_other", "ambiguous", "intact"):
        for q in L[lab]:
            i = order[q]; m = z["eid"] == i; x, c = g.small(z["masks"][m]); h = ep[i]["hit"]; add("14k blind: " + lab, f"E{q}", run(x[:h + 1], c[:h + 1]), h)
    for f in sorted(glob.glob(str(D / "dream/*.masks.npz"))):
        q = np.load(f); raw = np.load(f.replace(".masks", "")); e = json.load(open(f.replace(".masks.npz", ".json")))["episodes"]; o = np.r_[0, np.cumsum(q["lens"])]; x, c = g.small(q["M"])
        for i, r in enumerate(e):
            h = r["hit"] if r["ok"] else r["steps"]; sl = slice(o[i], o[i] + h + 1); n = Path(f).name[:-10]
            add(f"{n}: " + ("win <60" if r["ok"] and h < 60 else "win >=60" if r["ok"] else "fail"), f"{n}|{i}", run(x[sl], c[sl], ((raw[f"a{i}"] - mu) / sd)[:h + 1]), h)
    z = np.load(OLD / "feat.npz"); FIT = {}
    for r in ("roll_all", "roll_noebm"):
        q = np.load(JR / f"audit/{r}_tshape.npz"); FIT.update({k: q[k] for k in q.files})
    for k, n in enumerate(z["name"]):
        if n == "real":
            continue
        tag, i = n.split("|"); d = JR / ("roll_noebm" if "42000" in tag else "roll_all"); rec = {e["entry"]: e["record"] for e in json.loads((d / f"{tag}.json").read_text())["entries"]}[int(i)]
        ok, h = rec["success"], rec["hit_at"]; j = ok and any(v["t_start"] < h for v in events(FIT[str(n)], .75)); x, c = g.small(z["masks"][z["eid"] == k]); e = h + 1 if ok else len(x)
        add("up5: " + ("fail" if not ok else "win <60 or jump" if j or h < 60 else "win 60-89" if h < 90 else "win >=90"), str(n), run(x[:e], c[:e]), h if ok else e)
    for grp, v in G.items():
        print(f"{grp:28s} n {len(v):3d} | " + " | ".join(f"{m} {sum(pk(s, m) > thr[m] for _, _, s in v):3d}" for m in M if m in v[0][2]) + " | medians " + " ".join(f"{m} {np.median([pk(s, m) for _, _, s in v]):.2f}" for m in M if m in v[0][2]))
    np.save(D / "eval.npy", dict(thr=thr, G={k: [(n, h, s) for n, h, s in v] for k, v in G.items()}, cal=S_cal, val=S_val), allow_pickle=True)
    print("--- corrupted REAL val episodes: the change takes m steps; alarmed of 51"); torch.manual_seed(1)
    for kind, nm in ((-1, "CONTROL: untouched, same warp"), (0, "rigid turn 70-180 deg"), (1, "blob morph to a turned T"), (2, "arm cut off"), (3, "stretch / shrink"), (4, "slides 8-25 px")):
        for m in (1, 4, 8, 16, 32):
            n = dict.fromkeys(M, 0)
            for k in val:
                y, c, _ = g2.corrupt(X[st[k]:st[k] + 100][None].float() / 255, C[st[k]:st[k] + 100][None], (kind,), torch.full((1,), .05, device="cuda"), start=40, steps=m); s = run((y[0] * 255).byte().cpu().numpy(), c[0].cpu().numpy(), A[st[k]:st[k] + 100])
                for q in M:
                    n[q] += s[q][38:].max() > thr[q]
            print(f"{nm:26s} m {m:2d}: " + " ".join(f"{q} {n[q]:2d}" for q in M), flush=True)
