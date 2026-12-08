"""mask_eval3.py (2026-12-06): ood/mask_gru3.py against the jump rule and the VAE error. Threshold per method = the 2nd largest episode peak over the 47 real calibration episodes
(1 of 47 real episodes may alarm); NEED steps in a row. `up5` groups are TRAINING data of GRU-S / GRU-MS."""
import sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ood.mask_gru as g, ood.mask_gru2 as g2, ood.mask_gru3 as g3, ood.mask_eval as ev
import json, glob
D, OLD = g.D, ev.OLD; NEED = {"AE": 3, "GRU-M": 2, "GRU-S": 2, "GRU-MS": 2, "JUMP": 1}


def run(x, c):
    x, c = np.asarray(x), np.asarray(c); ae = g3._N.get("ae") or g.get_ae(); t = torch.as_tensor(x).cuda(); s = g3.score(x, c)
    with torch.no_grad():
        f = t.float() / 255; s["AE"] = (1 - g.iou(torch.sigmoid(ae.dec(ae.enc(f)[0])), f)).cpu().numpy()
    s["JUMP"] = ev.jump(x)
    for k, n in NEED.items():
        if k in s:
            v = s[k]; s[k] = np.array([v[max(0, i - n + 1):i + 1].min() if i >= 5 else v.min() for i in range(len(v))])
    return s


X, C, A, st, ends, tr, cal, val, _ = g.load(); xn, cn = X.cpu().numpy(), C.cpu().numpy(); S_cal = [run(xn[st[k]:ends[k]], cn[st[k]:ends[k]]) for k in cal]; S_val = [run(xn[st[k]:ends[k]], cn[st[k]:ends[k]]) for k in val]
M = [m for m in NEED if m in S_cal[0]]; pk = lambda s, m: float(s[m].max()); thr = {m: sorted(pk(s, m) for s in S_cal)[-2] for m in M}; thr["JUMP"] = 90.; print("thr", {m: round(v, 2) for m, v in thr.items()}); print("real val alarmed / 51", {m: sum(pk(s, m) > thr[m] for s in S_val) for m in M})
G = {}; L = json.load(open(g.REPO / "ood/probe_delta_labels.json")); order = json.load(open(OLD / "blind_order.json")); z = np.load(OLD / "delta_feat.npz"); ep = json.load(open(OLD / "delta_noebm14k_train30.json"))["episodes"]
for lab in ("squeeze", "broken_other", "ambiguous", "intact"):
    for q in L[lab]:
        i = order[q]; x, c = g.small(z["masks"][z["eid"] == i]); h = ep[i]["hit"]; G.setdefault("up11 14k blind " + lab, []).append((f"E{q}", h, run(x[:h + 1], c[:h + 1])))
for f in sorted(glob.glob(str(D / "dream/*.masks.npz"))):
    q = np.load(f); e = json.load(open(f.replace(".masks.npz", ".json")))["episodes"]; o = np.r_[0, np.cumsum(q["lens"])]; x, c = g.small(q["M"]); n = Path(f).name[:-10]
    for i, r in enumerate(e):
        h = r["hit"] if r["ok"] else r["steps"]; sl = slice(o[i], o[i] + h + 1); G.setdefault(f"up11 {n} " + ("win<60" if r["ok"] and h < 60 else "win>=60" if r["ok"] else "fail"), []).append((f"{n}|{i}", h, run(x[sl], c[sl])))
E = np.load(D / "eval.npy", allow_pickle=True).item()["G"]; z = np.load(OLD / "feat.npz"); nm = list(z["name"])
for grp in [k for k in E if k.startswith("up5")]:
    for n, h, _ in E[grp]:
        x, c = g.small(z["masks"][z["eid"] == nm.index(n)]); G.setdefault(grp, []).append((n, h, run(x[:h + 1], c[:h + 1])))
for grp, v in G.items():
    print(f"{grp:30s} n {len(v):3d} | " + " | ".join(f"{m} {sum(pk(s, m) > thr[m] for _, _, s in v):3d}" for m in M) + " | med " + " ".join(f"{np.median([pk(s, m) for _, _, s in v]):.1f}" for m in M))
auc = lambda p, n: round(float((np.array(p)[:, None] > np.array(n)[None]).mean()), 2)
print("AUROC blind squeeze vs intact", {m: auc([pk(s, m) for _, _, s in G["up11 14k blind squeeze"]], [pk(s, m) for _, _, s in G["up11 14k blind intact"]]) for m in M})
print("alarm lead (steps before success), blind squeeze", {m: sorted(h - int(np.argmax(s[m] > thr[m])) for _, h, s in G["up11 14k blind squeeze"] if pk(s, m) > thr[m]) for m in M})
np.save(D / "eval3.npy", dict(thr=thr, G=G, cal=S_cal, val=S_val), allow_pickle=True)
print("--- corrupted REAL val episodes, change takes m steps, alarmed of 51"); torch.manual_seed(1); phi = np.load(g3.JR / "audit/real_tshape.npz")["fit"]
for kind, name in ((-1, "control"), (0, "rigid turn"), (1, "blob morph"), (2, "arm cut"), (3, "stretch"), (4, "slide"), ("r", "control: rendered rigid T"), ("m", "articulated morph (squeeze-like)")):
    for m in ((4,) if kind in (-1, "r") else (2, 4, 8, 16, 24)):
        n = dict.fromkeys(M, 0)
        for j, k in enumerate(val):
            x, c = X[st[k]:st[k] + 80].float() / 255, C[st[k]:st[k] + 80]
            if kind in ("r", "m"):
                f = phi[st[cal[j % 47]]:st[cal[j % 47]] + 80, 1]; p = torch.from_numpy(np.radians(np.nan_to_num(f)) + np.pi / 2).float().cuda(); t = torch.arange(80).cuda(); al = ((t - 39) / m).clamp(0, 1) * (kind == "m"); y = g.recentre(g3.render(p, al.float(), torch.full((80,), 1. if j % 2 else -1.).cuda(), torch.full((80,), .5).cuda()), 0 * c)[0]; c = C[st[cal[j % 47]]:st[cal[j % 47]] + 80]
            else:
                y, c, _ = g2.corrupt(x[None], c[None], (kind,), torch.full((1,), .05).cuda(), start=40, steps=m); y, c = y[0], c[0]
            s = run((y * 255).byte().cpu().numpy(), c.cpu().numpy())
            for q in M:
                n[q] += s[q][38:].max() > thr[q]
        print(f"{name:34s} m {m:2d}: " + " ".join(f"{q} {n[q]:2d}" for q in M), flush=True)
