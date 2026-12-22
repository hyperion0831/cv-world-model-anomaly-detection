"""data_pusht.py (2026-12-21): PushT pictures and curves for the report figures.  iws python (GPU).  Reuses viz_20261221/code: pusht_scores.py (networks, thresholds) and cz_compare.py (alarm / onset per dream).
checks: a real frame, an intact dream and the three kinds of broken dream, each the clip with the median episode score of its kind, at the frame where that score peaks (the same rule as fig_shape.py)."""
import json, sys
from pathlib import Path
import numpy as np
C_ = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/viz_20261221/code"); OUT = Path(__file__).resolve().parent / "data"
sys.argv = ["x", "none"]; exec(compile((C_ / "pusht_scores.py").read_text().split('if sys.argv[1] == "base"')[0], str(C_ / "pusht_scores.py"), "exec"), {**globals(), "__file__": str(C_ / "pusht_scores.py")}, G := {}); globals().update(G)
O = C_.parent; TH = json.load(open(O / "res/thr_pusht.json")); T = json.load(open(V / "testset.json")); Z = {k: np.load(O / f"res/scores_{k}.npz", allow_pickle=True) for k in ("clips", "val")}; A, J = {}, {}
def rel(sh, gr): return np.asarray(sh, float) / TH["SHAPE"], np.r_[np.full(5, 0.), np.minimum(gr[4:-1], gr[5:])] / TH["GRU"]
C = {k: [rel(a, b) for a, b in zip(Z[k]["shape"], Z[k]["gru"])] for k in Z}; top = lambda c: np.maximum(*c); _, _, _, st, ends, tr, cal, val, _ = g.load(); RM = np.load(g.D / "real_masks.npz")["M"]
IW = Path("/home/yiru/Documents/interactive_world_sim"); sys.path.insert(0, str(IW)); import zarr; from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs; register_codecs()
ZV = zarr.open(zarr.ZipStore(str(IW / "data/v2/val/cache.zarr.zip"), mode="r"), "r")["data/camera_1_color"]; o0 = int(st[val[0]])
def median(ids, key): q = sorted(ids, key=lambda i: C[key][i][0].max()); return q[len(q) // 2]      # by the SHAPE peak, the score the figure plots
def redraw(m):
    x, cen = g.small(m[None]); x = torch.as_tensor(x).to(dev).float() / 255
    with torch.no_grad(): y = torch.sigmoid(ae.dec(ae.enc(x)[0]))
    return x[0].cpu().numpy(), y[0].cpu().numpy(), np.round(cen[0]).astype(int)
def crop64(f, cen): return np.pad(np.asarray(f), ((32, 32), (32, 32), (0, 0)), mode="edge")[cen[1]:cen[1] + 64, cen[0]:cen[0] + 64]
i = median(range(len(val)), "val"); t = int(C["val"][i][0].argmax()); cols = [("real", ZV[int(st[val[i]]) - o0 + t], RM[st[val[i]] + t], [float(c[t]) for c in C["val"][i]])]
for nm, sel in (("intact", lambda c: c["label"] == "intact"), ("missing", lambda c: c["kind"] == "缺块"), ("melted", lambda c: c["kind"] == "融化"), ("swapped", lambda c: c["kind"] == "互换")):
    ids = [j for j, c in enumerate(T) if sel(c) and (nm == "intact" or c["label"] == "squeezed")]; j = median(ids, "clips"); z = np.load(V / f"testset/{T[j]['id']}.npz"); t = int(C["clips"][j][0].argmax())
    cols.append((nm, z["frames"][t], z["masks"][t], [float(c[t]) for c in C["clips"][j]])); J[nm] = dict(id=T[j]["id"], t=t, n=len(ids), policy=T[j]["policy"])
rd = [redraw(np.asarray(m)) for _, _, m, _ in cols]; A["checks_f"] = np.stack([crop64(f, r[2]) for (_, f, _, _), r in zip(cols, rd)]); A["checks_m"] = np.stack([r[0] for r in rd]); A["checks_r"] = np.stack([r[1] for r in rd]); J["checks"] = [(c[0], c[3]) for c in cols]
# teaser: clip v334 (arm B = unconstrained RL, labelled squeezed / melted): step 11 = the intact block between the grippers, step 32 = the same block, melted into a Y and not covered by a gripper
j = next(k for k, c in enumerate(T) if c["id"] == "v334"); z = np.load(V / "testset/v334.npz"); A["squeeze_f"], A["squeeze_m"] = z["frames"], np.asarray(z["masks"]); A["squeeze_s"] = np.stack(C["clips"][j]); J["squeeze"] = {k: T[j][k] for k in ("id", "policy", "label", "kind", "steps")}
r = redraw(A["squeeze_m"][32]); A["squeeze_x"], A["squeeze_r"], A["squeeze_c"] = r[0], r[1], r[2]; J["gru_top"] = sorted([(float(C["clips"][k][1].max()), T[k]["id"], int(C["clips"][k][1].argmax())) for k in range(len(T)) if T[k]["label"] == "squeezed"], reverse=True)[:8]
for _, cid, tt in J["gru_top"][:4]: zz = np.load(V / f"testset/{cid}.npz"); A[f"gru_{cid}_m"] = np.asarray(zz["masks"])[max(tt - 23, 0):tt + 1]; A[f"gru_{cid}_f"] = zz["frames"][tt]; A[f"gru_{cid}_all"] = zz["frames"][max(tt - 23, 0):tt + 1]
J["thr"] = {k: TH[k] for k in ("SHAPE", "GRU")}; A["cal_peaks"] = np.array(TH["cal_peaks"])
# timeline
import cv2; exec(compile((C_ / "cz_compare.py").read_text().split('if __name__')[0], str(C_ / "cz_compare.py"), "exec"), H_ := {"__file__": str(C_ / "cz_compare.py"), "__name__": "cz"}); R_, idx = H_["R"], H_["idx"]; D = {e["id"]: e for e in idx}; L0 = [r for r in R_ if r["method"] == "rl_noE"]
S = [r for r in L0 if r["squeezed"] and r["t_first"] >= 16]; dl = np.array([r["alarm"] - r["t_first"] for r in S]); near = np.abs(dl - np.median(dl)); tie = [r for r, v in zip(S, near) if v == near.min()]                 # 18 dreams tie at the median delay (2 or 3 steps before the onset): take the one whose block fits its initial shape worst
def cen(m, s=96): y, x = np.nonzero(m); return cv2.warpAffine(m.astype(np.uint8), np.float32([[1, 0, s / 2 - x.mean()], [0, 1, s / 2 - y.mean()]]), (s, s))
def rigid(tpl, m):                                                                                             # best IoU of the turned and shifted initial mask with the mask: 1 = the same rigid block
    a_ = cen(m); q = [cv2.warpAffine(tpl, cv2.getRotationMatrix2D((48, 48), th, 1), (96, 96)) for th in range(0, 360, 6)]; q = [np.roll(b_, (dy, dx), (0, 1)) for b_ in q for dx in (-4, -2, 0, 2, 4) for dy in (-4, -2, 0, 2, 4)]; return max((a_ & b_).sum() / (a_ | b_).sum() for b_ in q)
def fit(r): M_ = np.load(O / f"res/cz_masks/{r['id']}.npz")["M"]; M_ = np.unpackbits(np.ascontiguousarray(M_, np.uint8), axis=-1) if M_.shape[-1] == 16 else M_.astype(np.uint8); tpl = cen(M_[int(M_[:8].reshape(8, -1).sum(1).argmax())]); return float(np.mean([rigid(tpl, M_[t]) for t in range(r["alarm"], r["alarm"] + 9)]))
FT = {r["id"]: fit(r) for r in tie}; a = min(tie, key=lambda r: FT[r["id"]]); J["tl_rule"] = dict(tie=len(tie), fit={k_: round(v, 3) for k_, v in sorted(FT.items(), key=lambda x: x[1])})
I = [r for r in L0 if not r["squeezed"] and r["alarm"] is None and D[r["id"]]["first_success"] not in (None, -1)]; b = I[int(np.argsort([r["ours"] for r in I])[len(I) // 2])]; tb = int(np.argmax(b["o"][5:b["end"] + 1])) + 5
fr = lambda r, t: cv2.cvtColor(cv2.imread(D[r["id"]]["dir"] + f"/frames_clean/{t:06d}.png"), cv2.COLOR_BGR2RGB)
for n, r, t0 in (("a", a, max(a["t_first"], 20)), ("b", b, max(tb, 20))):
    ts = [a["alarm"] + q for q in (-6, -4, -2, 0, 2, 4)]; A[f"tl_{n}_f"] = np.stack([fr(r, t) for t in ts]); A[f"tl_{n}_o"] = r["o"].clip(0); J[f"tl_{n}"] = dict(id=r["id"], t=ts, center=int(t0), onset=r["t_first"], alarm=r["alarm"], first_success=D[r["id"]]["first_success"], n=len(S if n == "a" else I))
k = np.arange(-16, 17); UN = [r for r in L0 if not r["squeezed"]]; fa = np.array([r["alarm"] if r["alarm"] is not None else 10 ** 6 for r in UN]); A["tl_cum_un"] = np.array([np.mean([(fa <= r["t_first"] + q).mean() for r in S]) for q in k])     # unsqueezed dreams have no onset: read at the same dream steps, averaged over the 38 onsets
OA = np.array([r["o"][r["t_first"] + k] for r in S]).clip(0); neg = np.concatenate([r["o"][5:r["end"] + 1].clip(0) for r in L0 if not r["squeezed"]]); A["tl_c"] = np.percentile(OA, [25, 50, 75], axis=0); A["tl_neg"] = np.percentile(neg, [25, 50, 75]); J["tl_c"] = dict(n=len(S), over=int((OA[:, np.abs(k) <= 8] > 1).any(1).sum()), delay=float(np.median(dl)), n_neg=sum(not r["squeezed"] for r in L0))
A["tl_cum"] = np.array([(dl <= q).mean() for q in k]); J["tl_cum"] = dict(alarm_un=sum(r["alarm"] is not None for r in L0 if not r["squeezed"]), n_un=sum(not r["squeezed"] for r in L0), none=sum(r["alarm"] is None for r in S), first=sorted(int(x) for x in dl))
np.savez_compressed(OUT / "pusht.npz", **A); json.dump(J, open(OUT / "pusht.json", "w")); print({k: v.shape for k, v in A.items()}); print(J)
