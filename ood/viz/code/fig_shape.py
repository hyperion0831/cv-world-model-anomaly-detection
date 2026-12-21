"""fig_shape.py (2026-12-21): what the two PushT checks see.  Columns: a real frame, an intact dream, and the three kinds of broken dream in the 300 labelled clips (missing part, melted, swapped).  Rows: frame, SAM3
mask, what the mask VAE (trained on real masks only) makes of it, the difference; below: SHAPE and GRU as score / alarm line.  Which clip: a rule -- per kind the clip whose episode score (max of the two) is the
median of its kind, at the frame where that score peaks; real = the median episode of the 51 validation episodes.  Python: iws env.  -> fig/shape_checks.{pdf,png}"""
import json, sys
from pathlib import Path
sys.argv = ["x", "none"]; src = (Path(__file__).parent / "pusht_scores.py").read_text().split('if sys.argv[1] == "base"')[0]; exec(compile(src, str(Path(__file__).parent / "pusht_scores.py"), "exec"))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
TH = json.load(open(O / "res/thr_pusht.json")); T = json.load(open(V / "testset.json")); Z = {k: np.load(O / f"res/scores_{k}.npz", allow_pickle=True) for k in ("clips", "val")}
def rel(sh, gr): g_ = np.r_[np.full(5, -9.), np.minimum(gr[4:-1], gr[5:])]; return sh / TH["SHAPE"], g_ / TH["GRU"]
C = {k: [rel(a, b) for a, b in zip(Z[k]["shape"], Z[k]["gru"])] for k in Z}; top = lambda c: np.maximum(*c); X_, _, _, st, ends, tr, cal, val, _ = g.load(); del X_; RM = np.load(g.D / "real_masks.npz")["M"]; IW = Path("/home/yiru/Documents/interactive_world_sim"); sys.path.insert(0, str(IW))
import zarr; from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs; register_codecs()          # real_frames.npy (mask_data.py dump) is gone: the frame is read from the val split itself
ZV = zarr.open(zarr.ZipStore(str(IW / "data/v2/val/cache.zarr.zip"), mode="r"), "r")["data/camera_1_color"]; o0 = int(st[val[0]])
def median(ids, key): q = sorted(ids, key=lambda i: top(C[key][i]).max()); return q[len(q) // 2]
i = median(range(len(val)), "val"); t = int(top(C["val"][i]).argmax()); col = [("real robot", ZV[int(st[val[i]]) - o0 + t], RM[st[val[i]] + t], [c[t] for c in C["val"][i]])]
for nm, sel in (("intact dream", lambda c: c["label"] == "intact"), ("missing part", lambda c: c["kind"] == "缺块"), ("melted", lambda c: c["kind"] == "融化"), ("swapped", lambda c: c["kind"] == "互换")):
    ids = [j for j, c in enumerate(T) if sel(c) and (nm == "intact dream" or c["label"] == "squeezed")]; j = median(ids, "clips"); z = np.load(V / f"testset/{T[j]['id']}.npz"); t = int(top(C["clips"][j]).argmax()); col.append((nm, z["frames"][t], z["masks"][t], [c[t] for c in C["clips"][j]]))
    print(nm, "n", len(ids), T[j]["id"], "frame", t, "of", T[j]["steps"], [round(float(c[t]), 2) for c in C["clips"][j]], "| kind caught by SHAPE", sum(C["clips"][q][0].max() > 1 for q in ids), "GRU", sum(C["clips"][q][1].max() > 1 for q in ids), "either", sum(top(C["clips"][q]).max() > 1 for q in ids))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"], "font.size": 7, "pdf.fonttype": 42}); INK, RED = np.array([47, 109, 181]) / 255, np.array([169, 42, 32]) / 255
fig, ax = plt.subplots(4, 5, figsize=(3.5, 3.02), gridspec_kw=dict(wspace=.05, hspace=.05, left=.115, right=.995, top=.945, bottom=.108)); paint = lambda m, c: 1 - m[..., None] * (1 - c)
for c, (nm, fr, m, s) in enumerate(col):
    x, cen = g.small(m[None]); x = torch.as_tensor(x).to(dev).float() / 255
    with torch.no_grad(): y = torch.sigmoid(ae.dec(ae.enc(x)[0]))
    a, b = x[0].cpu().numpy(), y[0].cpu().numpy(); cx, cy = np.round(cen[0]).astype(int); f = np.pad(np.asarray(fr), ((32, 32), (32, 32), (0, 0)), mode="edge")[cy:cy + 64, cx:cx + 64]; d = np.abs(a - b)
    for r, im in enumerate((f, paint(a, INK * 0 + .25), paint(b, INK), paint(np.minimum(a, b), np.full(3, .82)) * (1 - d[..., None]) + d[..., None] * RED)):
        q = ax[r, c]; q.imshow(np.clip(im, 0, 1) if r else im, interpolation="lanczos" if r == 0 else "nearest"); q.set_xticks([]); q.set_yticks([]); [(sp.set_color("#c8c8c8"), sp.set_linewidth(.6)) for sp in q.spines.values()]
    ax[0, c].set_title(nm, fontsize=6.8, pad=2.5)
    for k, (lab, v) in enumerate(zip(("SHAPE", "GRU"), s)): ax[3, c].text(.5, -.10 - .19 * k, f"{max(v, 0):.1f}" + ("  alarm" if v > 1 else ""), transform=ax[3, c].transAxes, ha="center", va="top", fontsize=6.4, color="#a92a20" if v > 1 else "#444444", fontweight="bold" if v > 1 else "normal")
for r, n in enumerate(("frame", "SAM3 mask", "VAE output", "difference")): ax[r, 0].set_ylabel(n, fontsize=6.8, labelpad=3)
for k, lab in enumerate(("SHAPE", "GRU")): ax[3, 0].text(-.06, -.10 - .19 * k, lab, transform=ax[3, 0].transAxes, ha="right", va="top", fontsize=6.4, color="#444444")
for e in ("pdf", "png"): fig.savefig(O / f"fig/shape_checks.{e}", dpi=400)
