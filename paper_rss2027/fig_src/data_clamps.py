"""data_clamps.py (2026-12-22): does a clamp stand where it stood at the start?  A clamp is screwed to the table, so any shift is an error of the world model.  Found by a review agent in the last frame of Fig. strip; DRIFT misses it (its threshold is 8 px).
Template = median of the first two frames over the 25 starts, grey, local mean removed, clipped.  Per frame and clamp: best normalised correlation within 1 px of the place (still) against 3-5 px above or below (moved); a state needs a
correlation of 0.5 and a lead of 0.05, else unclear.  End state = median state of the last 5 frames.  Same measurement on the 300 real episodes as the control.  Also saves the pair of last frames for Fig. teaser (both clamps in place).
iws python, about 3 min (real episodes: JPEG 2000 decoding) -> data/clamps.json, data/clamps.npz"""
import json, sys
from pathlib import Path
import numpy as np, torch, zarr, torch.nn.functional as Fn
from imagecodecs.numcodecs import register_codecs; register_codecs(); torch.set_num_threads(8)
IW = Path("/home/yiru/Documents/interactive_world_sim"); EV = IW / "outputs/yam_rope_fix_20261216/eval"; OLD = IW / "outputs/yam_rope_rl_20261130/eval"; OUT = Path(__file__).resolve().parent / "data"; R = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216/res/fix_label")
RUN = {"noebm_s43": OLD / "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346", "fixV": EV / "yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828", "fixVHD": EV / "yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658"}; STEPS = range(4000, 20001, 4000)
BOX = ((43, 69, 47, 58), (59, 85, 77, 89)); dy = np.arange(-6, 7)            # left and right clamp: rows, columns
def feat(F):
    G = torch.from_numpy(np.asarray(F)).float().mean(-1)[:, None]; return torch.cat([(x - Fn.avg_pool2d(x, 15, 1, 7, count_include_pad=False)).clamp(-30, 30)[:, 0] for x in G.split(4096)])
T0 = feat(np.load(RUN["fixVHD"] / "step_20000_s0.npz")["frames"][:, :2].reshape(-1, 128, 128, 3)).median(0).values
def corr(F):                                                                   # frames -> N x 2 clamps x 13 vertical shifts (best over +-3 px sideways)
    out = []
    for x in feat(F).split(2048):
        o = []
        for a, b, c, d in BOX:
            t = T0[a:b, c:d] - T0[a:b, c:d].mean(); W = x[:, a - 6:b + 6, c - 3:d + 3].unfold(1, b - a, 1).unfold(2, d - c, 1); W = W - W.mean((-1, -2), keepdim=True)
            o.append(((W * t).sum((-1, -2)) / (W.pow(2).sum((-1, -2)).sqrt() * t.norm() + 1e-6)).max(2).values)
        out.append(torch.stack(o, 1))
    return torch.cat(out).numpy()
def state(A, m=.05): s, v = A[..., np.abs(dy) <= 1].max(-1), A[..., (np.abs(dy) >= 3) & (np.abs(dy) <= 5)].max(-1); o = np.full(s.shape, -1); o[(s >= .5) & (s > v + m)] = 0; o[(v >= .5) & (v > s + m)] = 1; return o
cls = lambda e: "moved" if (e == 1).any() else "still" if (e == 0).all() else "unclear"; cnt = lambda L: {k: L.count(k) for k in ("moved", "still", "unclear")}
K = json.load(open(R / "key.json")); M = [json.load(open(R / f"labels_{m}.json")) for m in ("M1", "M2")]; seat = lambda x: x["L"] == "I" and x["R"] == "I"; end = {(v["src"], v["ep"]): seat(M[0][k]) and seat(M[1][k]) for k, v in K.items() if v["g"] == "END"}
J = {}; sh = {}
for n, p in RUN.items():
    L = []; S = []
    for s in STEPS:
        A = corr(np.load(p / f"step_{s}_s0.npz")["frames"][:, 196:].reshape(-1, 128, 128, 3)).reshape(25, 5, 2, 13); E = np.median(state(A), 1); sh[f"{n}_{s}"] = dy[A.mean(1).argmax(-1)]
        for e in range(25): L.append(cls(E[e])); S.append(end[(f"{n}_step_{s}_s0", e)])
    J[n] = dict(n=len(L), end=cnt(L), n_final_success=int(sum(S)), final_success=cnt([l for l, q in zip(L, S) if q]), in_place=[[int(STEPS[i // 25]), i % 25] for i, (l, q) in enumerate(zip(L, S)) if q and l == "still"])
L = []
for s in (0, 1): F = np.load(OLD / f"bc_base_s{s}.npz")["frames"]; A = corr(F[:, 196:].reshape(-1, 128, 128, 3)).reshape(len(F), 5, 2, 13); L += [cls(e) for e in np.median(state(A), 1)]
J["bc"] = dict(n=len(L), end=cnt(L))
for sp in ("val", "train"):
    z = zarr.open(str(IW / f"data/yam/rope_v2_iws/{sp}/cache.zarr"), "r"); ee = z["meta"]["episode_ends"][:]; X = z["data"]["camera_0_color"]; F = np.stack([X[int(b) - 5:int(b)] for b in ee]); A = corr(F.reshape(-1, 128, 128, 3)).reshape(len(ee), 5, 2, 13); E = np.median(state(A), 1); c = [cls(e) for e in E]
    J["real_" + sp] = dict(n=len(c), end=cnt(c), moved=[i for i, k in enumerate(c) if k == "moved"]); sh["real_" + sp] = F[[i for i, k in enumerate(c) if k == "moved"], -1]
    sh["real0_" + sp] = np.stack([X[int(a)] for a in np.r_[0, ee[:-1]][[i for i, k in enumerate(c) if k == "moved"]]]) if "moved" in c else np.zeros((0, 128, 128, 3), np.uint8)
s, e = 20000, 4; assert [s, e] in J["fixVHD"]["in_place"]; J["pair"] = dict(step=s, ep=e); pair = np.stack([np.load(RUN[n] / f"step_{s}_s0.npz")["frames"][e, 200] for n in ("noebm_s43", "fixVHD")])
np.savez_compressed(OUT / "clamps.npz", pair=pair, **sh); json.dump(J, open(OUT / "clamps.json", "w"), indent=1); [print(k, v) for k, v in J.items()]
