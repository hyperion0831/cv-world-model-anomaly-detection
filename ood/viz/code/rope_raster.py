"""rope_raster.py (2026-12-21): every rope evaluation episode as one line of time (user 12-21: visualizations for our method; no new runs).
x = step 0-200, one row = one episode, colour = grey (the success head has not fired yet), green (it fired, no alarm so far), red (from the first
alarm on: the dream is broken; in check-guided RL the episode would end there).  Blocks: BC (2 x 25 episodes, eval seeds 0 and 1) and the four
RL policies at 4k, 8k, 12k, 16k, 20k (25 starts each, seed 0 = the paper's tables).
Alarm = detector v2 (rope_fix res/det/*.npz "first"); fire = score.json first_fire.  Sorted inside a block: first alarm (none = last), then fire.
Python ~/venvs/sam3_est.  -> res/rope_raster.json (numbers), fig/rope_raster.{pdf,png}"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
O = Path(__file__).resolve().parents[1]; RF = O.parent / "rope_fix_20261216"; IW = Path("/home/yiru/Documents/interactive_world_sim/outputs")
BL, FX = IW / "yam_rope_rl_20261130/eval", IW / "yam_rope_fix_20261216/eval"
RUNS = [("noebm_s43", "Unconstrained", BL / "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346"), ("lam3", "Energy-guided", BL / "yam_rope_bc2000_bcw2.5_ebm_matched_lam3_s42_1201-025855"),
        ("fixV", "V (gate)", FX / "yam_rope_bc2000_bcw2.5_noebm_fixV_s43_1216-221828"), ("fixVHD", "VHD (ours)", FX / "yam_rope_bc2000_bcw2.5_noebm_fixVHD_s43_1216-221658")]
STEPS = (4000, 8000, 12000, 16000, 20000); T = 201
GREY, GREEN, RED = "#dcdcdc", "#6fbf8b", "#a92a20"


def load(det, score):
    first = np.load(det)["first"]; sc = json.load(open(score))["episodes"]
    return [(int(e["first_fire"]) if e["first_fire"] > 0 else None, int(a) if a >= 0 else None) for e, a in zip(sc, first)]


B = {}
if all((RF / f"res/det/bc_base_s{s}.npz").exists() for s in (0, 1)):
    B["BC"] = sum((load(RF / f"res/det/bc_base_s{s}.npz", BL / f"bc_base_s{s}.score.json") for s in (0, 1)), [])
for r, name, d in RUNS: B[name] = sum((load(RF / f"res/det/{r}_step{st}_s0.npz", d / f"step_{st}_s0.score.json") for st in STEPS), [])


def raster(E):
    M = np.zeros((len(E), T), int)
    for i, (f, a) in enumerate(E):
        if f is not None: M[i, f:] = 1
        if a is not None: M[i, a:] = 2
    return M


out = {}
for n, E in B.items():
    M = raster(E); al = [a for f, a in E if a is not None]; fi = [f for f, a in E if f is not None]; both = [(f, a) for f, a in E if f is not None and a is not None]
    out[n] = dict(n=len(E), fired=len(fi), fire_median=float(np.median(fi)), alarm=len(al), alarm_median=float(np.median(al)) if al else None, alarm_after_fire=sum(a > f for f, a in both),
                  delay_median=float(np.median([a - f for f, a in both if a > f])) if any(a > f for f, a in both) else None,
                  fired_and_intact_at_200=int((M[:, -1] == 1).sum()), broken_at={t: int((M[:, t] == 2).sum()) for t in (25, 50, 100, 150, 200)}, time_share=[float((M == k).mean()) for k in (0, 1, 2)])
    print(n, out[n])
json.dump(out, open(O / "res/rope_raster.json", "w"), indent=1)

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 7, "axes.linewidth": .6, "pdf.fonttype": 42,
                     "xtick.major.width": .6, "ytick.major.width": .6})
K = len(B); fig, ax = plt.subplots(1, K, figsize=(7.16, 2.15), gridspec_kw=dict(wspace=.09, left=.035, right=.99, top=.775, bottom=.155)); cm = ListedColormap([GREY, GREEN, RED])
for a, (n, E) in zip(ax, B.items()):
    E = sorted(E, key=lambda e: (e[1] if e[1] is not None else 999, e[0] if e[0] is not None else 999)); M = raster(E); N = len(E)
    a.imshow(M, aspect="auto", cmap=cm, vmin=0, vmax=2, interpolation="nearest", extent=(0, 200, N, 0), rasterized=True)
    q = out[n]; a.set_title(n, fontsize=7.6, pad=10.5, fontweight="bold" if "ours" in n else "normal")
    a.text(.5, 1.018, f"broken: {q['alarm']}/{N}", transform=a.transAxes, ha="center", va="bottom", fontsize=6.4, color="#444444")
    a.set_xticks([0, 100, 200]); a.set_xticks([50, 150], minor=True); [t.set_ha(h) for t, h in zip(a.get_xticklabels(), ('left', 'center', 'right'))]; a.set_yticks([]); a.set_xlabel("step", labelpad=1.5); a.tick_params(length=2, pad=1.5); a.tick_params(which='minor', length=1.2); a.spines[["top", "right", "left"]].set_visible(False)
ax[0].set_ylabel("episodes (sorted)", labelpad=3)
h = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (GREY, GREEN, RED)]
fig.legend(h, ["success not claimed yet", "success claimed, dream intact", "dream broken (first alarm on)"], loc="upper center", ncol=3, frameon=False, fontsize=6.6, bbox_to_anchor=(.515, .985), handlelength=1.1, handleheight=.9, columnspacing=2, handletextpad=.5, borderaxespad=0)
for e in ("pdf", "png"): fig.savefig(O / f"fig/rope_raster.{e}", dpi=400)
