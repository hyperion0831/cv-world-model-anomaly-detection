"""make_fixcurve.py (2026-12-18): Fig. rope-fix for the paper, from rope_fix_20261216/res/fix_curve.json (fix_curve.py), eval seed 0.
(a) episodes (of 25) whose last frame (t = 200) the blind labellers M1 + M2 call seated, checkpoints 4k-20k;
(b) episodes with a detector alarm at any time, checkpoints 2k-20k.   -> ../figs/rope_fix.png
CHANGED (12-18, v2): + energy-guided RL (lam3, ASM matched, lambda 3, seed 42; same BC) in (b) -- its last frames are not labelled, so not in (a);
names follow the paper's comparison with energy-guided RL (user 12-18). v1 kept in png/make_fixcurve_v1.py.bak, png/rope_fix_v1.png"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = json.load(open("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216/res/fix_curve.json"))
RUNS = (("noebm_s43", "Unconstrained", "#8a8a8a", "o"), ("lam3", "Energy-guided", "#4f9d5d", "^"), ("fixV", "V (gate)", "#e08a1e", "s"),
        ("fixVHD", "VHD (ours)", "#2f6db5", "D"))
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.62), sharey=True, gridspec_kw=dict(wspace=0.12, left=0.12, right=0.99, top=0.76, bottom=0.18))
for r, name, col, mk in RUNS:
    rows = [w for w in D[r] if w["seed"] == 0]
    e = [w for w in rows if "end_seated" in w and w.get("end_seated", 0) + w.get("end_not", 0) + w.get("end_disp", 0) > 0]
    if e: ax[0].plot([w["step"] / 1000 for w in e], [w["end_seated"] for w in e], color=col, marker=mk, ms=3, lw=1.2)
    a_ = [w for w in rows if "alarm_any" in w]
    ax[1].plot([w["step"] / 1000 for w in a_], [w["alarm_any"] for w in a_], color=col, marker=mk, ms=2.5, lw=1.2, label=name)
ax[0].set_title("Rope seated at $t=200$ (labels)", fontsize=7, pad=3); ax[1].set_title("Detector alarm, any time", fontsize=7, pad=3)
for a in ax:
    a.set_xlabel("RL step (k)", labelpad=1); a.set_ylim(-1.5, 26.5); a.set_yticks([0, 5, 10, 15, 20, 25]); a.set_xticks([4, 8, 12, 16, 20])
    a.grid(alpha=.25, lw=0.5); a.spines[["top", "right"]].set_visible(False); a.tick_params(length=2, pad=1.5)
ax[0].set_ylabel("episodes of 25", labelpad=1)
fig.legend(*ax[1].get_legend_handles_labels(), frameon=False, fontsize=6.2, loc="upper center", ncol=4, bbox_to_anchor=(0.555, 1.0),
           handlelength=1.6, columnspacing=1.0, handletextpad=0.4, borderaxespad=0.1)   # v2: above the panels, every line is in (b)
fig.savefig(Path(__file__).resolve().parents[1] / "figs/rope_fix.png", dpi=400)
