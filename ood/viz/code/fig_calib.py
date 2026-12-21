"""fig_calib.py (2026-12-21): how many real calibration episodes the detector needs.  Lines = median of 200 random calibration sets of n episodes, bands = 5-95 %, diamond = the calibration
set the paper uses.  PushT: n of the 47 calibration episodes, 124 broken / 159 intact clips, 51 real validation episodes.  Rope: n of all 276 real training episodes, 21 broken / 73 intact
windows, the real episodes that were not drawn.  -> fig/calibration.{pdf,png}"""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = Path(__file__).resolve().parents[1]; P, R = (json.load(open(O / f"res/calib_{k}.json")) for k in ("pusht", "rope"))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"], "font.size": 7, "axes.linewidth": .6, "pdf.fonttype": 42, "xtick.major.width": .6, "ytick.major.width": .6})
CA, FA = "#5b4bc4", "#c2571a"          # validated pair (dataviz validator); not the method colours of the paper
S = [("PushT", P["pools"]["cal"], (0, 1, 2), P["paper"], 47), ("Rope", R["pools"]["all"], (0, 1, 4), R["paper"][:2] + [R["paper_rest"]], 36)]
fig, ax = plt.subplots(1, 2, figsize=(3.5, 1.75), sharey=True, gridspec_kw=dict(wspace=.10, left=.115, right=.985, top=.77, bottom=.185))
for a, (nm, pool, cols, ref, N) in zip(ax, S):
    ns = [int(n) for n in pool if 3 <= int(n) <= N]; D = {n: 100 * np.array(pool[str(n)])[:, cols] for n in ns}
    for j, (c, ls, band) in enumerate(((CA, "-", .20), (FA, "-", .16), (FA, (0, (2.5, 1.4)), 0))):
        q = np.array([np.percentile(D[n][:, j], [5, 50, 95]) for n in ns])
        if band: a.fill_between(ns, q[:, 0], q[:, 2], color=c, alpha=band, lw=0)
        a.plot(ns, q[:, 1], color=c, ls=ls, lw=1.3); a.plot([N], [100 * ref[j]], marker="D", ms=3.8, color=c, mec="white", mew=.6, clip_on=False, zorder=5)
    a.set_title(nm, fontsize=7.6, pad=3); a.set_xlim(0, 50); a.set_ylim(0, 100); a.set_xticks([0, 10, 20, 30, 40]); a.set_yticks([0, 25, 50, 75, 100]); a.set_xlabel("real calibration episodes", labelpad=1.5)
    a.grid(alpha=.25, lw=.5); a.spines[["top", "right"]].set_visible(False); a.tick_params(length=2, pad=1.5)
ax[0].set_ylabel("alarmed (%)", labelpad=1); L = plt.Line2D
fig.legend([L([], [], color=CA, lw=1.3), L([], [], color=FA, lw=1.3), L([], [], color=FA, lw=1.3, ls=(0, (2.5, 1.4))), L([], [], color="#555555", marker="D", ms=3.8, lw=0)], ["broken dreams", "intact dreams", "real episodes", "our set"],
           loc="upper center", ncol=4, frameon=False, fontsize=6.3, bbox_to_anchor=(.54, .995), handlelength=1.6, columnspacing=1, handletextpad=.4, borderaxespad=0)
for e in ("pdf", "png"): fig.savefig(O / f"fig/calibration.{e}", dpi=400)
