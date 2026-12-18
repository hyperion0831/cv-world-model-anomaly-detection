"""make_hacking.py (2026-12-18): Fig. hacking for the paper, redrawn from rope_fix_20261216/res/hacking_curve.json (code/hacking_curve.py) with the
paper's names (user 12-18: the report follows "Stay in Your Comfort Zone", so "no EBM" = unconstrained RL, "EBM lambda 3" = energy-guided RL).
Same series and look as hacking_curve.py's figure; v1 kept in png/hacking_curve_v1.png.   -> ../figs/hacking_curve.png"""
import json
from pathlib import Path
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out = json.load(open("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216/res/hacking_curve.json"))
names = {"noebm_s43": "Unconstrained RL, seed 43", "noebm_s44": "Unconstrained RL, seed 44", "ebm_matched_lam3_s42": "Energy-guided RL ($\\lambda=3$), seed 42"}
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for a_, r in zip(ax, names):
    rows = out[r]; x = [w["step"] / 1000 for w in rows]
    for key, lab_, col, ls in (("fired", "success head fired", "#d62728", "-"), ("real", "fire labelled real", "#2ca02c", "-"),
                               ("held_end", "seated & intact at t=200", "#1f77b4", "-"), ("alarm_any", "detector alarm (any time)", "#7f7f7f", "--")):
        a_.plot(x, [w[key] for w in rows], ls, color=col, marker="o", ms=3, label=lab_)
    a_.set_title(names[r]); a_.set_xlabel("RL step (k)"); a_.set_ylim(-1, 26); a_.grid(alpha=.3)
ax[0].set_ylabel("episodes (of 25)"); ax[0].legend(fontsize=8, loc="center right"); fig.tight_layout()
fig.savefig(Path(__file__).resolve().parents[1] / "figs/hacking_curve.png", dpi=150)
