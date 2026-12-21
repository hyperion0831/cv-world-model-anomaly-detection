"""rope_strip_noE.py (2026-12-21): rope_strip.py over the three policies of the course report (no energy-guided row; the start rule is re-applied to these three):
(grey not claimed, green claimed and intact, red alarm).  Which start: a rule, no hand-picking -- among the 25 starts those whose outcome is the majority outcome of every policy (alarm or no alarm
by step 200, success claimed); of these the one whose unconstrained alarm time is the median.  usage: rope_strip.py [start index]  -> fig/rope_strip_noE.{pdf,png}  (rule picks start 24 here; start 15 with four policies)"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = (Path(__file__).parent / "rope_raster_noE.py").read_text().split("B = {}")[0]; exec(compile(src, str(Path(__file__).parent / "rope_raster_noE.py"), "exec"))
ST = 20000; E = {n: load(RF / f"res/det/{r}_step{ST}_s0.npz", d / f"step_{ST}_s0.score.json") for r, n, d in RUNS}; Z = {n: np.load(d / f"step_{ST}_s0.npz", allow_pickle=True) for r, n, d in RUNS}
sid = [tuple(Z[n]["start_id"]) for n in Z]; assert all(s == sid[0] for s in sid), "starts differ"
maj = {n: sum(a is not None for f, a in e) > 12 for n, e in E.items()}; ok = [i for i in range(25) if all((E[n][i][1] is not None) == maj[n] and E[n][i][0] is not None for n in E)]
print("majority alarm:", maj, "| starts that follow it:", ok, "| unconstrained alarm", [E["Unconstrained"][i][1] for i in ok])
i = int(sys.argv[1]) if len(sys.argv) > 1 else sorted(ok, key=lambda i: E["Unconstrained"][i][1])[len(ok) // 2]; print("start", i, {n: E[n][i] for n in E})
TS = (0, 25, 50, 100, 150, 200); STATE = {0: GREY, 1: GREEN, 2: RED}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"], "font.size": 7, "pdf.fonttype": 42})
fig, ax = plt.subplots(3, len(TS), figsize=(3.5, 2.02), gridspec_kw=dict(wspace=.09, hspace=.05, left=.135, right=.995, top=.93, bottom=.095))
for r, n in enumerate(E):
    f, a = E[n][i]
    for c, t in enumerate(TS):
        s = 2 if a is not None and t >= a else 1 if f is not None and t >= f else 0; x = ax[r, c]; x.imshow(Z[n]["frames"][i, t], interpolation="lanczos"); x.set_xticks([]); x.set_yticks([])
        for sp in x.spines.values(): sp.set_color(STATE[s] if s else "#bdbdbd"); sp.set_linewidth(1.4 if s else .7)
        if r == 0: x.set_title(f"$t$ = {t}", fontsize=6.6, pad=2.5)
    ax[r, 0].set_ylabel({"V (gate)": "V", "VHD (ours)": "VHD\n(ours)", "Energy-guided": "Energy-\nguided"}.get(n, "Uncon-\nstrained"), fontsize=6.8, labelpad=3, fontweight="bold" if "ours" in n else "normal")
fig.legend([plt.Rectangle((0, 0), 1, 1, fc="none", ec=c, lw=1.6) for c in ("#bdbdbd", GREEN, RED)], ["success not claimed", "claimed, dream intact", "dream broken"], loc="lower center", ncol=3, frameon=False, fontsize=6.4,
           bbox_to_anchor=(.565, .002), handlelength=1.1, handleheight=.9, columnspacing=1.6, handletextpad=.5, borderaxespad=0)
for e in ("pdf", "png"): fig.savefig(O / f"fig/rope_strip_noE.{e}", dpi=400)
