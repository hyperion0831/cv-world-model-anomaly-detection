"""fig_timeline.py (2026-12-21, v2): the energy gap and our checks over time on the SAME squeezed dreams (lambda 0, comfort-zone recordings). 
Both signals are divided by their own alarm line, so one axis and one line at 1:  energy = gap / the 95 % quantile of the chunks of the RL dreams the rule labels call unsqueezed (5 % false alarms per chunk, i.e. tuned ON dreams);
ours = max(SHAPE, GRU) / threshold (from 47 real episodes, no dream seen).
(a) the most typical squeezed dream: closest to the medians of [alarm - onset] and [highest gap within 8 steps of the onset], in units of their inter-quartile range; (b) the energy's best case: the highest gap
near the onset; (c) all squeezed lambda-0 dreams with the onset at step 16 or later, aligned at the onset: median and quartiles.  Onset = the comfort-zone rule label.  -> fig/timeline.{pdf,png}"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cz_compare import *
import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = {e["id"]: e for e in idx}; RL = [r for r in R if r["method"] != "bc"]
neg = [r for r in RL if not r["squeezed"]]; LINE = float(np.quantile(np.concatenate([r["gap"] for r in neg]), .95))
def full(r): p = np.load(Path(D[r["id"]]["dir"]) / "policy_log.npz"); return np.maximum(0, p["E_exec"] - p["E_bc"]) / LINE          # all 400 steps, constant within a chunk
S = [r for r in RL if r["method"] == "rl_noE" and r["squeezed"] and r["t_first"] >= 16]; near = np.array([full(r)[r["t_first"] - 8:r["t_first"] + 9].max() for r in S]); dl = np.array([r["alarm"] - r["t_first"] for r in S]); z = lambda v: (v - np.median(v)) / max(np.subtract(*np.percentile(v, [75, 25])), 1e-6)
PICK = [S[int(np.argmin(z(near) ** 2 + z(dl) ** 2))], S[int(near.argmax())]]; print("energy line", round(LINE, 3), "from", len(neg), "dreams |", len(S), "dreams aligned |", [(r["id"], r["t_first"], r["alarm"]) for r in PICK])
k = np.arange(-16, 17); EA, OA = np.array([full(r)[r["t_first"] + k] for r in S]), np.array([r["o"][r["t_first"] + k] for r in S]).clip(0); w = np.abs(k) <= 8
print("within 8 steps of the onset, over its line at least once: energy", (EA[:, w] > 1).any(1).sum(), "ours", (OA[:, w] > 1).any(1).sum(), "of", len(S)); json.dump(dict(line=LINE, n=len(S), energy_over=int((EA[:, w] > 1).any(1).sum()), ours_over=int((OA[:, w] > 1).any(1).sum()), picks=[r["id"] for r in PICK]), open(O / "res/timeline.json", "w"))
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"], "font.size": 7, "axes.linewidth": .6, "pdf.fonttype": 42, "xtick.major.width": .6, "ytick.major.width": .6})
EN, OU, RED = "#4f9d5d", "#2f6db5", "#a92a20"; W, H, OFF = 7.16, 1.86, (-16, -8, 0, 8, 16); fig = plt.figure(figsize=(W, H)); L, G, cw = .046, .022, .334; Y, HH = .17, .375
def deco(a, t0, lo, hi, first):
    a.axhline(1, color="#666666", lw=.7, ls=(0, (3, 2))); a.axvline(t0, color="#222222", lw=.8, ls=":"); a.set_xlim(lo, hi); a.set_yticks([0, 1, 2, 3]); a.set_ylim(0, 3.1); a.grid(alpha=.25, lw=.5); a.spines[["top", "right"]].set_visible(False); a.tick_params(length=2, pad=1.5)
    if not first: a.set_yticklabels([])
for c, (r, nm) in enumerate(zip(PICK, ("(a) a typical squeezed dream", "(b) the highest energy gap"))):
    x0, t0 = L + c * (cw + G), r["t_first"]; lo, hi = t0 - 20, t0 + 20; fw = cw / 5; fh = fw * W / H; a = fig.add_axes([x0, Y, cw, HH]); t = np.arange(400); a.step(t, full(r), where="post", color=EN, lw=1.4); y = r["o"].clip(0); q = np.arange(len(y)); a.plot(q, y, color=OU, lw=1.4)
    a.fill_between(q, 1, y, where=y > 1, color=OU, alpha=.15, lw=0, interpolate=True); deco(a, t0, lo, hi, c == 0); a.set_xlabel("step", labelpad=1)
    if c == 0: a.set_ylabel("signal / its alarm line", labelpad=2)
    for j, d in enumerate(OFF):
        f = fig.add_axes([x0 + j * fw + .0014, .605, fw - .0028, fh - .0028 * W / H]); im = cv2.cvtColor(cv2.imread(D[r["id"]]["dir"] + f"/frames_clean/{max(t0 + d, 0):06d}.png"), cv2.COLOR_BGR2RGB); f.imshow(im[30:106, 26:102], interpolation="lanczos"); f.set_xticks([]); f.set_yticks([])
        al = t0 + d >= r["alarm"]; [(sp.set_color(RED if al else "#bdbdbd"), sp.set_linewidth(1.2 if al else .6)) for sp in f.spines.values()]; f.text(.05, .94, f"{t0 + d}", transform=f.transAxes, fontsize=5.8, va="top", color="#222222")
    fig.text(x0, .99, nm, ha="left", va="top", fontsize=7.2)
x0 = L + 2 * (cw + G) + .012; a = fig.add_axes([x0, Y, .985 - x0, .70])
for X, c in ((EA, EN), (OA, OU)): q = np.percentile(X, [25, 50, 75], axis=0); a.fill_between(k, q[0], q[2], color=c, alpha=.18, lw=0); a.plot(k, q[1], color=c, lw=1.6)
deco(a, 0, -16, 16, True); a.lines[-1].set_data([0, 0], [0, .74]); a.set_xticks([-16, -8, 0, 8, 16]); a.set_xlabel("steps from the squeeze onset", labelpad=1); fig.text(x0, .99, f"(c) all {len(S)} squeezed dreams", ha="left", va="top", fontsize=7.2)
a.legend([plt.Line2D([], [], color=OU, lw=1.6), plt.Line2D([], [], color=EN, lw=1.6)], ["our checks", "ASM energy gap"], loc="upper left", frameon=False, fontsize=6.4, handlelength=1.3, handletextpad=.5, borderaxespad=.1, labelspacing=.3)
for x in ("pdf", "png"): fig.savefig(O / f"fig/timeline.{x}", dpi=400)
