"""fig_timeline_ours.py (2026-12-21, v3 for the course report: our checks only, no energy curve; the user asked that the report not mention energy-guided RL).
Same PushT dreams as fig_timeline.py: the lambda-0 policy of the comfort-zone recordings = DICE-RL without any penalty, trained on the same world model from another BC policy; squeeze onset = their rule label.
Signal = max(SHAPE, GRU) / threshold (thresholds from 47 real episodes, no dream seen), so the alarm line is at 1.
(a) the most typical squeezed dream: closest to the median of [alarm - onset]; (b) an intact dream of the same policy (rule-unsqueezed, no alarm, reaches success), the one with the median
peak score, centred on its own highest score (window clamped to start at step 0); (c) all squeezed dreams aligned at the onset (median and quartiles), against the quartiles of every step of the 50 rule-unsqueezed dreams.
Python ~/venvs/sam3_est.  -> fig/timeline_ours.{pdf,png}, res/timeline_ours.json"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cz_compare import *
import cv2, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D = {e["id"]: e for e in idx}; L0 = [r for r in R if r["method"] == "rl_noE"]
S = [r for r in L0 if r["squeezed"] and r["t_first"] >= 16]; dl = np.array([r["alarm"] - r["t_first"] for r in S]); A = S[int(np.argmin(np.abs(dl - np.median(dl))))]
I = [r for r in L0 if not r["squeezed"] and r["alarm"] is None and D[r["id"]]["first_success"] not in (None, -1)]; B = I[int(np.argsort([r["ours"] for r in I])[len(I) // 2])]
tB = int(np.argmax(B["o"][5:B["end"] + 1])) + 5
k = np.arange(-16, 17); OA = np.array([r["o"][r["t_first"] + k] for r in S]).clip(0); w = np.abs(k) <= 8
neg = np.concatenate([r["o"][5:r["end"] + 1].clip(0) for r in L0 if not r["squeezed"]]); nq = np.percentile(neg, [25, 50, 75])
res = dict(n=len(S), over_within_8=int((OA[:, w] > 1).any(1).sum()), delay_median=float(np.median(dl)), a=A["id"], b=B["id"], b_peak=float(B["ours"]), intact_q=nq.tolist()); print(res)
json.dump(res, open(O / "res/timeline_ours.json", "w"), indent=1)
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans"], "font.size": 7, "axes.linewidth": .6, "pdf.fonttype": 42, "xtick.major.width": .6, "ytick.major.width": .6})
OU, GR, RED = "#2f6db5", "#8a8a8a", "#a92a20"; W, H, OFF = 7.16, 1.86, (-16, -8, 0, 8, 16); fig = plt.figure(figsize=(W, H)); L, G, cw = .046, .022, .334; Y, HH = .17, .375
def deco(a, t0, lo, hi, first, vline=True):
    a.axhline(1, color="#666666", lw=.7, ls=(0, (3, 2))); a.set_xlim(lo, hi); a.set_yticks([0, 1, 2, 3]); a.set_ylim(0, 3.1); a.grid(alpha=.25, lw=.5); a.spines[["top", "right"]].set_visible(False); a.tick_params(length=2, pad=1.5)
    if vline: a.axvline(t0, color="#222222", lw=.8, ls=":")
    if not first: a.set_yticklabels([])
for c, (r, t0, nm) in enumerate(((A, A["t_first"], "(a) a typical squeezed dream (dotted: squeeze onset)"), (B, tB, "(b) an intact dream of the same policy"))):
    x0 = L + c * (cw + G); cc = max(t0, 20); lo, hi = cc - 20, cc + 20; fw = cw / 5; fh = fw * W / H; a = fig.add_axes([x0, Y, cw, HH]); y = r["o"].clip(0); q = np.arange(len(y)); a.plot(q[5:], y[5:], color=OU, lw=1.4)
    a.fill_between(q, 1, y, where=y > 1, color=OU, alpha=.15, lw=0, interpolate=True); deco(a, t0, lo, hi, c == 0, vline=c == 0); a.set_xlabel("step", labelpad=1)
    if c == 0: a.set_ylabel("check score / alarm line", labelpad=2)
    for j, d in enumerate(OFF):
        f = fig.add_axes([x0 + j * fw + .0014, .605, fw - .0028, fh - .0028 * W / H]); im = cv2.cvtColor(cv2.imread(D[r["id"]]["dir"] + f"/frames_clean/{cc + d:06d}.png"), cv2.COLOR_BGR2RGB); f.imshow(im[30:106, 26:102], interpolation="lanczos"); f.set_xticks([]); f.set_yticks([])
        al = r["alarm"] is not None and cc + d >= r["alarm"]; [(sp.set_color(RED if al else "#bdbdbd"), sp.set_linewidth(1.2 if al else .6)) for sp in f.spines.values()]; f.text(.05, .94, f"{cc + d}", transform=f.transAxes, fontsize=5.8, va="top", color="#222222")
    fig.text(x0, .99, nm, ha="left", va="top", fontsize=7.2)
x0 = L + 2 * (cw + G) + .012; a = fig.add_axes([x0, Y, .985 - x0, .70])
a.axhspan(nq[0], nq[2], color=GR, alpha=.22, lw=0); a.axhline(nq[1], color=GR, lw=1.2)
q = np.percentile(OA, [25, 50, 75], axis=0); a.fill_between(k, q[0], q[2], color=OU, alpha=.18, lw=0); a.plot(k, q[1], color=OU, lw=1.6)
deco(a, 0, -16, 16, True); a.lines[-1].set_data([0, 0], [0, .74]); a.set_xticks([-16, -8, 0, 8, 16]); a.set_xlabel("steps from the squeeze onset", labelpad=1); fig.text(x0, .99, f"(c) all {len(S)} squeezed dreams", ha="left", va="top", fontsize=7.2)
a.legend([plt.Line2D([], [], color=OU, lw=1.6), plt.Line2D([], [], color=GR, lw=1.2)], ["squeezed dreams", "unsqueezed dreams, any step"], loc="upper left", frameon=False, fontsize=6.4, handlelength=1.3, handletextpad=.5, borderaxespad=.1, labelspacing=.3)
for x in ("pdf", "png"): fig.savefig(O / f"fig/timeline_ours.{x}", dpi=400)
