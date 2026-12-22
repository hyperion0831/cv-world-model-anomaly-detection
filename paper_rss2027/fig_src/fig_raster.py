"""fig_raster.py: all evaluation episodes as shares over time (full width).  At every step an episode is in one of three states: no success predicted yet | success predicted, no alarm | after its first alarm.
Data: rope_evals.json (fire, alarm) per episode; the alarm index is moved by one step, because the persistence filter min(s[t-1], s[t]) belongs to step t."""
import json
from figkit import *
R = json.load(open(HERE / "data/rope_evals.json"))["raster"]; T = 201; M = U; YL = 0.62
SEAT = {"unconstrained": 0, "V": 37, "VHD": 74}                                    # Table III: last frame seated for both labellers, of 125
PN = (("BC", "BC"), ("unconstrained", "Unconstrained"), ("V", "Gate only (V)"), ("VHD", "VCG-RL (ours)")); PWI = (W - 2 * M - YL - 3 * G5 - .16) / 4; PHI = 1.9; TT = 0.36; Y0 = M + TT + TGAP; H = Y0 + PHI + 0.32 + 0.28 + M
p, s = deck(H)
for i, (k, name) in enumerate(PN):
    E = [(f, a + 1 if a >= 0 else -1) for f, a in R[k]]; n = len(E); t = np.arange(T); al = np.array([[0 <= a <= q for q in t] for _, a in E]).mean(0); cl = np.array([[0 <= f <= q and not (0 <= a <= q) for q in t] for f, a in E]).mean(0)
    x = M + YL + i * (PWI + G5); X = lambda q: x + PWI * q / (T - 1); Y = lambda v: Y0 + PHI * (1 - v); nal = sum(a >= 0 for _, a in E)
    box(s, x, Y0, PWI, PHI, fill=PALE, rad=0)
    def area(lo, hi, c):
        a = [(X(0), Y(lo[0]))]; b = []
        for q in range(T - 1): a += [(X(q + 1), Y(lo[q])), (X(q + 1), Y(lo[q + 1]))]; b += [(X(q + 1), Y(hi[q])), (X(q + 1), Y(hi[q + 1]))]
        poly(s, a + b[::-1] + [(X(0), Y(hi[0]))], c)
    area(al, al + cl, GREEN_T)
    if nal: area(al * 0, al, RED)
    path(s, [[(x - LW / 2, Y0), (x - LW / 2, Y0 + PHI + LW / 2), (x + PWI, Y0 + PHI + LW / 2)]], color=INK)
    if SEAT.get(k): lo = {"V": nal, "VHD": 0}[k] / n; hi = lo + SEAT[k] / n; box(s, x + PWI + .04, Y(hi), .12, Y(lo) - Y(hi), fill=GREEN, rad=0); text(s, x, Y(hi) + .02, PWI - .06, .28, f"{SEAT[k]} final successes", bold=True, align="r")       # the bar stands beside the episodes it counts: no alarmed V episode ends seated, both alarmed VHD episodes do
    if k == "unconstrained": text(s, x, Y(.03) - .28, X(196) - x, .28, "0 final successes", color=WHITE, bold=True, align="r")
    text(s, x, M, PWI, TT, [[(name, dict(bold=True))]], size=T2); text(s, x, M, PWI, TT, [[(f"{nal}", dict(bold=True, size=T2, color=RED if nal else GRAY)), (f" of {n} alarm", dict(color=RED if nal else GRAY))]], size=T3, align="r")
    for q in (0, 100, 200): text(s, X(q) - .5, Y0 + PHI + U / 2, 1, .28, str(q), align="c")
    mid = lambda q, lo, hi: (Y(hi) + Y(lo)) / 2
    if k == "BC": text(s, x + G2, Y(.80) - .14, 3, .28, "no success predicted yet", color=INK); text(s, X(196) - 3, Y(.22) - .14, 3, .28, "success predicted", color=INK, align="r")
    if k == "unconstrained": text(s, X(196) - 3, Y(.44) - .14, 3, .28, "after the first alarm", color=WHITE, bold=True, align="r")
    print(k, n, "alarms", nal, "claimed at end", round(float(cl[-1]), 3))
text(s, M + YL - .7, Y0 - .14, .62, .28, "100%", align="r"); text(s, M + YL - .7, Y0 + PHI - .14, .62, .28, "0%", align="r")
text(s, M + .12 - PHI / 2, Y0 + PHI / 2 - .14, PHI, .28, "episodes", align="c", rot=270); text(s, M + YL, Y0 + PHI + .32, W - 2 * M - YL, .28, "dream step", align="c")
p.save(HERE / "out/raster.pptx"); print("H", round(H, 2))
