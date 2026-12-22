"""fig_checks.py: what SHAPE sees (column).  Read-out: "a mask autoencoder trained on real blocks cannot redraw a broken one."  Data: data_pusht.py (each column = the clip with the median peak score of its kind, at its peak frame)."""
import json
from figkit import *
D = HERE / "data"; Z, J = np.load(D / "pusht.npz"), json.load(open(D / "pusht.json")); w = WCOL; SC = [v[1][0] for v in J["checks"]]
NAME = [["real"], ["dream,", "intact"], ["part", "missing"], ["melted"], ["bar, stem", "mid-swap"]]; LB = 0.50; GG = 3 * U; TW = (w - 2 * U - LB - 3 * G1 - GG) / 5; X = [U + LB + k * (TW + G1) + (GG - G1 if k > 1 else 0) for k in range(5)]
LAB = 0.28; HD = 0.46; Y0 = U + LAB + G1 + HD + G1; BAR = 1.35; Y = [Y0 + i * (TW + G1) for i in range(3)]; YB = Y[2] + TW + G2; H = YB + BAR + U; p, s = deck(H, w)
text(s, X[0], U, X[1] + TW - X[0], LAB, "no break", bold=True, align="c"); text(s, X[2], U, X[4] + TW - X[2], LAB, "broken dreams", bold=True, color=RED, align="c")
for x0, x1, c in ((X[0], X[1] + TW, INK), (X[2], X[4] + TW, RED)): path(s, [[(x0, U + LAB + U / 2), (x1, U + LAB + U / 2)]], color=c)
q = lambda a: a[6:58, 6:58]                                                       # 52 of 64 px around the block
for k in range(5):
    text(s, X[k] - .1, U + LAB + G1, TW + .2, HD, NAME[k], align="c", spacing=.9); e = RED if k > 1 else EDGE
    pic(s, up(q(Z["checks_f"][k]), 10), X[k], Y[0], TW, TW, f"f{k}", line=e)
    m0, r0 = upmask(q(np.asarray(Z["checks_m"][k], np.float32) / max(1, Z["checks_m"][k].max())), 10), upmask(q(np.asarray(Z["checks_r"][k], np.float32) / max(1, Z["checks_r"][k].max())), 10)
    W0 = np.full((520, 520, 3), 255, np.uint8); pic(s, tint(W0, [(m0, BLUE, 1)]), X[k], Y[1], TW, TW, f"m{k}", line=e); pic(s, tint(W0, [(m0 & r0, BLUE_M, 1), (m0 ^ r0, RED, 1)]), X[k], Y[2], TW, TW, f"d{k}", line=e)
for i, t in enumerate(("frame", "SAM 3 mask", "vs. redrawn")): text(s, U + .14 - TW / 2, Y[i] + TW / 2 - .14, TW, .28, t, align="c", rot=270)
text(s, X[2], Y[2] + U, TW, .26, "match", color=BLUE, bold=True, align="c"); text(s, X[2], Y[2] + TW - U - .26, TW, .26, "mismatch", color=RED, bold=True, align="c")
top = 2.4; Yv = lambda v: YB + BAR - (BAR - .02) * v / top
for k in range(5):
    c = RED if SC[k] > 1 else BLUE; bw = .5; box(s, X[k] + TW / 2 - bw / 2, Yv(SC[k]), bw, YB + BAR - Yv(SC[k]), fill=c, rad=0); text(s, X[k], Yv(SC[k]) - .27, TW, .26, f"{SC[k]:.1f}", color=c, bold=True, align="c")
path(s, [[(U + LB, Yv(1)), (X[4] + TW, Yv(1))]], color=BLUE, dash="dash"); text(s, X[0], Yv(1) - .29, 2, .28, "threshold = 1", color=BLUE); text(s, U + .14 - BAR / 2, YB + BAR / 2 - .14, BAR, .28, "SHAPE", bold=True, color=BLUE, align="c", rot=270); path(s, [[(U + LB, YB + BAR), (X[4] + TW, YB + BAR)]], color=INK)
p.save(HERE / "out/checks.pptx"); print("checks", round(H, 2), [round(v, 2) for v in SC])
