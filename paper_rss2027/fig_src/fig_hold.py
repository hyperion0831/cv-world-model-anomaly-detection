"""fig_hold.py: one state, two continuations (column).  Read-out: "after a real success the policy pulls the rope out of the clamp; the same dream with still arms keeps it."  The continuation tiles are the left-clamp crop that the
verifier reads (32 x 32 px); its place is boxed in the full frame.  Borders and colours as in the strip: GREEN = v_t >= 0.5, GRAY = below."""
import json
from figkit import *
D = HERE / "data"; Z = np.load(D / "hold.npz"); w = WCOL; K = [2, 3, 4, 5]; PG = G5; TS = 1.94; TW = (w - 2 * U - PG - 3 * G1 - TS) / 4; LAB, NAMEH = 0.28, 0.32
ROW = NAMEH + G1 / 2 + TW + LAB + .02; Y0 = U + LAB + G1; H = Y0 + 2 * ROW + TGAP + U; p, s = deck(H, w); x0 = U + TS + PG; X = lambda k: x0 + k * (TW + G1); y1, y2 = Y0, Y0 + ROW + TGAP
C = (18, 0, 126, 128); kpx = TS / (C[2] - C[0]); TSH = TS * (C[3] - C[1]) / (C[2] - C[0])
def lab(x, y, w_, v, pre=""): text(s, x, y, w_, LAB, [[(pre, {}), *m("v", "t"), (f" = {v:.2f}", {})]], color=GREEN if v >= .5 else GRAY, align="c", bold=True)
for k, i in enumerate(K): text(s, X(k), U, TW, LAB, f"+{Z['dt'][i]} steps", align="c")
for y, key, name, col in ((y1, "move", "the policy keeps acting", ORANGE), (y2, "hold", "the arms stay still", INK)):
    text(s, x0, y, w - x0, NAMEH, name, color=ORANGE_D if col == ORANGE else col, bold=True, size=T2)
    for k, i in enumerate(K): v = float(Z["p_" + key][i, 2]); im = Z[key][i][39:71, 37:69]; pic(s, up(im, 16), X(k), y + NAMEH + G1 / 2, TW, TW, f"{key}{i}", line=GREEN if v >= .5 else GRAY); lab(X(k), y + NAMEH + G1 / 2 + TW + .02, TW, v)
mid = lambda y: y + NAMEH + G1 / 2 + TW / 2; ym = (mid(y1) + mid(y2)) / 2; yf = ym - TSH / 2
text(s, U, yf - .02 - LAB, TS, LAB, "success", bold=True, color=GREEN, align="c"); pic(s, crop(up(Z["move"][0]), *C), U, yf, TS, TSH, "fire", line=GREEN); box(s, U + (37 - C[0]) * kpx, yf + (39 - C[1]) * kpx, 32 * kpx, 32 * kpx, line=WHITE, rad=0); lab(U, yf + TSH + .02, TS, float(Z["p_move"][0, 2]), "verifier ")
xm = U + TS + PG / 2
for y in (y1, y2): path(s, [[(U + TS + U / 2, ym), (xm, ym), (xm, mid(y))]], color=INK); arrow(s, xm, mid(y), x0 - U / 2, mid(y), color=INK)
p.save(HERE / "out/hold.pptx"); print("hold", round(H, 2), "tile", round(TW, 2), Z["p_move"][:, 2].round(2), Z["p_hold"][:, 2].round(2))
