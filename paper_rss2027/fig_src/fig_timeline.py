"""fig_timeline.py (full width).  Read-out: "the score crosses its threshold when the block breaks, and the checks alarm in all 38 squeezed dreams."  Data: data_pusht.py (tl_a, tl_b = two dreams of the same policy, frames every 2 steps
around the alarm of tl_a; tl_cum = share of the 38 squeezed dreams that have raised their first alarm by each step from the onset; tl_cum_un = the same share of the 50 unsqueezed dreams at the same dream steps, averaged over the 38 onsets)."""
import json
from figkit import *
D = HERE / "data"; Z, J = np.load(D / "pusht.npz"), json.load(open(D / "pusht.json")); TS = J["tl_a"]["t"]; n = len(TS); C = (14, 37, 114, 97)
LW_ = 9.7; YL = .5; TW = (LW_ - YL - (n - 1) * G1) / n; TH = TW * (C[3] - C[1]) / (C[2] - C[0]); TT = .36; M = U; x0 = M + YL; X = lambda t: x0 + TW / 2 + (t - TS[0]) / (TS[1] - TS[0]) * (TW + G1)
Y0 = M + TT + TGAP; Y1 = Y0 + TH + G1; YP = Y1 + TH + G2; PH = 1.45; H = YP + PH + .32 + .28 + M; p, s = deck(H); top = 2.9; Y = lambda v: YP + PH * (1 - min(v, top) / top); al, on = J["tl_a"]["alarm"], J["tl_a"]["onset"]; xr = x0 + LW_ - YL
text(s, x0, M, xr - x0, TT, [[("The score ", {}), ("crosses its threshold", dict(bold=True, color=BLUE)), (" when the block breaks", {})]], size=T1, align="c")
for y, k, name in ((Y0, "tl_a", "squeezed"), (Y1, "tl_b", "intact")):
    for i, t in enumerate(TS): pic(s, crop(up(Z[k + "_f"][i]), *C), x0 + i * (TW + G1), y, TW, TH, f"{k}{t}", line=RED if k == "tl_a" and t >= al else EDGE)
    text(s, M + .14 - TH / 2, y + TH / 2 - .14, TH, .28, name, bold=True, align="c", rot=270, color=RED if k == "tl_a" else GRAY)
def axes(xa, xb, y0, h): path(s, [[(xa, y0), (xa, y0 + h), (xb, y0 + h)]], color=INK)
o, ob = Z["tl_a_o"], Z["tl_b_o"]; at = lambda c_, t: float(np.interp(t, np.arange(len(c_)), c_)); ts = [TS[0] - .92, *range(TS[0], TS[-1] + 1), TS[-1] + .92]
path(s, [[(X(on), YP), (X(on), YP + PH)]], color=INK, dash="sysDot"); text(s, X(on) + U, Y(.62) - .14, 2, .28, "labelled onset")
axes(x0, xr, YP, PH); path(s, [[(x0, Y(1)), (xr, Y(1))]], color=BLUE, dash="dash"); text(s, x0 + G1, Y(1) - .3, 2, .28, "threshold", color=BLUE)
path(s, [[(X(t), Y(at(ob, t))) for t in ts]], color=GRAY); path(s, [[(X(t), Y(at(o, t))) for t in ts if t >= al]], color=RED); path(s, [[(X(t), Y(at(o, t))) for t in ts if t <= al]], color=BLUE)
oval(s, X(al), Y(o[al]), .17, RED); chip(s, X(al), Y(o[al]) - .085 - U, "alarm", RED, ax="c", ay="b")
text(s, X(31) - 1, Y(max(o[30:33])) - .34, 2, .28, "squeezed", color=RED, bold=True, align="c"); text(s, X(31) - 1, Y(max(ob[30:33])) - .32, 2, .28, "intact", color=GRAY, bold=True, align="c")
for t in TS: text(s, X(t) - .5, YP + PH + U / 2, 1, .28, str(t), align="c")
text(s, x0, YP + PH + .32, xr - x0, .28, "dream step", align="c"); text(s, M + .14 - PH / 2, YP + PH / 2 - .14, PH, .28, "check score", align="c", rot=270)
# (right) when the 38 squeezed dreams raise their first alarm
A, B = -8, 4; i0 = A + 16; i1 = B + 16; xa = xr + G5 + .28 + U + .55; xb = W - M; ph = YP + PH - Y0; c, cu = Z["tl_cum"], Z["tl_cum_un"]; k = np.arange(-16, 17); X2 = lambda t: xa + (t - A) / (B - A) * (xb - xa - .26); Y2 = lambda v: Y0 + ph * (1 - v / 1.12)
text(s, xa - .3, M, xb - xa + .6, TT, [[("All 38 ", {}), ("squeezed", dict(bold=True, color=RED)), (" dreams alarm", {})]], size=T1, align="c")
path(s, [[(X2(0), Y0), (X2(0), Y0 + ph)]], color=INK, dash="sysDot"); text(s, X2(0) + U, Y2(.56) - .14, 3, .5, ["labelled", "onset"], anchor="t", spacing=.95)
def steps(v): q = [(X2(A), Y2(v[i0]))]; [q.extend([(X2(k[i]), Y2(v[i - 1])), (X2(k[i]), Y2(v[i]))]) for i in range(i0 + 1, i1 + 1)]; return q
path(s, [steps(cu)], color=GRAY); path(s, [steps(c)], color=RED); axes(xa, xb, Y0, ph); early = int(round(c[i0] * 38))
text(s, X2(B) - 3, Y2(1) - .32, 3, .28, "38 squeezed", color=RED, bold=True, align="r"); text(s, X2(A) + G1, Y2(max(c[i0:i0 + 5])) - .33, 3, .28, f"{early} alarmed earlier", color=RED); text(s, X2(B) - 3, Y2(cu[i1]) - .58, 3, .28, "50 unsqueezed", color=GRAY, bold=True, align="r"); text(s, X2(B) - 3, Y2(cu[i1]) - .33, 3, .28, "(15 alarm in all)", color=GRAY, align="r")
for v, l in ((0, "0%"), (.5, "50%"), (1, "100%")): text(s, xa - .62, Y2(v) - .14, .56, .28, l, align="r")
for t in (-8, -4, 0, 4): text(s, X2(t) - .5, YP + PH + U / 2 + (.02 if t == A else .02), 1, .28, f"{t:+d}".replace("-", "−") if t else "0", align="c")
text(s, xa, YP + PH + .32, xb - xa, .28, "steps from the onset", align="c"); text(s, xr + G5 + .14 - ph / 2, Y0 + ph / 2 - .14, ph, .28, "dreams with an alarm", align="c", rot=270)
p.save(HERE / "out/timeline.pptx"); print("H", round(H, 2), "tile", round(TW, 2), "early", early, "cum", [round(float(v), 2) for v in c[i0:i1 + 1]], "unsq", [round(float(v), 3) for v in cu[i0:i1 + 1]])
