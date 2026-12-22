"""fig_method.py: the method (full width).  Read-out: "the policy acts in the world model; every dreamed frame is segmented and checked; an alarm replaces the reward by a failure and ends the episode.  (a) five checks read the masks, thresholds come
from real episodes; (b) in the rope task a success must pass the gate and a 16-step hold, while the policy keeps acting."  In the tiles: BLUE = the mask a check reads, INK tint = its reference at the start, RED = what is wrong.
Data: rope_checks (AREA step 20000 ep 19 t 135; DRIFT step 18000 ep 14 t 90, its left clamp has vanished and is not marked), rope_teaser (CONN = the hero's alarm frame), pusht (SHAPE = part-missing clip v373; GRU = clip v324, four frames of the
24-step window that ends at its peak), hold (the verifier's crops of a real and a false fire)."""
import json
from figkit import *
D = HERE / "data"; C, P, Q, Hd = np.load(D / "rope_checks.npz"), np.load(D / "pusht.npz"), np.load(D / "rope_teaser.npz"), np.load(D / "hold.npz")
M = U; TT = .36; BH0 = .46; RG = G5; YL = M + U; YR = YL + BH0 + RG; YA = YR + BH0 + .46; YT0 = YA + 4 * U; Y0 = YT0 + TT + TGAP
WL = 9.7; TW = (WL - 3 * G1 - TGAP) / 5; Xc = [M + k * (TW + G1) + (TGAP - G1 if k > 1 else 0) for k in range(5)]
NH, FH = .34, .36; YT = Y0 + CHIP_H + G1; YB = YT + TW + G1 + NH + FH + TGAP; BH = 1.30; H = YB + BH + M; p, s = deck(H); XR = M + WL + G5; WR = W - M - XR
def math(x, y, w, runs, al="c", col=INK): text(s, x, y, w, FH, [runs], align=al, color=col)
# the loop: row 1 = what every dreamed step goes through, row 2 = what comes back
POL = .40; mw = (W - 2 * M - POL - 3 * GA) / 3; Xm = [M + POL + GA + k * (mw + GA) for k in range(3)]; yc, yr = YL + BH0 / 2, YR + BH0 / 2
def mod(x, y, h, n, c, f, tc=None): box(s, x, y, mw, h, fill=f, line=c); text(s, x, y, mw, h, n, size=T2, bold=True, color=tc or c, align="c")
PH = YA + 2.5 * U - YL; box(s, M, YL, POL, PH, fill=ORANGE_T, line=ORANGE); text(s, M + POL / 2 - PH / 2, YL + PH / 2 - .2, PH, .4, "RL Policy", size=T3, bold=True, align="c", color=ORANGE_D, rot=270)
mod(Xm[0], YL, BH0, "World Model", INK, PALE); mod(Xm[1], YL, BH0, "SAM 3", INK, PALE); mod(Xm[2], YL, BH0, "Dream Checks", BLUE, BLUE_T); mod(Xm[0], YR, BH0, "Reward Model", INK, PALE)
for k, (l, c, tc) in enumerate((("actions", ORANGE, ORANGE_D), ("frames", INK, INK), ("masks", INK, INK))): x_ = Xm[k] - GA; arrow(s, x_ + U / 2, yc, x_ + GA - U / 2, yc, color=c); text(s, x_, yc - .37, GA, .28, l, color=tc, align="c")
xw = Xm[0] + mw / 2; arrow(s, xw, YL + BH0 + U / 2, xw, YR - U / 2, color=INK); text(s, xw + G2, YL + BH0, 1, RG, "frames")
arrow(s, Xm[0] - U / 2, yr, M + POL + U / 2, yr, color=INK); math(M + POL, yr - .44, GA, m("r", "t"))
mod(Xm[1], YR, BH0, [[("Gate + Hold", {}), (" (rope)", dict(bold=False))]], GREEN, GREEN_T); arrow(s, Xm[0] + mw + U / 2, yr, Xm[1] - U / 2, yr, color=INK); math(Xm[0] + mw, yr - .44, GA, m("P", "t"))                 # what panel (b) details
xd = Xm[2] + mw / 2; path(s, [[(xd, YL + BH0 + U / 2), (xd, YA), (Xm[0], YA)]], color=RED); arrow(s, Xm[0], YA, M + POL + U / 2, YA, color=RED)
text(s, Xm[1], YA - .45, xd - Xm[1], FH, [[("alarm: ", dict(bold=True)), *m("r", "fail", color=RED), *r("(", color=RED), *m("t", color=RED), *r(")", color=RED), (" replaces ", {}), *m("r", "t", color=RED), (" and the episode ends", {})]], color=RED, align="c")
# (a) five checks
text(s, M, YT0, WL, TT, [[("(a) Object-Level ", {}), ("Dream Checks", dict(bold=True, color=BLUE))]], size=T1, align="c")
for k0, k1, n in ((0, 1, "PushT"), (2, 4, "Rope")): chip(s, Xc[k0], Y0, n, INK); path(s, [[(Xc[k0] + chip_w(n) + U, Y0 + CHIP_H / 2), (Xc[k1] + TW, Y0 + CHIP_H / 2)]], color=EDGE)
un = lambda a: np.unpackbits(np.ascontiguousarray(a, np.uint8), axis=-1).astype(np.float32); RC = (18, 14, 126, 122); q = lambda a: a[6:58, 6:58]; WASH = .25
nm = lambda a: np.asarray(a, np.float32) / max(1, np.asarray(a).max())
m0, r0 = upmask(q(nm(P["checks_m"][2])), 16), upmask(q(nm(P["checks_r"][2])), 16); sh = tint(up(q(P["checks_f"][2]), 16), [(m0 & r0, BLUE_M, .95), (m0 ^ r0, RED, .95)], WASH)
g, gf, gb = un(P["gru_v324_m"]), P["gru_v324_all"], (32, 36, 98, 102); cell = [tint(up(gf[i][gb[1]:gb[3], gb[0]:gb[2]], 8), [(upmask(g[i][gb[1]:gb[3], gb[0]:gb[2]], 8), BLUE, .85)], WASH) for i in (1, 9, 13, 23)]
c0 = cell[0].shape[0]; sp = 22; gr = np.full((2 * c0 + sp, 2 * c0 + sp, 3), 255, np.uint8)
for i, c_ in enumerate(cell): y_, x_ = (i // 2) * (c0 + sp), (i % 2) * (c0 + sp); gr[y_:y_ + c0, x_:x_ + c0] = c_
am = [upmask(a) for a in C["area_m"]]; a0 = upmask(C["area_m0"][0] + C["area_m0"][1] > 0); ar = crop(tint(up(C["area_f"]), [(a0, INK, REF_A), (am[0] | am[1], BLUE, .92)], WASH), *RC)
hm = [upmask(a) for a in Q["hero_m"][2]]; cn = crop(tint(up(Q["hero_f"][2]), [(hm[0], BLUE, .92), (hm[1], RED, .95)], WASH), *RC)
dm = np.array(C["drift_m0"], np.float32); dm[:, :68] = 0; dr = crop(tint(up(C["drift_f"]), [(upmask(dm), INK, REF_A), (upmask(C["drift_m"]), BLUE, .92)], WASH), *RC)       # the right clamp only
FORM = ([*r("1 − IoU("), *m("m", "t"), *r(", "), *m("m̂", "t"), *r(")")], [*r("GRU("), *m("x", "t−23:t"), *r(")")], [*r("1 − "), *m("A", "t"), *r(" / "), *m("A", "0")], [*r("1 − "), *m("A", "main"), *r(" / "), *m("A", "t")], [*r("| "), *m("y", "t"), *r(" − "), *m("y", "0"), *r(" |")])
for x, n, im, f in zip(Xc, ("SHAPE", "GRU", "AREA", "CONN", "DRIFT"), (sh, gr, ar, cn, dr), FORM): pic(s, im, x, YT, TW, TW, n, line=RED); text(s, x, YT + TW + G1, TW, NH, n, size=T2, bold=True, color=BLUE, align="c"); math(x, YT + TW + G1 + NH, TW, f)
cg = TW * (c0 + sp) / (2 * c0 + sp)
for i in range(4): cx, cy = Xc[1] + (i % 2) * cg + .20, YT + (i // 2) * cg + .20; oval(s, cx, cy, .26, INK); text(s, cx - .2, cy - .14, .4, .28, str(i + 1), bold=True, color=WHITE, align="c")                 # the order of the four frames
# thresholds from real data
box(s, M, YB, WL, BH, fill=BLUE_T); pk = np.sort(Q["real_conn_peaks"]); lim = float(pk[-2]); xa, xb = M + 2.85, M + WL - G2; vm = float(pk[-1]) * 1.06; XX = lambda v: xa + (xb - xa) * v / vm; yl = YB + BH - .42; al = float(Q["hero_conn"].max()); BW = .12
text(s, M + G2, YB, 2.6, BH, [[("alarm: ", dict(bold=True, color=RED)), *m("s̃", "t"), *r(" > "), ("threshold", dict(color=BLUE))], [("thresholds", dict(bold=True, color=BLUE)), (" come from", {})], "real episodes:", "47 PushT, 36 rope"])
path(s, [[(xa, yl), (xb, yl)]], color=INK); cnt = {}; x00 = XX(lim) - round((XX(lim) - xa) / BW) * BW                      # bins aligned so that the threshold's own dot sits at its true value
for v in pk: b = round((XX(v) - x00) / BW); cnt[b] = cnt.get(b, 0) + 1; oval(s, x00 + b * BW, yl - .08 - (cnt[b] - 1) * .105, .10, BLUE)
path(s, [[(XX(lim), YB + .12), (XX(lim), yl - .16)]], color=BLUE, dash="dash"); text(s, XX(lim) + U, YB + .08, 4, .28, "threshold = 2nd-highest score", color=BLUE)
text(s, XX(pk[-1]) - 2, yl - .44, 2 + .1, .28, "1 outlier tolerated", color=BLUE, align="r")
text(s, xa, yl + .06, xb - xa, .28, "highest CONN score of each of the 36 real rope episodes", align="c")
# (b) a success must pass the gate and the hold
text(s, XR, YT0, WR, TT, [[("(b) ", {}), ("Verified, Held", dict(bold=True, color=GREEN)), (" Success", {})]], size=T1, align="c")
bh = .68; xb0, xe0 = XR, W - M; cw = chip_w("success"); y1 = YT; xend = xe0 - cw - U; tg = xb0 + (xend - xb0) * .38; TXH = [("hold: ", dict(bold=True)), *m("v", "t"), *r(" ≥ 0.5"), (" at each query", {})]
chip(s, xb0, Y0, "Rope", INK); text(s, xb0 + chip_w("Rope") + U, Y0, WR, CHIP_H, "a gate, then a 16-step hold", bold=True, color=GREEN)
box(s, xb0, y1, xend - xb0, bh, fill=ORANGE_T, line=ORANGE); text(s, xb0, y1, tg - xb0, bh, "policy acts", bold=True, align="c"); chip(s, xe0, y1 + bh / 2, "success", GREEN, ax="r", ay="m")
box(s, tg, y1 + .10, xend - tg - .10, bh - .20, fill=GREEN_T, line=GREEN); text(s, tg + .08, y1 - .045, xend - tg - .18, bh, [TXH], align="c"); oval(s, tg, y1 + bh / 2, .2, GREEN)
path(s, [[(tg, y1 + bh / 2 + .1), (tg, y1 + bh + .12)]], color=GREEN); text(s, tg - 1.2, y1 + bh + .10, 5, FH, [[("gate: ", dict(bold=True)), *m("P", "t"), *r(" ≥ 0.9"), ("  and  ", {}), *m("v", "t"), *r(" ≥ 0.5")]])
yh = y1 + bh + .10 + FH + G2; cs = (H - M - yh - .30 - G1) / 2; LWD = 1.30; VW = 1.45; wx = LWD + 2 * cs + G1 + G2 + VW; x_ = xb0 + (WR - wx) / 2; xl, xr_ = x_ + LWD, x_ + LWD + cs + G1
for x, n in ((xl, "left clamp"), (xr_, "right clamp")): text(s, x, yh, cs, .28, n, align="c")
for i, (n, im, v) in enumerate((("correct", Hd["crops_real"], Hd["p_real"]), ("false positive", Hd["crops_false"], Hd["p_false"]))):
    y = yh + .30 + i * (cs + G1); text(s, x_, y, LWD - G2, cs, n, bold=True, align="r")
    for x, a, pv in ((xl, im[0], v[0]), (xr_, im[1], v[1])): pic(s, up(a, 16), x, y, cs, cs, "crop", line=GREEN if pv >= .5 else GRAY)
    col = GREEN if v[2] >= .5 else GRAY; text(s, xr_ + cs + G2, y, VW, cs, [[*m("v", "t", color=col), *r(f" = {float(v[2]):.2f}", color=col)], [*r(f"= {float(v[0]):.2f} × {float(v[1]):.2f}")]])
p.save(HERE / "out/method.pptx"); print("method H", round(H, 2), "TW", round(TW, 2), "cs", round(cs, 2), "b block", round(wx, 2), "of", round(WR, 2), "hold text", round(tw(TXH, T3), 2), "in", round(xend - tg - .18, 2), "thr", round(lim, 3), "CONN hero", round(al, 3))
