"""fig_teaser.py: Fig. 1.  Read-out: "RL inside a world model breaks the dream; checking every dreamed frame and ending the episode at the break gives successes that hold."
Titles (one sentence, three fragments): RL breaks the dream | dream checks end it at the break | so success holds.  Shape: the loop RL policy -> world model -> dream checks -> RL policy is the hero.
Data: data/rope_teaser (hero = noebm_s43 step 2000 episode 16: a fire at 20 that both labellers call real; the verifier cancels the hold at 32, the rope is torn and the first alarm comes at 35, so under VCG-RL it ends as a failure; frames 21, 28, 35 sit over their own steps of the curve; the curve is the of AREA, CONN, DRIFT, each over its threshold.  Pair on the left = step 20000 episode 19, steps 96 and 128), data/pusht (clip v334, unconstrained RL, steps 11 and 32: the T before the squeeze and the same block melted into a Y), data/strip (start 12).  Hero and pairs are picked by hand as clear examples."""
import json
from figkit import *
D = HERE / "data"; Z, J = np.load(D / "rope_teaser.npz"), json.load(open(D / "rope_teaser.json")); P = np.load(D / "pusht.npz"); E = np.load(D / "clamps.npz")
M, TH = U, 0.36; POL, MOD = 0.40, 0.40; PG = GA                                     # margins, title row; policy strip, module strips, arrow gap (as wide as its label), panel gap
S = (W - 2 * M - 2 * PG - 5 * G1 - POL - GA - MOD) / 7; Y0 = M + TH + TGAP; Y1 = Y0 + S + G2; H = Y1 + S + M
WA = 2 * S + G1; XA = M; XB = XA + WA + PG; XM = XB + POL + GA; XT = XM + MOD + G1; WT = 3 * S + 2 * G1; XC = XT + WT + PG
p, s = deck(H)
def title(x, w, runs): text(s, x, M, w, TH, runs, size=T1, align="c")
def tile(img, x, y, name, line): pic(s, img, x, y, S, S, name, line=line)
def strip(x, y, w, h, label, col, tint_): box(s, x, y, w, h, fill=tint_, line=col); text(s, x + w / 2 - h / 2, y + h / 2 - .2, h, .4, label, size=T3, bold=True, align="c", color=col, rot=270)
RC, PC = (18, 14, 126, 122), (26, 36, 104, 114); rope = lambda f: crop(up(f), *RC)

# (left) the break
title(XA, WA, [("RL ", {}), ("breaks", dict(bold=True, color=RED)), (" the dream", {})])
sq = lambda t: crop(up(P["squeeze_f"][t]), *PC)
tile(sq(11), XA, Y0, "a_t11", EDGE); tile(sq(32), XA + S + G1, Y0, "a_t32", RED)
tile(rope(Z["snap_f"][0]), XA, Y1, "a_r0", EDGE); tile(rope(Z["snap_f"][1]), XA + S + G1, Y1, "a_r1", RED)
for y, n, b, by in ((Y0, "PushT", "block deforms", Y0 + S - U), (Y1, "Rope", "rope tears", Y1 + S - U)): chip(s, XA + U, y + U, n, INK); chip(s, XA + S + G1 + S / 2, by, b, RED, ax="c", ay="b")
a = lambda x: XA + (x - PC[0]) / (PC[2] - PC[0]) * S; b = lambda y: Y0 + (y - PC[1]) / (PC[3] - PC[1]) * S
block_arrow(s, (a(28), b(101)), (a(49), b(101)), ORANGE); block_arrow(s, (a(102), b(101)), (a(81), b(101)), ORANGE)

# (middle) the loop
title(XB, XT + WT - XB, [("dream checks", dict(bold=True, color=BLUE)), (" end it at the break", {})])
box(s, XB, Y0, POL, 2 * S + G2, fill=ORANGE_T, line=ORANGE); text(s, XB + POL / 2 - S, Y0 + S + G1 - .2, 2 * S, .4, "RL Policy", size=T3, bold=True, align="c", color=ORANGE_D, rot=270); strip(XM, Y0, MOD, S, "World Model", INK, PALE); strip(XM, Y1, MOD, S, "Dream Checks", BLUE, BLUE_T)
ya, yb = Y0 + S / 2, Y1 + S / 2; x0, x1 = XB + POL + U / 2, XM - U / 2
arrow(s, x0, ya, x1, ya, color=ORANGE); arrow(s, x1, yb, x0, yb, color=RED)
text(s, x0, ya - 0.37, x1 - x0, 0.26, "actions", color=ORANGE_D, align="c"); text(s, x0, yb - 0.37, x1 - x0, 0.26, "failure", color=RED, align="c")
for k in range(3):
    m = [upmask(q) for q in Z["hero_m"][k]]; tile(crop(tint(up(Z["hero_f"][k]), [(m[0], BLUE, .92), (m[1], RED if k == 2 else BLUE, .95)]), *RC), XT + k * (S + G1), Y0, f"b_{k}", (GREEN, GREEN, RED)[k])
chip(s, XT + S / 2, Y0 + S - U, "in both clamps", GREEN, ax="c", ay="b"); chip(s, XT + 2 * (S + G1) + S / 2, Y0 + S - U, "cut-off piece", RED, ax="c", ay="b")
t0, t1, t2 = J["hero"]["t"]; X = lambda t: XT + S / 2 + (t - t0) / (t1 - t0) * (S + G1); inv = lambda x: t0 + (x - XT - S / 2) / (S + G1) * (t1 - t0)
o = Z["hero_o"]; al = int(np.nonzero(o > 1)[0][0]); yl, yt = Y1 + S - 0.38, Y1 + 0.42; Y = lambda v: yl - (yl - yt) * v / 1.5
box(s, XT, Y1, WT, S, fill=BLUE_T); box(s, X(al), Y1, XT + WT - X(al), S, fill=RED_T)
path(s, [[(XT + G2, Y(1)), (X(al), Y(1))]], color=BLUE, dash="dash")
ts = np.arange(J["hero"]["fire"] - 1, al + 1); path(s, [[(X(t), Y(o[t])) for t in ts]], color=BLUE)
oval(s, X(al), Y(o[al]), 0.17, RED); chip(s, X(al) - 0.16, Y(o[al]) - 0.12, "alarm", RED, ax="r", ay="b"); text(s, X(al), yb - .25, XT + WT - X(al), .5, ["episode", "ends"], bold=True, color=RED_D, align="c", spacing=.9)
text(s, XT + G2, Y(1) - .31, 4, .28, "threshold from real episodes", color=BLUE); text(s, X(t0 + 1), Y(o[t0 + 2]) - .34, 2, .28, "check score", color=BLUE, bold=True); text(s, XT + G2, yl + .06, X(al) - XT - G2, .28, "dream step", align="c")

# (right) before / after
title(XC, WA, [("so success ", {}), ("holds", dict(bold=True, color=GREEN))])
xa, xb = XC + S / 2, XC + S + G1 + S / 2; ylo, yhi = Y0 + S - 0.52, Y0 + 0.16; YV = lambda v: ylo - (ylo - yhi) * v / 0.75
for n, v0, v1, sq_, d0, d1 in (("PushT", 7 / 40, 30 / 40, False, -.03, 0), ("Rope", 0 / 125, 74 / 125, True, .0, .03)):
    path(s, [[(xa, YV(v0)), (xb, YV(v1))]], color=GREEN)
    for x, v, c in ((xa, v0, GRAY), (xb, v1, GREEN)): (box(s, x - .08, YV(v) - .08, .16, .16, fill=c, rad=0) if sq_ else oval(s, x, YV(v), .18, c))
    text(s, xa - 1.2, YV(v0) + d0 - .17, 1.2 - .15, .34, f"{100 * v0:.0f}%", size=T2, bold=True, color=GRAY, align="r"); text(s, xb + .15, YV(v1) + d1 - .17, .8, .34, f"{100 * v1:.0f}%", size=T2, bold=True, color=GREEN)
text(s, xa + .05, YV(.60), 1, .28, "PushT"); text(s, xa + .72, YV(.14) - .02, 2, .28, "Rope (+ verifier, hold)")
text(s, XC + .02 - S / 2, Y0 + (S - .36) / 2 - .14, S, .28, "success rate", align="c", rot=270)
for x, n in ((XC, "Unconstrained"), (XC + S + G1, "VCG-RL")): text(s, x, Y0 + S - .28, S, .28, n, bold=True, align="c")
F = E["pair"]; tile(rope(F[0]), XC, Y1, "c_rl", RED); tile(rope(F[1]), XC + S + G1, Y1, "c_ours", GREEN)
chip(s, XC + S / 2, Y1 + U, "rope tears", RED, ax="c"); chip(s, XC + S + G1 + S / 2, Y1 + U, "in both clamps", GREEN, ax="c")
p.save(HERE / "out/teaser.pptx"); print("S", round(S, 3), "H", round(H, 2), "alarm at", al)
