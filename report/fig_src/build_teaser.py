"""build_teaser.py (2026-12-17): Fig. 1 of the report as an editable slide (teaser_fig skill; design system ds_paper.py). ~/venvs/pptx python.
Claim: RL policies break world-model dreams | object checks on SAM 3 masks catch the break | pixel signals miss it, and ending episodes on
the alarm restores valid wins.  Layout constants below; every size derives from U.  -> teaser.pptx (render: render.sh)"""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from ds_paper import *
A = ASSETS; meta = json.load(open(A / "meta.json"))
M, GAP, PG, TH = 2 * U, U, 3 * U, 0.40           # outer margin, sibling gap, panel gap, title row
S = 1.20                                          # panel (a) tile
CROP = {"pusht": (80, 80, 432, 432), "rope": (48, 56, 464, 472)}   # square crops of the 512 px assets: the objects, not the empty table
Y0 = M + TH + U                                   # content top
CH = 2 * S + 2 * U                                # content height (two rows, an independent-group gap between)
H_ = Y0 + CH + M
XA, WA = M, 4 * S + 3 * GAP
XB = XA + WA + PG; HB = CH                        # hero image (square)
XB2 = XB + HB + 2 * U
WC = 3.90; XC = W - M - WC; WB2 = XC - PG - XB2
p = deck(); p.slide_height = Inches(H_); s = blank(p)


def title(x, w, runs):
    text(s, x, M, w, TH, [runs], size=T1, align="c", anchor="m")


def img(name, crop=None):
    im = Image.open(A / name).convert("RGB")
    return np.array(im if crop is None else im.crop(crop))


# (a) dreams break -----------------------------------------------------------------------------------------------------------------
title(XA, WA, [("RL policies ", {}), ("break", dict(bold=True, color=RED)), (" the dream", {})])
rows = [("PushT", [("pusht_t10.png", EDGE), ("pusht_t16.png", EDGE), ("pusht_t18.png", RED), ("pusht_t28.png", RED)], 3),
        ("Rope", [("rope_t24.png", EDGE), ("rope_t96.png", EDGE), ("rope_t176.png", RED), ("rope_t200.png", RED)], 0)]
for r, (lab, tiles, succ) in enumerate(rows):
    y = Y0 + r * (S + 2 * U)
    for k, (f, col) in enumerate(tiles):
        x = XA + k * (S + GAP); pic(s, img(f, CROP[f.split("_")[0]]), x, y, S, S, line=col, name=f"a_{r}_{k}")
        if k == succ:
            chip(s, x + S - U, y + S - U, "success", ORANGE, ax="r", ay="b", h=0.30, padx=0.10)
    chip(s, XA + U, y + U, lab, INK, h=0.30, padx=0.10)
    # time arrow under nothing: the order of the tiles is the time order; the caption says so

# (b) object checks -------------------------------------------------------------------------------------------------------------------
title(XB, XC - PG - XB, [("Object checks", dict(bold=True, color=TEAL)), (" catch the break", {})])
pic(s, img("rope_masks_t176.png", (96, 96, 512, 512)), XB, Y0, HB, HB, line=TEAL, name="b_masks")
chip(s, XB + U, Y0 + U, "SAM 3 masks", TEAL, h=0.30, padx=0.10)
for k, (lab, col) in enumerate((("occluders", "6E727D"), ("cut-off piece", RED))):   # legend, bottom right (empty table there)
    chip(s, XB + HB - U, Y0 + HB - U - k * (0.30 + U), lab, col, ax="r", ay="b", h=0.30, padx=0.10)
# four checks, 2 x 2 cards
CW, CHh = (WB2 - GAP) / 2, 0.62
for i, (name, sub) in enumerate((("Shape", "redrawable"), ("Area", "conserved"), ("Connectivity", "via occluders"), ("Static parts", "stay put"))):
    x = XB2 + (i % 2) * (CW + GAP); y = Y0 + (i // 2) * (CHh + GAP)
    box(s, x, y, CW, CHh, fill=TEAL_T, line=None)
    text(s, x, y + 0.06, CW, CHh / 2 - 0.02, [[(name, dict(bold=True, color=TEAL, size=T2))]], align="c", anchor="m")
    text(s, x, y + CHh / 2, CW, CHh / 2 - 0.06, [[(sub, dict(color=INK, size=T3))]], align="c", anchor="m")
# the trace: max over checks of score / threshold, for the rope episode above
py0 = Y0 + 2 * CHh + GAP + 2 * U; ph = Y0 + CH - py0 - 0.26; px0 = XB2 + 0.30; pw = WB2 - 0.30
cb = np.array(meta["rope"]["conn"])[:-1]; thr = meta["rope"]["thr"]["conn"]; T = len(cb); ymax = 0.45
X = lambda t: px0 + pw * t / (T - 1); Yv = lambda v: py0 + ph - ph * min(v, ymax) / ymax
path(s, [[(px0, py0), (px0, py0 + ph), (px0 + pw, py0 + ph)]], color=GRAY, pt=LINE_PT)              # axes
path(s, [[(px0, Yv(thr)), (px0 + pw, Yv(thr))]], color=GRAY, pt=LINE_PT, dash="dash")               # threshold
al = int(np.nonzero(cb[2:] > thr)[0][0]) + 2; text(s, X(al) + 0.12, Yv(thr) + 0.03, px0 + pw - X(al) - 0.12, py0 + ph - Yv(thr) - 0.05, [[("real-data", dict(color=GRAY))], [("threshold", dict(color=GRAY))]], align="l", anchor="m", spacing=0.9)
pts = [(X(t), Yv(v)) for t, v in enumerate(cb)]
path(s, [pts], color=TEAL, pt=LINE_PT)
fire = meta["rope"]["fire"]; al = int(np.nonzero(cb[2:] > thr)[0][0]) + 2
path(s, [[(X(fire), py0), (X(fire), py0 + ph)]], color=ORANGE, pt=LINE_PT, dash="sysDot"); oval(s, X(al), Yv(cb[al]), 0.16, RED)
text(s, X(fire) + U, py0 - 0.03, 1.0, 0.22, [[("success", dict(color=ORANGE, bold=True))]], align="l", anchor="t")
text(s, X(al) - 0.5, Yv(cb[al]) - 0.30, 1.0, 0.24, [[("alarm", dict(color=RED, bold=True))]], align="c", anchor="b")
text(s, XB2 - ph / 2 + 0.13, py0 + ph / 2 - 0.13, ph, 0.26, [[("connectivity", dict(color=GRAY))]], align="c", anchor="m", rot=270, wrap=False)
text(s, px0, py0 + ph + 0.01, pw, 0.24, [[("dream step", dict(color=GRAY))]], align="c", anchor="t")

# (c) results ---------------------------------------------------------------------------------------------------------------------------
title(XC, WC, [("Pixels miss it; ", {}), ("checks", dict(bold=True, color=TEAL)), (" fix RL", {})])
LW_ = 1.55; BX = XC + LW_; BW = WC - LW_ - 0.55


def bars(y, head, rows, total, suf=""):
    text(s, XC, y, WC, 0.26, [[(head, dict(bold=True, color=INK))]], align="l", anchor="m")
    bh, bg = 0.18, 0.05; y += 0.26 + U
    for lab, v, col in rows:
        text(s, XC, y, LW_ - U, bh, [[(lab, dict(color=INK))]], align="r", anchor="m")
        if v > 0: box(s, BX, y, max(BW * v / total, 0.04), bh, fill=col, rad=0.03)
        else: box(s, BX, y, 0.03, bh, fill=col, rad=0)
        text(s, BX + BW * v / total + U, y, 0.7, bh, [[(f"{v}{suf}", dict(color=col, bold=True))]], anchor="m")
        y += bh + bg
    return y


# 12-18: pixel signals (frame difference, flow residual, PCA: all 0) on one row, the zero-shot Qwen3-VL-8B added; second group = both tasks:
# PushT wins without alarm (7 / 30 of 40), rope episodes seated at t = 200 by the blind labels (0 / 74 of 125: baseline / VHD)
y = bars(Y0, "Broken rope windows caught (of 21)", [("Pixel signals", 0, GRAY), ("Zero-shot VLM", 3, GRAY), ("Object checks", 21, TEAL)], 21)
bars(y + 2 * U, "Successes that hold up (% of episodes)", [("PushT  RL", 18, ORANGE), ("+ alarms", 75, TEAL), ("Rope  RL", 0, ORANGE), ("+ checks", 59, TEAL)], 100, "%")
p.save(Path(__file__).with_name("teaser.pptx")); print("saved; slide", W, "x", round(H_, 2), "in")
