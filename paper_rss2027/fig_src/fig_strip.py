"""fig_strip.py: one start, three policies (column).  Read-out: "without checks the rope tears; with the gate alone it slips out; with hold and checks it ends in both clamps."  Data: data_strip.py (start chosen by rule).
Under each row, every step of the episode: GREEN = the verifier finds the rope in both clamps (v >= 0.5), GRAY = it does not, RED = after the first alarm; the ink ticks on the bars are the four frames, a red dot is the first alarm."""
import json
from figkit import *
D = HERE / "data"; Z, J = np.load(D / "strip.npz"), json.load(open(D / "strip.json")); F, V, VA = Z["frames"], Z["v"], Z["v_all"]; w = WCOL
C = (14, 36, 126, 110); n = F.shape[1]; TW = (w - 2 * U - (n - 1) * G1) / n; TH = TW * (C[3] - C[1]) / (C[2] - C[0]); LAB, NAMEH, BAR = 0.28, 0.32, 0.12; AX = .30; ROW = NAMEH + G1 / 2 + TH + G1 + BAR + AX; Y0 = U
H = Y0 + 3 * ROW + 2 * G2 + LAB + U; p, s = deck(H, w); X = lambda k: U + k * (TW + G1); XS = lambda t: U + (w - 2 * U) * t / 200
ROWS = (("unconstrained", "Unconstrained", "the rope tears", RED), ("V", "Gate only (V)", "the rope slips out", GRAY), ("VHD", "VCG-RL (ours)", "the rope ends in both clamps", GREEN)); st = lambda al, t, v: RED if 0 <= al <= t else GREEN if v >= .5 else GRAY
for i, (key, name, end, col) in enumerate(ROWS):
    y = Y0 + i * (ROW + G2); al = J["alarm"][key]; text(s, U, y, w / 2, NAMEH, name, size=T2, bold=True); text(s, w / 2, y, w / 2 - U, NAMEH, end, color=col, bold=True, align="r"); yt = y + NAMEH + G1 / 2; yb = yt + TH + G1
    for k, t in enumerate(J["t"]): pic(s, crop(up(F[i, k]), *C), X(k), yt, TW, TH, f"{key}_{t}", line=st(al, t, V[i, k])); chip(s, X(k) + TW - U, yt + TH - U, str(t), INK, ax="r", ay="b")
    box(s, U, yb + BAR / 4, w - 2 * U, BAR / 2, fill=GRAY, rad=0); c = [st(al, t, VA[i, t]) for t in range(201)]; a = 0
    for t in range(1, 201):
        if t == 200 or c[t] != c[a]: (c[a] != GRAY and box(s, XS(a), yb, XS(t) - XS(a), BAR, fill=c[a], rad=0)); a = t
    for t in J["t"]: x_ = min(XS(t), w - U - LW / 2); path(s, [[(x_, yb - .05), (x_, yb + BAR + .05)]], color=INK)
    for t in J["t"]: text(s, XS(t) - (.5 if t < 200 else 1), yb + BAR + .03, 1, LAB, str(t), align="c" if t < 200 else "r")
    if al >= 0: oval(s, XS(al), yb + BAR / 2, .2, RED)
yl = Y0 + 3 * ROW + 2 * G2
LG = (("in both clamps", GREEN), ("not in both clamps", GRAY), ("after the first alarm", RED)); x = (w - sum(.24 + G1 + tw(l, T3) for l, _ in LG) - 2 * TGAP) / 2
for l, c in LG: h_ = BAR / 2 if c == GRAY else BAR; box(s, x, yl + LAB / 2 - h_ / 2, .24, h_, fill=c, rad=0); text(s, x + .24 + G1, yl, 3, LAB, l); x += .24 + G1 + tw(l, T3) + TGAP
p.save(HERE / "out/strip.pptx"); print("strip", round(H, 2), V.round(2).tolist())
