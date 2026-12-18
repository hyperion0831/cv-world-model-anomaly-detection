"""A picture of the program-made bad samples the general GRU (gru_g.py) is trained on: one real 24-step window, the change starts at step 10; grey = normal step, red = labelled bad."""
import sys
from pathlib import Path
import cv2, numpy as np, torch
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); O = R / "outputs/diagnostics/ood_general_20261208"
import ood.mask_gru2 as g2, ood.mask_gru4 as g4
from ood.mask_gru import dev, shift, windows
from PIL import Image, ImageDraw, ImageFont
import glob
torch.manual_seed(5); np.random.seed(5); X, C, st, ends, tr, cal, val, n = g4.data(); real = tr[tr < 416 + 47]
for _ in range(400):
    ix = windows(st, ends, real, 1, 24); x = X[ix].float() / 255; a = x.sum((2, 3)); mv = (C[ix][0, -1] - C[ix][0, 0]).norm()
    if 430 < a.min() and a.max() < 500 and 6 < mv < 16 and (C[ix] - 64).abs().max() < 25: break
io = windows(st, ends, real, 1, 24); rot = torch.full((1,), .02, device=dev); c = C[ix]; o = X[io].float() / 255; rows = []
def add(nm, f, lab=None):
    y, k, l = f(); rows.append((nm, y[0].cpu().numpy(), k[0].cpu().numpy(), (l[0] > 0).cpu().numpy()))
add("正常（原样）", lambda: g2.corrupt(x, c, (-1,), rot, start=10, steps=3))
add("突然转向", lambda: g2.corrupt(x, c, (0,), rot, start=10, steps=3))
add("糊成一团再变向", lambda: g2.corrupt(x, c, (1,), rot, start=10, steps=4))
add("切掉一块", lambda: g2.corrupt(x, c, (2,), rot, start=10, steps=6))
add("拉伸 / 缩小", lambda: g2.corrupt(x, c, (3,), rot, start=10, steps=6))
add("换成另一段录像", lambda: g2.corrupt(x, c, (5,), rot, other=o, start=10, steps=1))
ss = torch.rand
def plain(f):                                     # skew_slide turns every window by a random angle: draw until the angle is small
    for s in range(3000):
        torch.manual_seed(s); r = f()
        torch.manual_seed(s); torch.rand(1, device=dev)
        if (r[0][0, 0] - x[0, 0]).abs().mean() < .03: return r
    return r
add("斜着歪掉", lambda: plain(lambda: g4.skew_slide(x, c, start=10, steps=6, deg=30, kinds=(0,))))
add("突然平移", lambda: plain(lambda: g4.skew_slide(x, c, start=10, steps=3, kinds=(1,))))
T = [4, 8, 9, 10, 11, 12, 13, 14, 16, 20]; S = 112; W = 190; H = 30; font = ImageFont.truetype(sorted(glob.glob("/usr/share/fonts/**/NotoSansCJK-Regular.ttc", recursive=True) + glob.glob("/usr/share/fonts/**/*CJK*.ttc", recursive=True) + glob.glob("/usr/share/fonts/**/wqy*.ttc", recursive=True))[0], 20)
im = Image.new("RGB", (W + len(T) * (S + 6), H + len(rows) * (S + 6)), "white"); d = ImageDraw.Draw(im)
for j, t in enumerate(T): d.text((W + j * (S + 6) + 22, 2), f"第 {t + 1} 步", fill="black", font=font)
for i, (nm, y, k, l) in enumerate(rows):
    d.text((8, H + i * (S + 6) + S // 2 - 14), nm, fill="black", font=font)
    for j, t in enumerate(T):
        full = np.zeros((192, 192), np.uint8); cx, cy = (np.round(k[t]).astype(int) + 32); full[np.clip(cy - 32, 0, 128):np.clip(cy - 32, 0, 128) + 64, np.clip(cx - 32, 0, 128):np.clip(cx - 32, 0, 128) + 64] = y[t] > .5
        c0 = np.round(rows[0][2][10]).astype(int) + 32; q = full[c0[1] - 40:c0[1] + 40, c0[0] - 40:c0[0] + 40]; q = cv2.resize(q, (S, S), interpolation=cv2.INTER_NEAREST); col = np.array([200, 40, 40] if l[t] else [90, 90, 90]); bg = np.array([255, 235, 235] if l[t] else [238, 238, 238])
        im.paste(Image.fromarray(np.where(q[..., None] > 0, col, bg).astype(np.uint8)), (W + j * (S + 6), H + i * (S + 6)))
im.save(O / "negatives.png"); print(im.size)
