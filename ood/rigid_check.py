"""rigid_check.py (2026-12-06): is the mask a RIGID T once the grippers' occlusion is allowed for? No learning. Per frame the best rigid pose (angle, shift, scale) of the T template minimises
  out  = mask pixels clearly outside the T (> 1 px)                                   -- occlusion cannot explain these
  miss = T pixels (> 1 px inside its edge) that are neither mask nor gripper           -- nor these
  score = (out + miss) / T area.  Gripper = dark or orange pixels of the frame, grown by 2 px.
  off  = where the stem meets the bar is not fitted separately: a slid stem shows up as out + miss."""
import sys
from pathlib import Path
import cv2, numpy as np, torch
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); sys.path.insert(0, "/mnt/slow/iws_data/outputs/10-16/jump_rate/code")
import tshape
dev = "cuda"; ANG = np.arange(-180, 180, 4); SC = (0.97, 1.03, 1.09); SH = 6


def templates():
    T, ss = [], 8
    for s in SC:
        for a in ANG:
            th = np.radians(a); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); p = ((tshape.SHAPE - tshape._c0) @ R.T) * tshape.S * s + 32; im = np.zeros((64 * ss, 64 * ss), np.uint8); cv2.fillPoly(im, [np.round(p * ss).astype(np.int32)], 1); T.append(cv2.resize(im.astype(np.float32), (64, 64), interpolation=cv2.INTER_AREA) > .5)
    k = np.ones((3, 3), np.uint8); T = np.array(T).astype(np.uint8); return T, np.array([cv2.dilate(t, k) for t in T]), np.array([cv2.erode(t, k) for t in T])


T, TD, TE = templates(); AREA = T.reshape(len(T), -1).sum(1); tD, tE = (torch.from_numpy(x).float().to(dev) for x in (TD, TE)); sE = tE.flatten(1).sum(1)
SHIFTS = [(dy, dx) for dy in range(-SH, SH + 1, 1) for dx in range(-SH, SH + 1, 1)]


def gripper(fr):
    h = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV); g = (h[..., 2] < 95) | (((h[..., 0] < 22)) & (h[..., 1] > 135)); return cv2.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8))


@torch.no_grad()
def check(frames, masks):
    """frames (N,128,128,3) uint8 rgb, masks (N,128,128) 0/1 -> dict of arrays score, out, miss (px), ang (deg), t (index of template), dy, dx, cy, cx"""
    N = len(masks); R = {k: np.zeros(N) for k in ("score", "out", "miss", "ang", "k", "y", "x")}
    for b in range(0, N, 64):
        m = masks[b:b + 64].astype(np.uint8); gr = np.stack([gripper(np.ascontiguousarray(f)) for f in frames[b:b + 64]]); n = len(m); c = np.array([(np.nonzero(x)[0].mean(), np.nonzero(x)[1].mean()) if x.sum() > 30 else (64, 64) for x in m]).round().astype(int); P = 40
        pm, pe = np.pad(m, ((0, 0), (P, P), (P, P))), np.pad(np.maximum(m, gr), ((0, 0), (P, P), (P, P))); best = torch.full((n,), 1e9, device=dev); rec = torch.zeros(n, 5, device=dev); tot = torch.from_numpy(m.reshape(n, -1).sum(1)).float().to(dev)
        for dy, dx in SHIFTS:
            cy, cx = c[:, 0] + dy + P, c[:, 1] + dx + P; A = torch.from_numpy(np.stack([pm[i, cy[i] - 32:cy[i] + 32, cx[i] - 32:cx[i] + 32] for i in range(n)])).float().to(dev).flatten(1); B = torch.from_numpy(np.stack([pe[i, cy[i] - 32:cy[i] + 32, cx[i] - 32:cx[i] + 32] for i in range(n)])).float().to(dev).flatten(1)
            out = tot[:, None] - A @ tD.flatten(1).T; miss = sE[None] - B @ tE.flatten(1).T; s = out + miss; v, k = s.min(1); up = v < best; best = torch.where(up, v, best); rec[up] = torch.stack([out.gather(1, k[:, None])[:, 0], miss.gather(1, k[:, None])[:, 0], k.float(), torch.from_numpy(c[:, 0] + dy).float().to(dev), torch.from_numpy(c[:, 1] + dx).float().to(dev)], 1)[up]
        r = rec.cpu().numpy(); k = r[:, 2].astype(int); sl = slice(b, b + n); R["out"][sl], R["miss"][sl], R["k"][sl], R["y"][sl], R["x"][sl] = r[:, 0], r[:, 1], k, r[:, 3], r[:, 4]; R["ang"][sl] = ANG[k % len(ANG)]; R["score"][sl] = (r[:, 0] + r[:, 1]) / AREA[k]
    return R
