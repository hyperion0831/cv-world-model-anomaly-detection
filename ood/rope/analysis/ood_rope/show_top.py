"""show_top.py SRC SIGNAL N [cal]: the N highest frames of SIGNAL in SRC (one per episode), each: frame | rope mask | VAE reconstruction (rope) -> fig/top_<SRC>_<SIGNAL>.png"""
import sys, numpy as np, cv2, torch
sys.path.insert(0, __file__.rsplit("/", 1)[0]); import vae as V; from sheets import frames
src, sig, N = sys.argv[1], sys.argv[2], int(sys.argv[3]); s = np.load(V.O / f"res/scores/{src}.npz"); L = s["ep_len"]; st = np.r_[0, np.cumsum(L)[:-1]]; x = s[sig].copy()
p = np.r_[np.minimum(x[:-1], x[1:]), 0]
if len(sys.argv) > 4:
    _, _, tr, cal = V.split(); keep = np.zeros(len(x), bool)
    for i in np.where(cal)[0]: keep[st[i]:st[i] + L[i]] = True
    p[~keep] = -1
ep = np.searchsorted(np.cumsum(L), np.arange(len(x)), side="right"); best = {}
for i in np.argsort(p)[::-1]:
    if ep[i] not in best and i - st[ep[i]] >= 2: best[ep[i]] = i
    if len(best) == N: break
R = V.unpack(np.load(V.M / f"{src}.npz")["rope"]); net = V.load("rope"); rows = []
for e, i in best.items():
    t = i - st[e]; fr = frames(src, int(e))[t]
    with torch.no_grad():
        m, _ = net.enc(torch.as_tensor(R[i:i + 1], device=V.dev).float()); rc = (net.dec(m)[0] > 0).cpu().numpy()
    g = lambda a: cv2.cvtColor((a * 255).astype(np.uint8), cv2.COLOR_GRAY2RGB)
    r = np.concatenate([cv2.resize(q, (192, 192), interpolation=cv2.INTER_NEAREST) for q in (fr, g(R[i]), g(rc))], 1); cv2.putText(r, f"ep{e} t{t} {sig} {p[i]:.2f}", (3, 14), 0, .45, (255, 0, 0), 1); rows.append(r)
cv2.imwrite(str(V.O / f"fig/top_{src}_{sig}.png"), np.concatenate([np.concatenate(rows[k:k + 2], 1) for k in range(0, len(rows) - 1, 2)])[:, :, ::-1])
