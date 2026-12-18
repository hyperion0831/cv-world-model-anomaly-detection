"""vae.py (2026-12-16): shape VAEs trained on REAL masks only (the PushT detector's SHAPE, ood_general_20261208, made per object):
  rope  full 128x128 frame (the rope spans the picture)        z 32   score SHAPE = 1 - IoU of the 3x3-dilated reconstruction and mask (thin object: 1 px slack)
  clip  48x48 crop at 256 px around each 'black clip' instance  z 16   same score, per instance
Split of the 276 real train episodes: 36 CALIBRATION episodes (positions 5, 12, 19 of every one of the 12 condition chains; thresholds only) and 240 for training. real_val (24) = held-out test.
~/venvs/sam3_est python code/vae.py {rope|clip} [steps]"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
O = Path(__file__).resolve().parents[1]; M = O / "res/masks"; dev = "cuda"


def unpack(p, n=128): return np.unpackbits(p, axis=-1)[..., :n].astype(bool)


def split():
    z = np.load(M / "real_train.npz"); ids = z["episode_ids"]; L = z["ep_len"]; st = np.r_[0, np.cumsum(L)[:-1]]
    cond = ids // 25; pos = np.zeros(len(ids), int)
    for c in np.unique(cond):
        k = np.where(cond == c)[0]; pos[k] = np.arange(len(k))
    cal = np.isin(pos, (5, 12, 19)); return st, L, ~cal, cal


class VAE(nn.Module):
    def __init__(s, res, zd, ch=(32, 64, 128, 128, 256)):
        super().__init__(); n = {128: 5, 48: 4}[res]; c = [1] + list(ch[:n]); s.n, s.c, s.f = n, c, res // 2 ** n
        s.e = nn.Sequential(*[m for i in range(n) for m in (nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU())], nn.Flatten(), nn.Linear(c[-1] * s.f * s.f, 2 * zd))
        s.d0 = nn.Linear(zd, c[-1] * s.f * s.f)
        s.d = nn.Sequential(*[m for i in range(n, 1, -1) for m in (nn.ConvTranspose2d(c[i], c[i - 1], 4, 2, 1), nn.GroupNorm(8, c[i - 1]), nn.SiLU())], nn.ConvTranspose2d(c[1], 1, 4, 2, 1))

    def enc(s, x): return s.e(x[:, None]).chunk(2, -1)
    def dec(s, z): return s.d(s.d0(z).view(-1, s.c[-1], s.f, s.f))[:, 0]


def dil(x): return F.max_pool2d(x[:, None], 3, 1, 1)[:, 0]
def iou(p, x): return (torch.minimum(p, x).flatten(-2).sum(-1) + 1) / (torch.maximum(p, x).flatten(-2).sum(-1) + 1)


@torch.no_grad()
def score(net, X, bs=2048):
    """X (N,r,r) bool -> SHAPE (N,), z mean (N,zd)"""
    S, Z = [], []
    for b in range(0, len(X), bs):
        x = torch.as_tensor(X[b:b + bs], device=dev).float(); m, _ = net.enc(x); r = (net.dec(m) > 0).float(); S.append(1 - iou(dil(r), dil(x))); Z.append(m)
    return torch.cat(S).cpu().numpy(), torch.cat(Z).cpu().numpy()


def data(kind, which):
    z = np.load(M / "real_train.npz"); st, L, tr, cal = split(); sel = tr if which == "train" else cal
    if kind == "rope":
        fr = np.concatenate([np.arange(st[i], st[i] + L[i]) for i in np.where(sel)[0]]); return unpack(z["rope"][fr])
    ep = np.searchsorted(np.cumsum(L), z["ci_frame"], side="right"); k = sel[ep]; return unpack(z["ci_crop"][k], 48)


def train(kind, steps=8000):
    torch.manual_seed(0); X = torch.as_tensor(data(kind, "train"), device=dev).float(); res, zd = (128, 32) if kind == "rope" else (48, 16)
    net = VAE(res, zd).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); print(kind, "train masks", len(X), flush=True)
    for i in range(steps):
        x = X[torch.randint(len(X), (256,), device=dev)]; m, lv = net.enc(x); zz = m + torch.randn_like(m) * (.5 * lv).exp(); y = net.dec(zz)
        bce = F.binary_cross_entropy_with_logits(y, x, pos_weight=torch.tensor(3., device=dev)); p = torch.sigmoid(y); dice = 1 - (2 * (p * x).flatten(1).sum(1) + 1) / (p.flatten(1).sum(1) + x.flatten(1).sum(1) + 1)
        kl = -.5 * (1 + lv - m ** 2 - lv.exp()).sum(-1).mean(); l = bce + .5 * dice.mean() + 1e-4 * kl
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2000 == 0 or i == steps - 1:
            net.eval(); s, _ = score(net, data(kind, "cal")[::7]); net.train(); print(kind, i, f"loss {l:.3f} kl {kl:.1f} | calibration SHAPE median {np.median(s):.3f} p99 {np.percentile(s, 99):.3f}", flush=True)
    torch.save(net.state_dict(), O / f"res/vae_{kind}.pt")


def load(kind):
    net = VAE(*((128, 32) if kind == "rope" else (48, 16))).to(dev).eval(); net.load_state_dict(torch.load(O / f"res/vae_{kind}.pt", weights_only=True)); return net


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8000)
