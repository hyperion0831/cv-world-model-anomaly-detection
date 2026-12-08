"""mask_gru4.py (2026-12-06): fourth version = mask_gru3 'MS' (see there) plus, after the check of the user's 20 new up11 demos:
  fine class   + the 80 OLD up11 demos (dream, human, rigid-T check <= 0.017): the VAE and the GRU had never seen 'both grippers under the bar'. They go through the same corruptions as
                 the real windows, so 'is a dream demo' is no cue.
  bad class    + skew (shear 8-35 deg over 1-16 steps: ep018's kind), more arm cuts, sudden sideways jumps (12-30 px within 1-4 steps)
Held out of all training: the 20 new demos + the dropped ep018, every up11 policy rollout, the 47 calibration + 51 validation real episodes.
iws python:  ood/mask_gru4.py ae | clf SEED..."""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
import ood.mask_gru as g, ood.mask_gru2 as g2, ood.mask_gru3 as g3
from ood.mask_gru import D, dev, recentre, windows
FD = g3.FD; OUT = REPO / "outputs/diagnostics/ood_mask_gru4_20261206"; CHK = REPO / "outputs/diagnostics/ood_demo_check_20261206"; OUT.mkdir(parents=True, exist_ok=True)
OLD_DEMOS = ("ours_medium_up11", "ours_medium_up11_train30", "ours_medium_up11_train30_5mm")


def weight(name):                                    # a trained file: this machine's run folder, else the copy in git
    p = OUT / name; return p if p.exists() else REPO / "repro_assets/ood" / name


def data():
    """real crops + the old demos appended -> X, C, st, ends, tr (training episode ids, demos twice), cal, val, n_real_frames"""
    X, C, _, st, ends, tr, cal, val, _ = g.load(); n = len(X); xs, cs, s2, e2, o = [X], [C], list(st), list(ends), n; ids = []
    for d in OLD_DEMOS:
        q = np.load(CHK / f"{d}.masks.npz"); x, c = g.small(q["M"]); xs.append(torch.from_numpy(x).to(dev)); cs.append(torch.from_numpy(c).to(dev))
        for l in q["lens"]:
            s2.append(o); e2.append(o + int(l)); ids.append(len(s2) - 1); o += int(l)
    return torch.cat(xs), torch.cat(cs), np.array(s2), np.array(e2), np.r_[tr[tr < 463], ids, ids], cal, val, n


def ae_train(steps=12000):
    X, C, st, ends, tr, cal, val, _ = data(); net = g.AE().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); idx = torch.from_numpy(np.concatenate([np.arange(st[k], ends[k]) for k in tr])).to(dev)
    for i in range(steps):
        x = X[idx[torch.randint(len(idx), (256,), device=dev)]].float() / 255
        if i % 2:
            x = g.warp(x, torch.rand(256, device=dev) * 6.28, torch.ones(256, device=dev), torch.ones(256, device=dev), *g.centre(x))
        mu, lv = net.enc(x); z = mu + torch.randn_like(mu) * (.5 * lv).exp(); l = F.binary_cross_entropy_with_logits(net.dec(z), x, reduction="none").sum((1, 2)).mean(); kl = -.5 * (1 + lv - mu ** 2 - lv.exp()).sum(-1).mean(); opt.zero_grad(); (l + kl).backward(); opt.step(); sch.step()
        if i % 4000 == 0 or i == steps - 1:
            with torch.no_grad():
                v = torch.cat([X[st[k]:ends[k]] for k in val[:20]]).float() / 255; print("ae4", i, f"bce {l:.1f} val IoU {g.iou(torch.sigmoid(net.dec(net.enc(v)[0])), v).mean():.3f}", flush=True)
    torch.save(net.state_dict(), OUT / "ae4.pt")


def get_ae():
    net = g.AE().to(dev); net.load_state_dict(torch.load(weight("ae4.pt"), weights_only=True)); net.eval(); [p.requires_grad_(False) for p in net.parameters()]; return net


def affine(x, M, cx, cy):                             # x (N,64,64); output point p shows input point M (p - c) + c ; one bilinear read, like g.warp
    u = (torch.arange(64, device=x.device) + .5) / 32 - 1; yy, xx = torch.meshgrid(u, u, indexing="ij"); v = lambda t: t[:, None, None]; X, Y = xx[None] - v(cx / 32 - 1), yy[None] - v(cy / 32 - 1)
    return F.grid_sample(x[:, None], torch.stack([v(M[:, 0, 0]) * X + v(M[:, 0, 1]) * Y + v(cx / 32 - 1), v(M[:, 1, 0]) * X + v(M[:, 1, 1]) * Y + v(cy / 32 - 1)], -1), align_corners=False)[:, 0]


def skew_slide(w, C, start=None, steps=None, deg=None, kinds=(0, 1, 2, 2)):
    """w (B,L,64,64) 0..1, C (B,L,2). kind 0 = skew, 1 = sudden sideways jump, 2 = untouched; every window is turned by a random angle with ONE warp + binarised, as in g2.corrupt"""
    B, L = w.shape[:2]; kd = torch.tensor(kinds, device=dev)[torch.arange(B, device=dev) % len(kinds)]; U = lambda lo, hi: lo + (hi - lo) * torch.rand(B, device=dev); s = torch.randint(4, L - 3, (B,), device=dev) if start is None else torch.full((B,), start, device=dev)
    m = torch.where(kd == 1, torch.randint(1, 5, (B,), device=dev), torch.randint(1, 17, (B,), device=dev)) if steps is None else torch.full((B,), steps, device=dev); t = torch.arange(L, device=dev)[None]; al = ((t - s[:, None] + 1).float() / m[:, None]).clamp(0, 1)
    R, th = U(0, 6.283), U(0, 6.283); dg = U(8, 35) if deg is None else torch.full((B,), float(deg), device=dev); k = torch.tan(torch.deg2rad(dg))[:, None] * al * (kd == 0)[:, None] * (torch.randint(0, 2, (B,), device=dev) * 2 - 1)[:, None]
    ex = lambda v: v[:, None].expand(B, L).flatten(); rot = lambda a: torch.stack([torch.stack([torch.cos(a), torch.sin(a)], -1), torch.stack([-torch.sin(a), torch.cos(a)], -1)], -2); q = ex(th); Q = rot(q); S = torch.eye(2, device=dev).repeat(B * L, 1, 1); S[:, 0, 1] = k.flatten()
    M = Q.transpose(1, 2) @ S @ Q @ rot(ex(R)); x = w.flatten(0, 1); cx, cy = g.centre(x); y = (affine(x, M, cx, cy) > .5).float(); c = C.flatten(0, 1) + torch.stack([torch.cos(q), torch.sin(q)], -1) * (al.flatten() * ex(U(12, 30)) * ex((kd == 1).float()))[:, None]
    d = c - 64; a = ex(R); c = 64 + torch.stack([torch.cos(a) * d[:, 0] - torch.sin(a) * d[:, 1], torch.sin(a) * d[:, 0] + torch.cos(a) * d[:, 1]], -1); y, c = recentre(y, c); lab = torch.where((kd == 0)[:, None], (k.abs() >= np.tan(np.radians(6))).float(), (al > 0).float() * (kd == 1)[:, None]); return y.view_as(w), c.view_as(C), lab


def train(seed, steps=10000):
    torch.manual_seed(seed); np.random.seed(seed); X, C, st, ends, tr, cal, val, n = data(); ae = get_ae(); net = g3.Clf().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); L = 24
    f = np.load(g3.JR / "audit/real_tshape.npz")["fit"]; phi, gd = np.zeros(len(X)), np.zeros(len(X), bool); phi[:len(f)] = np.radians(np.nan_to_num(f[:, 1])); gd[:len(f)] = np.nan_to_num(f[:, 0]) > .78; psi = torch.from_numpy(phi + np.pi / 2).float().to(dev); good = torch.from_numpy(gd).to(dev); dr = g3.up5(); pos = [d for d in dr if (d[2] == 1).any()]; neg = [d for d in dr if not (d[2] == 1).any()]

    def dream(b):
        xs, cs, ls = [], [], []
        for i in range(b):
            x, c, l = (pos if i % 2 == 0 else neg)[np.random.randint(len(pos if i % 2 == 0 else neg))]; s = np.random.randint(0, len(x) - L + 1)
            if i % 2 == 0:
                t = int(np.argmax(l == 1)); s = int(np.clip(np.random.randint(t - 18, t - 2), 0, len(x) - L))
            xs.append(x[s:s + L]); cs.append(c[s:s + L]); ls.append(l[s:s + L])
        x, c, l = torch.from_numpy(np.stack(xs)).to(dev).float() / 255, torch.from_numpy(np.stack(cs)).to(dev), torch.from_numpy(np.stack(ls)).float().to(dev); y, k, _ = g2.corrupt(x, c, (-1,), torch.rand(b, device=dev) * 6.283); return y, k, l

    for i in range(steps):
        a, b, e = windows(st, ends, tr, 48, L), windows(st, ends, tr, 24, L), None
        parts = [g3.synth(X, C, psi, good, st, ends, tr, 96, L), dream(48), skew_slide(X[a].float() / 255, C[a]), g2.corrupt(X[b].float() / 255, C[b], (2, -1), torch.rand(24, device=dev) * 6.283)]
        x, c, y = (torch.cat(v) for v in zip(*parts)); v = g3.fvec(ae, x.flatten(0, 1), c.flatten(0, 1)).view(len(x), L, FD); v = v + .05 * torch.randn_like(v); o = net(v); l = (F.binary_cross_entropy_with_logits(o, y.clamp(min=0), reduction="none") * (y >= 0))[:, 3:].mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2500 == 0 or i == steps - 1:
            print(f"seed {seed}", i, f"loss {l:.3f}  fine {(o[y == 0] > 0).float().mean():.3f} bad {(o[y == 1] > 0).float().mean():.3f}", flush=True)
    torch.save(net.state_dict(), OUT / f"clf_s{seed}.pt")


class Det:
    """score(x, c): x (T,64,64) uint8 crops, c (T,2) centres (g.small) -> per-step dict: one column per seed, ENS = their mean, AE = the VAE's reconstruction error"""
    def __init__(s, seeds=(0, 1, 2)):
        s.ae = get_ae(); s.nets = {}
        for k in seeds:
            if weight(f"clf_s{k}.pt").exists():
                s.nets[k] = g3.Clf().to(dev).eval(); s.nets[k].load_state_dict(torch.load(weight(f"clf_s{k}.pt"), weights_only=True))

    @torch.no_grad()
    def score(s, x, c):
        x, c = torch.as_tensor(np.asarray(x)).to(dev).float() / 255, torch.as_tensor(np.asarray(c)).float().to(dev); T = len(x); ix = (torch.arange(T, device=dev)[:, None] + torch.arange(-23, 1, device=dev)).clamp(min=0); acc = {k: 0 for k in s.nets}
        for r in (.6, 2.2, 4.):
            y, k, _ = g2.corrupt(x[None], c[None], (-1,), torch.full((1,), r, device=dev), start=0, steps=1); f = g3.fvec(s.ae, y[0], k[0])
            for n, net in s.nets.items():
                acc[n] = acc[n] + net(f[ix])[:, -1] / 3
        out = {f"s{n}": v.cpu().numpy() for n, v in acc.items()}; out["ENS"] = np.mean(list(out.values()), 0); out["AE"] = (1 - g.iou(torch.sigmoid(s.ae.dec(s.ae.enc(x)[0])), x)).cpu().numpy(); return out


if __name__ == "__main__":
    if sys.argv[1] == "ae":
        torch.manual_seed(0); np.random.seed(0); ae_train()
    else:
        for k in sys.argv[2:]:
            train(int(k))
