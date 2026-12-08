"""mask_gru.py (2026-12-06): exploration of the user's idea -- SAM3 0/1 T mask per step -> latent -> GRU -> is the change plausible? Trained on REAL robot masks only
(data/v2 train, 10 Hz); nothing from the world model is used for training or thresholds. No RL.  Run with the iws python:  ood/mask_gru.py {ae|pred|predact|clf|all}
  (every mask: a 64 px full-resolution crop centred on the T + the centre itself, so nothing is resampled)
  ae       conv VAE on the crop (z 16).                          score AE      = 1 - IoU(mask, reconstruction): "could a real T mask look like this?"
  pred     GRU on z, predicts z 4 steps ahead (open loop).       score PRED    = 1 - IoU(mask, decoded prediction): "did it move as real Ts move?"
  predact  the same plus the gripper positions (4-d, raw m).     score PREDACT = ... "given what the grippers did"
  clf      GRU on z, real windows vs corrupted real windows.     score CLF     = probability of 'corrupted' (made-up corruptions: see corrupt())"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
REPO = Path(__file__).resolve().parents[1]; D = REPO / "outputs/diagnostics/ood_mask_gru_20261206"; dev = "cuda"; ZD, K = 16, 4


def small(M):                                         # packbits (N,128,16) -> crops (N,64,64) uint8 0/255 centred on the mask, centres (N,2) px
    out, cen = np.zeros((len(M), 64, 64), np.uint8), np.full((len(M), 2), 64., np.float32); g = np.arange(128)
    for b in range(0, len(M), 4096):
        x = np.unpackbits(M[b:b + 4096], axis=-1)[..., :128]; a = x.sum((1, 2)); ok = a > 30; c = np.stack([(x.sum(1) * g).sum(1), (x.sum(2) * g).sum(1)], -1) / np.maximum(a, 1)[:, None]
        p = np.pad(x, ((0, 0), (32, 32), (32, 32)))
        for i in np.where(ok)[0]:
            cx, cy = np.round(c[i]).astype(int); out[b + i] = p[i, cy:cy + 64, cx:cx + 64] * 255; cen[b + i] = c[i]
    return out, cen


def feat(z, c, sd): return torch.cat([z / sd, (c - 64) / 8], -1)      # the GRU's per-step vector: latent + centre (1 unit = 8 px)
def shift(x, d):                                      # x (N,64,64) moved by d (N,2) px
    th = torch.zeros(len(x), 2, 3, device=x.device); th[:, 0, 0] = th[:, 1, 1] = 1; th[:, :, 2] = -d / 32; return F.grid_sample(x[:, None], F.affine_grid(th, (len(x), 1, 64, 64), align_corners=False), align_corners=False)[:, 0]
def recentre(x, c):                                   # crops whose content changed -> centred again (whole-pixel shift, no resampling), centres moved along
    cx, cy = centre(x); d = torch.stack([cx, cy], -1) - 32; r = torch.where((x.flatten(-2).sum(-1) > 30)[:, None], d, 0 * d); return shift(x, -r.round()), c + r


class AE(nn.Module):
    def __init__(s):
        super().__init__(); c = [1, 32, 64, 128, 128]
        s.e = nn.Sequential(*[m for i in range(4) for m in (nn.Conv2d(c[i], c[i + 1], 4, 2, 1), nn.GroupNorm(8, c[i + 1]), nn.SiLU())], nn.Flatten(), nn.Linear(128 * 16, 2 * ZD))
        s.d0 = nn.Linear(ZD, 128 * 16)
        s.d = nn.Sequential(*[m for i in (4, 3, 2) for m in (nn.ConvTranspose2d(c[i], c[i - 1], 4, 2, 1), nn.GroupNorm(8, c[i - 1]), nn.SiLU())], nn.ConvTranspose2d(32, 1, 4, 2, 1))

    def enc(s, x): return s.e(x[:, None]).chunk(2, -1)
    def dec(s, z): return s.d(s.d0(z).view(-1, 128, 4, 4))[:, 0]


class Pred(nn.Module):
    def __init__(s, act):
        super().__init__(); s.act = act; s.inp = nn.Linear(ZD + 2 + (8 if act else 0), 192); s.g = nn.GRUCell(192, 192); s.o = nn.Sequential(nn.Linear(192, 192), nn.SiLU(), nn.Linear(192, ZD + 2))

    def step(s, z, a, h):                             # z_t, (a_t, a_t+1), h -> z_t+1 predicted, h
        h = s.g(F.silu(s.inp(torch.cat([z, a], -1) if s.act else z)), h); return z + s.o(h), h


class Clf(nn.Module):
    def __init__(s): super().__init__(); s.g = nn.GRU(2 * ZD + 4, 128, batch_first=True); s.o = nn.Linear(128, 1)
    def forward(s, z):
        dz = torch.cat([torch.zeros_like(z[:, :1]), z[:, 1:] - z[:, :-1]], 1); return s.o(s.g(torch.cat([z, 3 * dz], -1))[0])[..., 0]


def iou(p, x): return (torch.minimum(p, x).flatten(-2).sum(-1) + 1) / (torch.maximum(p, x).flatten(-2).sum(-1) + 1)


def warp(x, rot, sx, sy, cx, cy):                     # x (B,64,64) 0..1 ; rotate (rad) / scale about (cx, cy) in px
    c, s = torch.cos(rot), torch.sin(rot); g = (torch.arange(64, device=x.device) + .5) / 32 - 1; yy, xx = torch.meshgrid(g, g, indexing="ij")
    X, Y = xx[None] - (cx / 32 - 1)[:, None, None], yy[None] - (cy / 32 - 1)[:, None, None]; v = lambda t: t[:, None, None]
    gx = (v(c) * X + v(s) * Y) / v(sx) + v(cx / 32 - 1); gy = (-v(s) * X + v(c) * Y) / v(sy) + v(cy / 32 - 1)
    return F.grid_sample(x[:, None], torch.stack([gx, gy], -1), align_corners=False)[:, 0]


def centre(x):
    g = torch.arange(64, device=x.device) + .5; a = x.flatten(-2).sum(-1).clamp(min=1e-3); return (x.sum(-2) * g).sum(-1) / a, (x.sum(-1) * g).sum(-1) / a


def blur(x): return F.avg_pool2d(F.avg_pool2d(x[:, None], 7, 1, 3), 7, 1, 3)[:, 0]


def corrupt(w, C, kinds=(0, 1, 2, 3, 4), start=None, steps=None):
    """w (B,L,64,64) real crops, C (B,L,2) their centres -> corrupted copies + per-step labels (1 from the first changed step). kinds: 0 rotate fast, 1 morph to a rotated T (blur blend, like the
    world model's X / K blobs), 2 cut an arm off (L / bar), 3 stretch or shrink, 4 jump sideways. The change takes m = 1..10 steps."""
    B, L = w.shape[:2]; dv = w.device; s = torch.randint(4, L - 3, (B,), device=dv); m = torch.randint(1, 11, (B,), device=dv); s = s if start is None else 0 * s + start; m = m if steps is None else 0 * m + steps; t = torch.arange(L, device=dv)[None]
    al = ((t - s[:, None] + 1).float() / m[:, None]).clamp(0, 1); kind = torch.tensor(kinds, device=dv)[torch.randint(len(kinds), (B,), device=dv)]; x = w.flatten(0, 1); A = al.flatten(); kk = kind[:, None].expand(B, L).flatten()
    cx, cy = centre(x); one = torch.ones_like(A); r = lambda lo, hi: (lo + (hi - lo) * torch.rand(B, device=dv))[:, None].expand(B, L).flatten(); sg = (torch.randint(0, 2, (B,), device=dv) * 2 - 1)[:, None].expand(B, L).flatten()
    phi = sg * r(1.2, 3.14); y0 = warp(x, A * phi, one, one, cx, cy); full = warp(x, phi, one, one, cx, cy); bl = (1 - A)[:, None, None] * blur(x) + A[:, None, None] * blur(full); y1 = ((bl - .42) * 8 + .5).clamp(0, 1); y1 = torch.where((A > .98)[:, None, None], full, torch.where((A < .02)[:, None, None], x, y1))
    th = r(0, 6.28); g = torch.arange(64, device=dv) + .5; pr = (g[None, None] - cx[:, None, None]) * torch.cos(th)[:, None, None] + (g[None, :, None] - cy[:, None, None]) * torch.sin(th)[:, None, None]
    y2 = x * torch.sigmoid((24 - A * r(13, 21))[:, None, None].sub(pr) * 2); f = torch.where(sg > 0, r(1.25, 1.7), r(.45, .78)); e = 1 + A * (f - 1); y3 = warp(x, 0 * A, e, torch.where(r(0, 1) > .5, e, one), cx, cy)
    c = C.flatten(0, 1); J = torch.stack([torch.cos(th), torch.sin(th)], -1) * (A * r(8, 25))[:, None]; c = torch.where((kk == 4)[:, None], c + J, c)
    y = x
    for k, v in enumerate((y0, y1, y2, y3)):
        y = torch.where((kk == k)[:, None, None], v, y)
    y, c = recentre(y, c); return y.view_as(w), c.view_as(C), (t >= s[:, None]).float()


def load():
    z = np.load(D / "real_meta.npz"); M = np.load(D / "real_masks.npz")["M"]; f = D / "real_small.npz"
    if not f.exists():
        x, c = small(M); np.savez(f, x=x, c=c)
    q = np.load(f); X, C = torch.from_numpy(q["x"]).to(dev), torch.from_numpy(q["c"]).to(dev); ends = z["ends"]; st = np.r_[0, ends[:-1]]; n = int(z["n_train_ep"]); a = z["action"]; mu, sd = a[:ends[n - 1]].mean(0), a[:ends[n - 1]].std(0)
    cal = np.arange(0, n, 10); tr = np.setdiff1d(np.arange(n), cal); val = np.arange(n, len(ends)); return X, C, torch.from_numpy((a - mu) / sd).float().to(dev), st, ends, tr, cal, val, (mu, sd)


def windows(st, ends, eps, B, L):
    e = np.random.choice(eps, B); s = np.array([np.random.randint(st[k], ends[k] - L) for k in e]); return torch.from_numpy(s[:, None] + np.arange(L)).to(dev)


def ae_train(steps=12000):
    X, C, A, st, ends, tr, cal, val, _ = load(); net = AE().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); idx = torch.from_numpy(np.concatenate([np.arange(st[k], ends[k]) for k in tr])).to(dev)
    for i in range(steps):
        x = X[idx[torch.randint(len(idx), (256,), device=dev)]].float() / 255
        if i % 2:                                     # half of the batches: random whole-frame rotation + shift
            x = warp(x, torch.rand(256, device=dev) * 6.28, torch.ones(256, device=dev), torch.ones(256, device=dev), *centre(x))
        mu, lv = net.enc(x); z = mu + torch.randn_like(mu) * (.5 * lv).exp(); l = F.binary_cross_entropy_with_logits(net.dec(z), x, reduction="none").sum((1, 2)).mean(); kl = -.5 * (1 + lv - mu ** 2 - lv.exp()).sum(-1).mean()
        opt.zero_grad(); (l + kl).backward(); opt.step(); sch.step()
        if i % 2000 == 0 or i == steps - 1:
            with torch.no_grad():
                v = torch.cat([X[st[k]:ends[k]] for k in val[:20]]).float() / 255; print("ae", i, f"bce {l:.1f} kl {kl:.1f} val IoU {iou(torch.sigmoid(net.dec(net.enc(v)[0])), v).mean():.3f}", flush=True)
    sd = encode(net, X[idx]).std(0); torch.save(dict(net=net.state_dict(), sd=sd), D / "ae.pt")


@torch.no_grad()
def encode(net, x): return torch.cat([net.enc(x[b:b + 4096].float() / 255)[0] for b in range(0, len(x), 4096)])


def get_ae():
    k = torch.load(D / "ae.pt", weights_only=True); net = AE().to(dev); net.load_state_dict(k["net"]); net.sd = k["sd"]; net.eval(); [p.requires_grad_(False) for p in net.parameters()]; return net


def piou(ae, p, x, c):                                # IoU in the image of a predicted step vector p with the observed crop x at centre c
    return iou(shift(torch.sigmoid(ae.dec(p[:, :ZD] * ae.sd)), p[:, ZD:] * 8 + 64 - c), x.float() / 255)


def pred_train(act, steps=8000):
    X, C, A, st, ends, tr, cal, val, _ = load(); ae = get_ae(); Z = feat(encode(ae, X), C, ae.sd); net = Pred(act).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-4); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); L = 28

    def roll(ix):                                     # open-loop K steps from every t of the windows ix (B,L) -> list of K predictions (B, L-K-4, ZD), targets
        z, a = Z[ix], A[ix]; B = len(ix); h = torch.zeros(B, 192, device=dev); H = []
        for t in range(L - K):
            H.append(h); _, h = net.step(z[:, t], torch.cat([a[:, t], a[:, t + 1]], -1), h)
        t0 = torch.arange(4, L - K, device=dev); h = torch.stack(H[4:], 1).flatten(0, 1); p = z[:, t0].flatten(0, 1); out = []
        for k in range(K):
            p, h = net.step(p, torch.cat([a[:, t0 + k], a[:, t0 + k + 1]], -1).flatten(0, 1), h); out.append((p, ix[:, t0 + k + 1].flatten()))
        return out
    for i in range(steps):
        l = 0
        for k, (p, j) in enumerate(roll(windows(st, ends, tr, 64, L))):
            l = l + ((p - Z[j]) ** 2).mean()
            if k == K - 1:
                q = torch.randint(len(j), (256,), device=dev); l = l + F.binary_cross_entropy_with_logits(ae.dec(p[q][:, :ZD] * ae.sd), X[j[q]].float() / 255, reduction="none").sum((1, 2)).mean() / 50
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2000 == 0 or i == steps - 1:
            with torch.no_grad():
                np.random.seed(0); out = roll(windows(st, ends, val, 64, L)); print("pred", act, i, f"loss {l:.3f} val IoU at +1..+{K}", [round(float(piou(ae, p, X[j], C[j]).mean()), 3) for p, j in out], flush=True); np.random.seed(i + 1)
    torch.save(net.state_dict(), D / f"pred{'act' if act else ''}.pt")


def clf_train(steps=8000, kinds=(0, 1, 2, 3, 4), name="clf"):
    X, C, A, st, ends, tr, cal, val, _ = load(); ae = get_ae(); net = Clf().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); L = 24; B = 64

    def batch(eps):
        ix = windows(st, ends, eps, B, L); w, c = X[ix].float() / 255, C[ix]; one = torch.ones(B * L, device=dev); r = ((torch.rand(B, device=dev) * 6.28) * (torch.rand(B, device=dev) < .5))[:, None].expand(B, L).flatten(); m = torch.full((B * L,), 32., device=dev)
        w = warp(w.flatten(0, 1), r, one, one, m, m).view(B, L, 64, 64); d = (c - 64).flatten(0, 1); c = (64 + torch.stack([torch.cos(r) * d[:, 0] - torch.sin(r) * d[:, 1], torch.sin(r) * d[:, 0] + torch.cos(r) * d[:, 1]], -1)).view(B, L, 2)   # crop and centre turn together
        k, kc, y = corrupt(w, c, kinds); x = torch.cat([w, k]); return feat(encode(ae, x.flatten(0, 1) * 255), torch.cat([c, kc]).flatten(0, 1), ae.sd).view(2 * B, L, ZD + 2), torch.cat([0 * y, y])
    for i in range(steps):
        z, y = batch(tr); o = net(z); l = F.binary_cross_entropy_with_logits(o, y); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2000 == 0 or i == steps - 1:
            with torch.no_grad():
                z, y = batch(val); o = net(z); print(name, i, f"loss {l:.3f} val: real p>.5 {(o[:B] > 0).float().mean():.4f}, corrupted steps p>.5 {(o[B:][y[B:] > 0] > 0).float().mean():.3f}", flush=True)
    torch.save(net.state_dict(), D / f"{name}.pt")


@torch.no_grad()
def score(x, c, a=None):
    """x (T,64,64) uint8 crops, c (T,2) centres (small()), a (T,4) normalised gripper positions or None -> dict of per-step scores (T,)"""
    global _N
    if "_N" not in globals():
        _N = {"ae": get_ae()}
        for n, m in (("pred", Pred(False)), ("predact", Pred(True)), ("clf", Clf())):
            if (D / f"{n}.pt").exists():
                m.to(dev).load_state_dict(torch.load(D / f"{n}.pt", weights_only=True)); _N[n] = m.eval()
    x, c = torch.as_tensor(x).to(dev), torch.as_tensor(c).to(dev); ae = _N["ae"]; Z = encode(ae, x); f = x.float() / 255; T = len(x); out = {"AE": 1 - iou(torch.sigmoid(ae.dec(Z)), f)}; Z = feat(Z, c, ae.sd)
    if "clf" in _N:                                   # sliding memory: windows of 24 (as trained)
        ix = (torch.arange(T, device=dev)[:, None] + torch.arange(-23, 1, device=dev)).clamp(min=0); out["CLF"] = torch.sigmoid(_N["clf"](Z[ix])[:, -1])
    for n, A in (("pred", torch.zeros(T, 4, device=dev)), ("predact", a)):
        if n not in _N or A is None:
            continue
        net = _N[n]; A = torch.as_tensor(A).float().to(dev); h = torch.zeros(1, 192, device=dev); H = []
        for t in range(T):
            H.append(h); _, h = net.step(Z[t:t + 1], torch.cat([A[t:t + 1], A[min(t + 1, T - 1)][None]], -1), h)
        h, p = torch.cat(H), Z; t = torch.arange(T, device=dev)
        for k in range(K):
            p, h = net.step(p, torch.cat([A[(t + k).clamp(max=T - 1)], A[(t + k + 1).clamp(max=T - 1)]], -1), h)
        s = torch.zeros(T, device=dev); s[K + 4:] = (1 - piou(ae, p, x[(t + K).clamp(max=T - 1)], c[(t + K).clamp(max=T - 1)]))[4:T - K] if T > K + 4 else 0; out[n.upper()] = s
    return {k: v.cpu().numpy() for k, v in out.items()}


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); w = sys.argv[1]
    if w in ("ae", "all"): ae_train()
    if w in ("pred", "all"): pred_train(False)
    if w in ("predact", "all"): pred_train(True)
    if w in ("clf", "all"): clf_train()
