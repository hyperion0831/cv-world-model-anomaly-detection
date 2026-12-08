"""mask_gru2.py (2026-12-06): second version of ood/mask_gru.py (same masks, same crops, same VAE; see there). What was wrong with the first:
  - CLF saw resampling artefacts: corrupted crops were warped once more than real ones -> here real and corrupted windows go through the SAME single warp + binarisation.
  - z was divided by its per-dimension std, which turned the VAE's unused dimensions into unit noise -> raw z.
  predN / predA   GRU -> Gaussian over the step vector 4 steps ahead (open loop); N masks only, A + gripper positions.  score = log mean squared z-score (surprise)
  clfN / clfA     GRU -> logit 'this sequence is corrupted'; N masks only, A + gripper positions (no rotation augmentation; also negatives whose grippers come from another window)
iws python: ood/mask_gru2.py {predN|predA|clfN|clfA|all}"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ood.mask_gru as g
from ood.mask_gru import D, K, ZD, centre, dev, load, recentre, warp, windows
FD = ZD + 2; H = 192


def get_ae():
    net = g.get_ae(); net.sd = torch.ones(ZD, device=dev); return net


def fvec(ae, x, c): return g.feat(g.encode(ae, x), c, ae.sd)


class Pred(nn.Module):
    def __init__(s, act):
        super().__init__(); s.act = act; s.inp = nn.Linear(2 * FD + 8 * act, H); s.g = nn.GRUCell(H, H); s.o = nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, 2 * FD)); nn.init.zeros_(s.o[-1].weight); nn.init.zeros_(s.o[-1].bias)

    def step(s, f, d, a, h):                          # f_t, f_t - f_t-1, (a_t, a_t+1) -> mean of f_t+1, log variance, h
        h = s.g(F.silu(s.inp(torch.cat([f, 4 * d] + ([a] if s.act else []), -1))), h); m, v = s.o(h).chunk(2, -1); return f + m, v.clamp(-7, 4), h


class Clf(nn.Module):
    def __init__(s, act): super().__init__(); s.act = act; s.i = nn.Linear(2 * FD + 4 * act, 128); s.g = nn.GRU(128, 128, batch_first=True); s.o = nn.Linear(128, 1)
    def forward(s, f, a=None):
        d = torch.cat([torch.zeros_like(f[:, :1]), f[:, 1:] - f[:, :-1]], 1); return s.o(s.g(F.silu(s.i(torch.cat([f, 3 * d] + ([a] if s.act else []), -1))))[0])[..., 0]


def rollout(net, f, A, t0):
    """teacher-forced to every t in t0, then K open-loop steps: f (B,L,FD), A (B,L,4) -> lists (mean, logvar) of (B*len(t0), FD) for +1..+K"""
    B, L = f.shape[:2]; h = torch.zeros(B, H, device=dev); Hs = []; d = torch.cat([0 * f[:, :1], f[:, 1:] - f[:, :-1]], 1); pair = torch.cat([A, torch.cat([A[:, 1:], A[:, -1:]], 1)], -1)
    for t in range(int(t0.max()) + 1):
        Hs.append(h); _, _, h = net.step(f[:, t], d[:, t], pair[:, t], h)
    h = torch.stack(Hs, 1)[:, t0].flatten(0, 1); p, q = f[:, t0].flatten(0, 1), d[:, t0].flatten(0, 1); out = []
    for k in range(K):
        m, v, h = net.step(p, q, pair[:, (t0 + k).clamp(max=L - 1)].flatten(0, 1), h); out.append((m, v)); q = m - p; p = m
    return out


def pred_train(act, steps=10000):
    X, C, A, st, ends, tr, cal, val, _ = load(); ae = get_ae(); Z = fvec(ae, X, C); net = Pred(act).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); L = 28; t0 = torch.arange(4, L - K, device=dev); nm = f"pred{'A' if act else 'N'}"
    for i in range(steps):
        ix = windows(st, ends, tr, 96, L); l = 0
        for k, (m, v) in enumerate(rollout(net, Z[ix], A[ix], t0)):
            e = Z[ix[:, t0 + k + 1].flatten()] - m; l = l + (3 * torch.log1p(e ** 2 / v.exp() / 5) + .5 * v).mean()        # Student-t, 5 dof
        opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2500 == 0 or i == steps - 1:
            with torch.no_grad():
                np.random.seed(0); ix = windows(st, ends, val, 64, L); r = []
                for k, (m, v) in enumerate(rollout(net, Z[ix], A[ix], t0)):
                    j = ix[:, t0 + k + 1].flatten(); r.append((round(float(g.piou(ae, m, X[j], C[j]).mean()), 3), round(float(((Z[j] - m) ** 2).mean() / ((Z[j] - Z[ix[:, t0].flatten()]) ** 2).mean()), 3)))
                print(nm, i, f"loss {l:.3f} val (IoU, squared error / persistence) at +1..+{K}", r, flush=True); np.random.seed(i + 1)
    torch.save(net.state_dict(), D / f"{nm}2.pt")


def corrupt(w, C, kinds, rot, other=None, start=None, steps=None, slow=False):
    """one warp for everything. w (B,L,64,64) 0..1, C (B,L,2), rot (B,) whole-window rotation about the image centre. kind -1 = untouched (a real window).
    0 turn 70-180 deg, 1 the same through blob frames, 2 an arm cut off, 3 stretch / shrink, 4 slide 8-25 px, 5 continue as ANOTHER real window `other` placed where the T was."""
    B, L = w.shape[:2]; dv = w.device; s = torch.randint(4, L - 3, (B,), device=dv) if start is None else torch.full((B,), start, device=dv); kind = torch.tensor(kinds, device=dv)[torch.arange(B, device=dv) % len(kinds)]
    m = torch.randint(1, 5, (B,), device=dv); m = torch.where((kind == 2) | (kind == 3) | slow, torch.randint(1, 17, (B,), device=dv), m) if steps is None else torch.full((B,), steps, device=dv)
    t = torch.arange(L, device=dv)[None]; al = ((t - s[:, None] + 1).float() / m[:, None]).clamp(0, 1); ex = lambda v: v[:, None].expand(B, L).flatten(); r = lambda lo, hi: ex(lo + (hi - lo) * torch.rand(B, device=dv)); sg = ex(torch.randint(0, 2, (B,), device=dv) * 2. - 1); a, kk = al.flatten(), ex(kind); c = C.flatten(0, 1).clone(); x = w.flatten(0, 1)
    if other is not None:
        x = torch.where(((kk == 5) & (a > 0))[:, None, None], other.flatten(0, 1), x); hold = c.view(B, L, 2)[torch.arange(B, device=dv), (s - 1)][:, None].expand(B, L, 2).flatten(0, 1); c = torch.where(((kk == 5) & (a > 0))[:, None], hold + torch.randn_like(hold) * .3, c)
    cx, cy = centre(x); one = torch.ones_like(a); R = ex(rot); phi = sg * r(1.22, 3.14) * ((kk == 0) | (kk == 1)); f = torch.where(sg > 0, r(1.2, 1.6), r(.5, .8)); e = torch.where(kk == 3, 1 + a * (f - 1), one); ey = torch.where(ex(torch.rand(B, device=dv)) > .5, e, one); th = r(0, 6.283)
    y = warp(x, R + a * phi, e, ey, cx, cy); full = warp(x, R + phi, e, ey, cx, cy); base = warp(x, R, e, ey, cx, cy); bl = (1 - a)[:, None, None] * g.blur(base) + a[:, None, None] * g.blur(full); y = torch.where(((kk == 1) & (a > .02) & (a < .98))[:, None, None], bl + .08, y)
    u = torch.arange(64, device=dv) + .5; pr = (u[None, None] - cx[:, None, None]) * torch.cos(th)[:, None, None] + (u[None, :, None] - cy[:, None, None]) * torch.sin(th)[:, None, None]; y = torch.where((kk == 2)[:, None, None] & (pr > (24 - a * r(13, 21))[:, None, None]), 0 * y, y)
    y = (y > .5).float(); c = c + (torch.stack([torch.cos(th), torch.sin(th)], -1) * (a * r(8, 25))[:, None]) * (kk == 4)[:, None]; d = c - 64; c = 64 + torch.stack([torch.cos(R) * d[:, 0] - torch.sin(R) * d[:, 1], torch.sin(R) * d[:, 0] + torch.cos(R) * d[:, 1]], -1)
    y, c = recentre(y, c); return y.view_as(w), c.view_as(C), (t >= s[:, None]).float() * (kind >= 0)[:, None]


def clf_train(act, steps=10000):
    X, C, A, st, ends, tr, cal, val, _ = load(); ae = get_ae(); net = Clf(act).to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); L, B = 24, 120; nm = f"clf{'A' if act else 'N'}"; KN = (-1, 0, -1, 1, -1, 2, -1, 3, -1, 4, -1, 5)

    def batch(eps):
        ix = windows(st, ends, eps, B, L); io = windows(st, ends, eps, B, L); rot = torch.rand(B, device=dev) * 6.283 if not act else .03 + .06 * torch.rand(B, device=dev)      # A: a tiny turn, so every crop is resampled once
        y, c, lab = corrupt(X[ix].float() / 255, C[ix], KN, rot, other=X[io].float() / 255, slow=act); a = A[ix]
        if act:                                       # every 6th window: untouched masks, the grippers of another window -> wrong where the T moves
            q = torch.arange(B, device=dev) % 12 == 2; a = torch.where(q[:, None, None], A[io], a); mv = (c[:, -1] - c[:, 0]).norm(dim=-1) > 4; lab = torch.where((q & mv)[:, None], torch.ones_like(lab), lab); w = torch.where((q & ~mv)[:, None], 0 * lab, 1 + 0 * lab)
        else:
            w = torch.ones_like(lab)
        return fvec(ae, (y * 255).flatten(0, 1), c.flatten(0, 1)).view(B, L, FD), a, lab, w
    for i in range(steps):
        f, a, y, w = batch(tr); f = f + .05 * torch.randn_like(f); o = net(f, a); l = (F.binary_cross_entropy_with_logits(o, y, reduction="none") * w)[:, 3:].mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2500 == 0 or i == steps - 1:
            with torch.no_grad():
                f, a, y, w = batch(val); o = net(f, a); kd = torch.tensor(KN, device=dev)[torch.arange(B, device=dev) % 12]; e = lambda q: round(float((o[kd == q][:, -1] > 0).float().mean()), 2); print(nm, i, f"loss {l:.3f} last step called corrupted: real {e(-1)}", {q: e(q) for q in range(6)}, flush=True)
    torch.save(net.state_dict(), D / f"{nm}2.pt")


_N = {}


@torch.no_grad()
def score(x, c, a=None):
    if not _N:
        _N["ae"] = get_ae()
        for n, m in (("predN", Pred(False)), ("predA", Pred(True)), ("clfN", Clf(False)), ("clfA", Clf(True))):
            if (D / f"{n}2.pt").exists():
                m.load_state_dict(torch.load(D / f"{n}2.pt", weights_only=True)); _N[n] = m.to(dev).eval()
    ae = _N["ae"]; x, c = torch.as_tensor(x).to(dev), torch.as_tensor(c).float().to(dev); Z = fvec(ae, x, c); T = len(x); out = {"AE": 1 - g.iou(torch.sigmoid(ae.dec(Z[:, :ZD])), x.float() / 255)}; a = None if a is None else torch.as_tensor(a).float().to(dev)
    ix = (torch.arange(T, device=dev)[:, None] + torch.arange(-23, 1, device=dev)).clamp(min=0)
    for n in ("clfN", "clfA", "predN", "predA"):
        if n not in _N or (n[-1] == "A" and a is None):
            continue
        if n[:3] == "clf":
            lo = []                                   # through the same single warp as in training (N: three turns, averaged)
            for r in ((.05,) if n[-1] == "A" else (.6, 2.2, 4.)):
                y, k, _ = corrupt(x[None].float() / 255, c[None], (-1,), torch.full((1,), r, device=dev), start=0, steps=1); f = fvec(ae, y[0] * 255, k[0]); lo.append(_N[n](f[ix], None if a is None else a[ix])[:, -1])
            out[n] = torch.stack(lo).mean(0)
        else:
            s = torch.full((T,), -9., device=dev)
            if T > K + 5:
                t0 = torch.arange(4, T - K, device=dev); m, v = rollout(_N[n], Z[None], (a if a is not None else torch.zeros(T, 4, device=dev))[None], t0)[-1]; s[t0 + K] = torch.log(((Z[t0 + K] - m) ** 2 / v.exp()).mean(-1))
            out[n] = s
    return {k: v.cpu().numpy() for k, v in out.items()}


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0); w = sys.argv[1]
    for n, f in (("predN", lambda: pred_train(False)), ("predA", lambda: pred_train(True)), ("clfN", lambda: clf_train(False)), ("clfA", lambda: clf_train(True))):
        if w in (n, "all"): f()
