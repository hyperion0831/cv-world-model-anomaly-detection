"""mask_gru3.py (2026-12-06): third version. Seen in v2: a squeeze is a CONTINUOUS non-rigid morph (the stem slides along the bar, T -> K -> Gamma -> T with another arm as the stem), so
consecutive masks look normal; and the VAE pulls a K back to the nearest T, so a GRU that sees only z is blind to it. Here the GRU also sees the VAE's reconstruction error and the area.
Per step: [z 16, centre 2, reconstruction error, area] -> GRU -> logit 'corrupted by now'. Same warp + binarisation for every window (see mask_gru2).
  M   real windows vs made-up corruptions (mask_gru2 kinds + articulated-T morphs; rendered RIGID Ts are in the 'fine' class, so rendering itself is no cue). No dream data.
  S   real windows + labelled dream episodes of the OLD task (up5 no-EBM; jump rule / <60 steps = bad). No made-up corruption. Test = the NEW task (up11 increments).
  MS  both.
iws python: ood/mask_gru3.py M S MS"""
import json, sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); sys.path.insert(0, "/mnt/slow/iws_data/outputs/10-16/jump_rate/code")
import ood.mask_gru as g, ood.mask_gru2 as g2
from ood.mask_gru import D, ZD, dev, load, recentre, windows
FD = ZD + 4; JR = Path("/mnt/slow/iws_data/outputs/10-16/jump_rate"); OLD = REPO / "outputs/diagnostics/ood_real_20261206"


@torch.no_grad()
def fvec(ae, x, c):                                   # x (N,64,64) 0..1
    out = []
    for b in range(0, len(x), 4096):
        y = x[b:b + 4096]; z = ae.enc(y)[0]; e = 1 - g.iou(torch.sigmoid(ae.dec(z)), y); out.append(torch.cat([z, (c[b:b + 4096] - 64) / 8, e[:, None] * 15, (y.sum((1, 2))[:, None] / 460 - 1) * 5], -1))
    return torch.cat(out)


class Clf(nn.Module):
    def __init__(s): super().__init__(); s.i = nn.Linear(2 * FD, 128); s.g = nn.GRU(128, 128, batch_first=True); s.o = nn.Linear(128, 1)
    def forward(s, f):
        d = torch.cat([torch.zeros_like(f[:, :1]), f[:, 1:] - f[:, :-1]], 1); return s.o(s.g(F.silu(s.i(torch.cat([f, 2 * d], -1))))[0])[..., 0]


def render(psi, al, side, dl):
    """articulated T, (N,64,64): psi (N,) stem direction (rad), al (N,) 0 = T .. 1 = T whose stem is the former short arm `side` (+-1), dl (N,) the extra turn (rad)"""
    q = np.pi / 2; n = len(psi); A = torch.stack([psi, psi + side * q, psi - side * q], -1); Bq = torch.stack([psi + side * dl, psi + side * (q + dl), psi - side * (q - dl) - side * q], -1)
    B = torch.stack([Bq[:, 0], Bq[:, 1], psi + side * (np.pi + dl) - side * 2 * np.pi], -1); ang = A + al[:, None] * (B - A); LA = torch.tensor([26.4, 15.2, 15.2], device=dev); LB = torch.tensor([15.2, 26.4, 15.2], device=dev); ln = LA + al[:, None] * (LB - LA)
    u = torch.arange(64, device=dev) + .5 - 32; yy, xx = torch.meshgrid(u, u, indexing="ij"); m = torch.zeros(n, 64, 64, device=dev, dtype=torch.bool)
    for i in range(3):
        ux, uy = torch.cos(ang[:, i])[:, None, None], torch.sin(ang[:, i])[:, None, None]; p, o = xx * ux + yy * uy, -xx * uy + yy * ux; m |= (p > -4) & (p < ln[:, i][:, None, None]) & (o.abs() < 4.05)
    x = F.avg_pool2d(m.float()[:, None], 3, 1, 1)[:, 0]; nz = F.avg_pool2d(torch.randn(n, 1, 64, 64, device=dev), 5, 1, 2)[:, 0]; return (x + nz * .35 > .5).float()          # ragged edge, like a SAM3 mask


def synth(X, C, psi, good, st, ends, eps, B, L):
    """half real (untouched / mask_gru2 corruptions), half rendered (rigid / morph) -> x (B,L,64,64), c, label"""
    b = B // 2; ix, io = windows(st, ends, eps, b, L), windows(st, ends, eps, b, L); rot = torch.rand(b, device=dev) * 6.283; y, c, lab = g2.corrupt(X[ix].float() / 255, C[ix], (-1, -1, -1, 0, -1, 1, -1, 2, -1, 3, -1, 5), rot, other=X[io].float() / 255)
    w = windows(st, ends, eps, 3 * b, L); ok = good[w].all(1); w = torch.cat([w[ok], w[~ok]])[:b]; p = psi[w] + torch.rand(b, device=dev)[:, None] * 6.283; s = torch.randint(3, L - 3, (b,), device=dev); m = torch.randint(3, 13, (b,), device=dev); t = torch.arange(L, device=dev)[None]; bad = (torch.arange(b, device=dev) % 2 == 0)
    al = ((t - s[:, None] + 1).float() / m[:, None]).clamp(0, 1) * bad[:, None]; ex = lambda v: v[:, None].expand(b, L).flatten(); side = ex(torch.randint(0, 2, (b,), device=dev) * 2. - 1); dl = ex(.15 + .75 * torch.rand(b, device=dev)); r = render(p.flatten(), al.flatten(), side, dl); r, k = recentre(r, C[w].flatten(0, 1) * 0); k = C[w]
    return torch.cat([y, r.view(b, L, 64, 64)]), torch.cat([c, k]), torch.cat([lab, (al >= .25).float()])


def up5():
    """[(crops uint8, centres, per-step label 0/1/-1)] of the up5 no-EBM dream wins"""
    import ood.mask_eval as ev
    z = np.load(OLD / "feat.npz"); out = []
    for k, n in enumerate(z["name"]):
        if n == "real":
            continue
        tag, i = n.split("|"); d = JR / ("roll_noebm" if "42000" in tag else "roll_all"); rec = {e["entry"]: e["record"] for e in json.loads((d / f"{tag}.json").read_text())["entries"]}[int(i)]
        if not rec["success"]:
            continue
        h = rec["hit_at"]; x, c = g.small(z["masks"][z["eid"] == k]); x, c = x[:h + 1], c[:h + 1]; j = ev.jump(x) >= 90; lab = np.zeros(len(x))
        if j.any():
            t = int(np.argmax(j)); lab[max(0, t - 6):t] = -1; lab[t:] = 1
        elif h < 60:
            continue
        if len(x) >= 24:
            out.append((x, c, lab))
    return out


def train(nm, steps=8000):
    X, C, A, st, ends, tr, cal, val, _ = load(); ae = g.get_ae(); net = Clf().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); L = 24
    f = np.load(JR / "audit/real_tshape.npz")["fit"]; N = len(X); phi = np.full(N, 0.); gd = np.zeros(N, bool); phi[:len(f)] = np.radians(np.nan_to_num(f[:, 1])); gd[:len(f)] = np.nan_to_num(f[:, 0]) > .78; psi = torch.from_numpy(phi + np.pi / 2).float().to(dev); psi = psi + .02 * torch.randn_like(psi); good = torch.from_numpy(gd).to(dev); tr = tr[tr < 463]
    dr = up5() if "S" in nm else []; pos = [d for d in dr if (d[2] == 1).any()]; neg = [d for d in dr if not (d[2] == 1).any()]; print(nm, "dream train episodes: bad", len(pos), "fine", len(neg), flush=True)

    def dream(b):
        xs, cs, ls = [], [], []
        for i in range(b):
            x, c, l = (pos if i % 2 == 0 else neg)[np.random.randint(len(pos if i % 2 == 0 else neg))]; s = np.random.randint(0, len(x) - L + 1)
            if i % 2 == 0:
                t = int(np.argmax(l == 1)); s = int(np.clip(np.random.randint(t - 18, t - 2), 0, len(x) - L))
            xs.append(x[s:s + L]); cs.append(c[s:s + L]); ls.append(l[s:s + L])
        x, c, l = torch.from_numpy(np.stack(xs)).to(dev).float() / 255, torch.from_numpy(np.stack(cs)).to(dev), torch.from_numpy(np.stack(ls)).float().to(dev); y, k, _ = g2.corrupt(x, c, (-1,), torch.rand(b, device=dev) * 6.283); return y, k, l

    for i in range(steps):
        parts = []
        if "M" in nm:
            parts.append(synth(X, C, psi, good, st, ends, tr, 96, L))
        else:
            ix = windows(st, ends, tr, 64, L); y, c, l = g2.corrupt(X[ix].float() / 255, C[ix], (-1,), torch.rand(64, device=dev) * 6.283); parts.append((y, c, l))
        if "S" in nm:
            parts.append(dream(48))
        x, c, y = (torch.cat(v) for v in zip(*parts)); f = fvec(ae, x.flatten(0, 1), c.flatten(0, 1)).view(len(x), L, FD); f = f + .05 * torch.randn_like(f); o = net(f); l = (F.binary_cross_entropy_with_logits(o, y.clamp(min=0), reduction="none") * (y >= 0))[:, 3:].mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2000 == 0 or i == steps - 1:
            print(nm, i, f"loss {l:.3f}  fine {(o[y == 0] > 0).float().mean():.3f} bad {(o[y == 1] > 0).float().mean():.3f}", flush=True)
    torch.save(net.state_dict(), D / f"clf{nm}3.pt")


_N = {}


@torch.no_grad()
def score(x, c):
    if not _N:
        _N["ae"] = g.get_ae()
        for n in ("M", "S", "MS"):
            if (D / f"clf{n}3.pt").exists():
                m = Clf().to(dev); m.load_state_dict(torch.load(D / f"clf{n}3.pt", weights_only=True)); _N[n] = m.eval()
    x, c = torch.as_tensor(x).to(dev).float() / 255, torch.as_tensor(c).float().to(dev); T = len(x); ix = (torch.arange(T, device=dev)[:, None] + torch.arange(-23, 1, device=dev)).clamp(min=0); acc = {n: 0 for n in _N if n != "ae"}
    for r in (.6, 2.2, 4.):
        y, k, _ = g2.corrupt(x[None], c[None], (-1,), torch.full((1,), r, device=dev), start=0, steps=1); f = fvec(_N["ae"], y[0], k[0])
        for n in acc:
            acc[n] = acc[n] + _N[n](f[ix])[:, -1] / 3
    return {f"GRU-{n}": v.cpu().numpy() for n, v in acc.items()}


if __name__ == "__main__":
    torch.manual_seed(0); np.random.seed(0)
    if sys.argv[1] == "show":
        import cv2
        a = torch.linspace(0, 1, 12, device=dev); o = torch.ones(12, device=dev); cv2.imwrite(str(D / "morph.png"), np.concatenate([np.concatenate(list((recentre(render(o * p, a, o * s, o * .5), torch.zeros(12, 2, device=dev))[0] * 255).byte().cpu().numpy()), 1) for p, s in ((-.9, 1), (-.9, -1), (2., 1))], 0))
    else:
        for n in sys.argv[1:]:
            train(n)
