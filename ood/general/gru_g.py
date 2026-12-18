"""gru_g.py SEED... (2026-12-08): mask_gru4.train without everything that knows the object is a T or that uses labelled dreams: no articulated-T morphs, no rendered T, no up5 dream labels.
Fine = real windows + the old demos; bad = the same windows after object-independent corruptions (turn, blob morph, cut, stretch, splice of another window, skew, sideways jump)."""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); O = R / "outputs/diagnostics/ood_general_20261208"
import ood.mask_gru2 as g2, ood.mask_gru3 as g3, ood.mask_gru4 as g4
from ood.mask_gru import dev, windows


def train(seed, steps=10000):
    torch.manual_seed(seed); np.random.seed(seed); X, C, st, ends, tr, cal, val, n = g4.data(); ae = g4.get_ae(); net = g3.Clf().to(dev); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, steps); L = 24
    for i in range(steps):
        w, o, a, b = (windows(st, ends, tr, k, L) for k in (144, 144, 48, 24)); rot = lambda k: torch.rand(k, device=dev) * 6.283
        parts = [g2.corrupt(X[w].float() / 255, C[w], (-1, 0, -1, 1, -1, 2, -1, 3, -1, 5), rot(144), other=X[o].float() / 255), g4.skew_slide(X[a].float() / 255, C[a]), g2.corrupt(X[b].float() / 255, C[b], (2, -1), rot(24))]
        x, c, y = (torch.cat(v) for v in zip(*parts)); v = g3.fvec(ae, x.flatten(0, 1), c.flatten(0, 1)).view(len(x), L, g3.FD); v = v + .05 * torch.randn_like(v); u = net(v); l = F.binary_cross_entropy_with_logits(u, y, reduction="none")[:, 3:].mean(); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1); opt.step(); sch.step()
        if i % 2500 == 0 or i == steps - 1:
            print(f"seed {seed}", i, f"loss {l:.3f} fine {(u[y == 0] > 0).float().mean():.3f} bad {(u[y == 1] > 0).float().mean():.3f}", flush=True)
    torch.save(net.state_dict(), O / f"clfG_s{seed}.pt")


if __name__ == "__main__":
    for k in sys.argv[1:]:
        train(int(k))
