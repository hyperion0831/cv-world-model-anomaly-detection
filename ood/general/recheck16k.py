"""The headline (wins without alarm: BC 27, B 7, C 30 of 40 at 16k) scored again by the general detector, which played no part in training B and C. Same thresholds as final.py (real calibration only)."""
import json, sys
from pathlib import Path
import numpy as np, torch
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); O = R / "outputs/diagnostics/ood_general_20261208"
import ood.mask_gru as g, ood.mask_gru2 as g2, ood.mask_gru3 as g3, ood.mask_gru4 as g4
from ood.mask_gru import dev
thr = json.load(open(O / "final.json"))["thr"]; ae = g4.get_ae(); N = []
for k in (0, 1, 2):
    n = g3.Clf().to(dev).eval(); n.load_state_dict(torch.load(O / f"clfG_s{k}.pt", weights_only=True)); N.append(n)

@torch.no_grad()
def pk(packed):
    x, c = g.small(packed); x, c = torch.as_tensor(x).to(dev).float() / 255, torch.as_tensor(c).float().to(dev); T = len(x); ix = (torch.arange(T, device=dev)[:, None] + torch.arange(-23, 1, device=dev)).clamp(min=0); s = 0
    for r in (.6, 2.2, 4.):
        y, k, _ = g2.corrupt(x[None], c[None], (-1,), torch.full((1,), r, device=dev), start=0, steps=1); f = g3.fvec(ae, y[0], k[0]); s = s + sum(n(f[ix])[:, -1] for n in N) / 9
    s = s.cpu().numpy(); e = (1 - g.iou(torch.sigmoid(ae.dec(ae.enc(x)[0])), x)).cpu().numpy(); return float(e.max()) > thr["SHAPE"], bool(len(s) > 6 and np.minimum(s[4:-1], s[5:]).max() > thr["GRUG"])

E = R / "outputs/ood_rl_20261206/eval"
for nm, d, pat in (("BC", E / "BC1500", "step_*"), ("B 16k", E / "B", "step_16000"), ("C 16k", E / "C", "step_16000"), ("C 16k seed1", E / "retest_C16k_s1", "step_*"), ("C 16k seed2", E / "retest_C16k_s2", "step_*"), ("BC seed1", E / "retest_BC_s1", "step_*")):
    w = old = vae = both = n = 0; per = {}
    for f in sorted(d.glob(pat + "_*.json")):
        z = np.load(str(f).replace(".json", ".npz"))
        for i, e in enumerate(json.load(open(f))["episodes"]):
            n += 1
            if not e["success"]: continue
            a, b = pk(z[f"m{i}"]); w += 1; old += not e["alarm"]; vae += not a; both += not (a or b)
    print(f"{nm:12s} episodes {n} wins {w} | no alarm: old {old}, VAE {vae}, VAE + general GRU {both}", flush=True)
T = json.load(open(R / "outputs/vlm_testset_20261207/testset.json")); P = {}
for c in T: P.setdefault(c["start"], {}).setdefault((c["policy"], c["label"]), []).append((c["id"], c["ckpt"], c["steps"], c.get("kind")))
print("same start, B squeezed / C intact at 16k:")
for s, q in sorted(P.items()):
    b = [x for x in q.get(("B", "squeezed"), []) if x[1] == 16000]; k = [x for x in q.get(("C", "intact"), []) if x[1] == 16000]
    if b and k: print(s, b[:3], k[:2])
