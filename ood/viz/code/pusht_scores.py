"""pusht_scores.py (2026-12-21): per-step scores of the task-agnostic PushT detector (ood/general/final.py: SHAPE = 1 - IoU of the mask VAE's
reconstruction; GRU = the general change network, 3 seeds x 3 rotations, windows of 24 steps), same networks and numbers as final.py peaks(), but the
curves are kept.  Sources: the 47 calibration episodes and 51 validation episodes of the real robot, the 300 labelled clips, the 264 comfort-zone dreams.
Python: the iws env (Downloads/yes/envs/iws).  usage: pusht_scores.py base | cz  -> res/scores_{base,cz}.npz (object arrays), res/thr_pusht.json"""
import json, sys
from pathlib import Path
import numpy as np, torch
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); O = Path(__file__).resolve().parents[1]; V = R / "outputs/vlm_testset_20261207"; GEN = R / "outputs/diagnostics/ood_general_20261208"
import ood.mask_gru as g, ood.mask_gru2 as g2, ood.mask_gru3 as g3, ood.mask_gru4 as g4
from ood.mask_gru import dev
ae = g4.get_ae(); NETS = []
for k in (0, 1, 2):
    n = g3.Clf().to(dev).eval(); n.load_state_dict(torch.load(GEN / f"clfG_s{k}.pt", weights_only=True)); NETS.append(n)


@torch.no_grad()
def curves(packed):
    x, c = g.small(packed); x, c = torch.as_tensor(x).to(dev).float() / 255, torch.as_tensor(c).float().to(dev); T = len(x); ix = (torch.arange(T, device=dev)[:, None] + torch.arange(-23, 1, device=dev)).clamp(min=0); s = 0
    for r in (.6, 2.2, 4.):
        y, k, _ = g2.corrupt(x[None], c[None], (-1,), torch.full((1,), r, device=dev), start=0, steps=1); f = g3.fvec(ae, y[0], k[0]); s = s + sum(net(f[ix])[:, -1] for net in NETS) / 9
    return (1 - g.iou(torch.sigmoid(ae.dec(ae.enc(x)[0])), x)).cpu().numpy(), s.cpu().numpy()


def pk(sh, gr): return float(sh.max()), float(np.minimum(gr[4:-1], gr[5:]).max())          # episode peaks exactly as final.py
def save(name, L): np.savez_compressed(O / f"res/{name}.npz", shape=np.array([a for a, _ in L] + [None], object)[:-1], gru=np.array([b for _, b in L] + [None], object)[:-1])


if sys.argv[1] == "base":
    X, C, _, st, ends, tr, cal, val, _ = g.load(); RM = np.load(g.D / "real_masks.npz")["M"]; del X, C
    S = {"cal": [curves(RM[st[k]:ends[k]]) for k in cal], "val": [curves(RM[st[k]:ends[k]]) for k in val], "clips": [curves(np.load(V / f"testset/{c['id']}.npz")["masks"]) for c in json.load(open(V / "testset.json"))]}
    for k, L in S.items(): save(f"scores_{k}", L)
    P = np.array([pk(*e) for e in S["cal"]]); thr = np.sort(P, 0)[-2]; ref = json.load(open(GEN / "final.json"))["thr"]; print("thresholds SHAPE, GRU", thr, "| final.json", ref["SHAPE"], ref["GRUG"])
    json.dump(dict(SHAPE=float(thr[0]), GRU=float(thr[1]), cal_peaks=P.tolist()), open(O / "res/thr_pusht.json", "w"))
    lab = np.array([c["label"] for c in json.load(open(V / "testset.json"))]); Q = np.array([pk(*e) for e in S["clips"]]); hit = (Q > thr).any(1); print({l: f"{hit[lab == l].sum()}/{(lab == l).sum()}" for l in np.unique(lab)}, "real val alarms", (np.array([pk(*e) for e in S["val"]]) > thr).any(1).sum(), "/", len(S["val"]))
else:
    idx = json.load(open(O / "res/cz_index.json")); L = [curves(np.load(O / f"res/cz_masks/{e['id']}.npz")["M"]) for e in idx]; save("scores_cz", L); print(len(L), "dreams scored")
