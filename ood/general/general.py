"""general.py (2026-12-08): signals that know nothing about the T (only an object mask per step), no turn rule, no T template, on the 300-clip test set.
 GRU   ENS of ood/online.py, recomputed offline here from the masks (same nets) so real episodes get it too
 CHG   1 - IoU(mask_t, mask_t-1) in the image (how much the object's silhouette changes in one step)
 CHGC  the same after both masks are centred (shape / orientation change only)
 PRED  surprise of the GRU that predicts the mask latent 4 steps ahead, trained on real masks only (ood/mask_gru2.py predN): no made-up corruption at all
 AE    1 - IoU(mask, VAE reconstruction)
Threshold of every signal = largest episode peak over the 47 real calibration episodes (no dream data, no labels). Checked on the 51 real validation episodes, then on the 300 clips."""
import json, sys
from pathlib import Path
import numpy as np, torch
R = Path("/home/yiru/Documents/iws_dice"); sys.path.insert(0, str(R)); V = R / "outputs/vlm_testset_20261207"; O = R / "outputs/diagnostics/ood_general_20261208"
import ood.mask_gru as g, ood.mask_gru2 as g2, ood.mask_gru4 as g4
un = lambda M: np.unpackbits(M, axis=-1)[..., :128]
det = g4.Det()


def chg(m):
    m = m.astype(bool); a, b = m[1:], m[:-1]; i = (a & b).sum((1, 2)); u = (a | b).sum((1, 2)); return np.r_[0, 1 - i / np.maximum(u, 1)]


def sig(packed):
    x, c = g.small(packed); d = det.score(x, c); q = g2.score(x, c); xb = (x > 127); s = {"GRU": d["ENS"].copy(), "CHG": chg(un(packed)), "CHGC": chg(xb), "PRED": q["predN"].copy(), "AE": d["AE"]}
    e = s["GRU"]; s["GRU"] = np.r_[[-9] * 5, np.minimum(e[4:-1], e[5:])] if len(e) > 6 else e * 0 - 9      # 2 steps in a row, from the 6th on
    return {k: np.asarray(v, float) for k, v in s.items()}


if __name__ == "__main__":
    X, C, _, st, ends, tr, cal, val, _ = g.load(); RM = np.load(g.D / "real_masks.npz")["M"]
    real = {n: [{k: v.max() for k, v in sig(RM[st[k0]:ends[k0]]).items()} for k0 in ks] for n, ks in (("cal", cal), ("val", val))}
    T = json.load(open(V / "testset.json")); P = {}
    for c in T:
        z = np.load(V / f"testset/{c['id']}.npz"); s = sig(z["masks"]); c["sig"] = {k: float(v.max()) for k, v in s.items()}; P[c["id"]] = {k: np.round(v, 4).tolist() for k, v in s.items()}
    S = [c for c in T if c["label"] == "squeezed"]; I = [c for c in T if c["label"] == "intact"]; miss = [c for c in S if not c["alarm"]]; thr = {"GRU": 2.767284631729126}
    sys.path.insert(0, str(R)); from ood.vlm.report import auc
    for k in ("GRU", "CHG", "CHGC", "PRED", "AE"):
        cv = np.array([e[k] for e in real["cal"]]); vv = np.array([e[k] for e in real["val"]]); t = thr.setdefault(k, float(cv.max())); a, b = (np.array([c["sig"][k] for c in Y]) for Y in (S, I)); q = np.sort(b)[-int(.05 * len(b)) - 1]
        print(f"{k:5s} thr {t:.3f} (real cal max) | real cal {(cv > t).sum()}/{len(cv)} val {(vv > t).sum()}/{len(vv)} | test set: squeezed {(a > t).sum()}/{len(a)}, of the {len(miss)} missed {sum(c['sig'][k] > t for c in miss)}, intact {(b > t).sum()}/{len(b)} | AUC {auc(a, b):.3f} | at 5 % FA on intact: {(a > q).sum()}/{len(a)}, missed {sum(c['sig'][k] > q for c in miss)} (thr {q:.3f})")
    for k in ("CHG", "CHGC", "PRED", "AE"):
        o = lambda c: c["sig"]["GRU"] > thr["GRU"] or c["sig"][k] > thr[k]; print(f"GRU or {k}: squeezed {sum(map(o, S))}/{len(S)} intact {sum(map(o, I))}/{len(I)}", {kk: (sum(o(c) for c in S if c["kind"] == kk), sum(c["kind"] == kk for c in S)) for kk in ("互换", "融化", "缺块")})
    (O / "signals.json").write_text(json.dumps(dict(thr=thr, per_step=P, real=real)))
