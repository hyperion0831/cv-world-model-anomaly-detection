"""make_assets.py (2026-12-17): the pictures and numbers of the report's Fig. 1, all from recorded runs (~/venvs/sam3_est python).
  PushT  arm B (reward only), 16000 steps, test start 13 (talk_20261210 assets): frames 10, 16, 18, 28; frame 18 mask + VAE redraw
  Rope   noebm_s43 step 20000 eval seed 0 episode 11 (the success head fires at t = 24; the rope tears at t ~ 112): frames 24, 96, 120, 200;
         at t = 120 the SAM3 masks, rope pieces coloured by occluder-joined group; the AREA / CONN / DRIFT traces and thresholds
-> assets/*.png, assets/meta.json"""
import json, os, sys
from pathlib import Path
import numpy as np, cv2
from scipy import ndimage as ndi
os.environ["CONN_WHITE"] = "1"
FX = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216"); sys.path.insert(0, str(FX / "code"))
import conn as CN, clamp_drift as DR
E = CN.E; OR = CN.OR; A = Path(__file__).resolve().parent / "assets"; A.mkdir(exist_ok=True)
up = lambda f, s=4: cv2.resize(f, None, fx=s, fy=s, interpolation=cv2.INTER_LANCZOS4)
save = lambda n, im: cv2.imwrite(str(A / n), cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2BGR))
meta = {}
# PushT
d = np.load("/home/yiru/Documents/iws_dice/outputs/talk_20261210/assets/data.npz")
for t in (10, 16, 18, 28): save(f"pusht_t{t}.png", up(d["B_f"][t]))
crop, rec = d["B_crop"][18] > 127, d["B_rec"][18] > .5
meta["pusht"] = dict(err=[float(x) for x in d["B_err"]], thr_shape=0.156, err18=float(d["B_err"][18]))
img = np.zeros((64, 64, 3), np.uint8); img[crop & rec] = (230, 230, 230); img[crop & ~rec] = (211, 58, 58); img[~crop & rec] = (90, 95, 110)
save("pusht_shape_mismatch.png", cv2.resize(img, (512, 512), interpolation=cv2.INTER_NEAREST))
m = np.zeros((64, 64, 3), np.uint8); m[crop] = 255; save("pusht_mask.png", cv2.resize(m, (512, 512), interpolation=cv2.INTER_NEAREST))
r = np.zeros((64, 64, 3), np.uint8); r[rec] = 255; save("pusht_redraw.png", cv2.resize(r, (512, 512), interpolation=cv2.INTER_NEAREST))
# Rope
src, ep, T = "noebm_s43_step20000_s0", 11, int(os.environ.get("T", 144))
M = np.load(OR / f"res/masks/{src}.npz"); Am = np.load(FX / f"res/arm/{src}.npz"); Wm = np.load(FX / f"res/white/{src}.npz")
o = int(np.r_[0, np.cumsum(M["ep_len"])][ep]); F = np.load(str(M["src"]))["frames"][ep]
un = lambda x: np.unpackbits(x, axis=-1)[..., :128].astype(bool)
for t in (0, 24, 96, 120, 144, 176, 200): save(f"rope_t{t}.png", up(F[t]))
rr, aa, ww, cc = un(M["rope"][o + T]), un(Am["arm"][o + T]), un(Wm["arm"][o + T]), un(M["clip"][o + T])
occ = aa | ww | cc; lab, n = ndi.label(rr, CN.K8); sz = ndi.sum(rr, lab, range(1, n + 1))
br = rr | ndi.binary_dilation(occ, iterations=CN.D); bl, _ = ndi.label(br, CN.K8); grp = {}
for i in range(1, n + 1):
    if sz[i - 1] >= CN.MINPX: g = int(np.bincount(bl[lab == i]).argmax()); grp.setdefault(g, []).append(i)
gs = sorted(grp.values(), key=lambda v: -sum(sz[i - 1] for i in v)); main = np.isin(lab, gs[0]); cut = rr & ~main
meta["rope_hero"] = dict(t=T, pieces=int(n), groups=len(gs), conn=float(cut.sum() / rr.sum()))
f = up(F[T]).astype(np.float32); S = 4
big = lambda m: cv2.resize(m.astype(np.uint8), (512, 512), interpolation=cv2.INTER_NEAREST).astype(bool)
ov = f * .75 + 255 * .25                                     # lightly washed-out frame under the masks
for msk, col, al in ((occ, (110, 114, 125), .55), (main, (43, 108, 184), .9), (cut, (211, 58, 58), .95)):
    mb = big(msk); ov[mb] = (1 - al) * ov[mb] + al * np.array(col)
save(f"rope_masks_t{T}.png", ov.clip(0, 255).astype(np.uint8))
# traces
a = np.array(E.eps(src)[ep]["rope_area"], float); c = np.asarray(CN.eps(src)[ep], float); dr = np.asarray(DR.drift(src)[ep], float)
_, _, tr, cal = CN.V.split()
th = dict(area=E.thresholds()["rope_area"], conn=float(sorted(max(E.pers(e)[2:]) for e, k in zip(CN.eps("real_train"), cal) if k)[-2]),
          drift=float(sorted(max(E.pers(e)[2:]) for e, k in zip(DR.drift("real_train"), cal) if k)[-2]))
# the real calibration episodes' persisted traces, for the band
realc = [E.pers(np.asarray(e, float)) for e, k in zip(CN.eps("real_train"), cal) if k]
meta["rope"] = dict(src=src, ep=ep, fire=24, thr=th, area=E.pers(a).tolist(), conn=E.pers(c).tolist(), drift=E.pers(dr).tolist(),
                    first={k: E.first(s, th[k]) for k, s in (("area", a), ("conn", c), ("drift", dr))},
                    real_conn_max=[float(x.max()) for x in realc], real_conn_p=np.percentile(np.concatenate(realc), [50, 95, 99]).tolist())
json.dump(meta, open(A / "meta.json", "w"), indent=0)
print({k: meta["rope"][k] for k in ("thr", "first")}, meta["rope_hero"], "pusht err18", meta["pusht"]["err18"])
# combined trace max_k(score_k / threshold_k) of the persisted signals, for the dream episode and the 36 real calibration episodes
def comb(a_, c_, d_):
    return np.max([E.pers(np.asarray(a_, float)) / th["area"], E.pers(np.asarray(c_, float)) / th["conn"], E.pers(np.asarray(d_, float)) / th["drift"]], 0)
RA, RC, RD = [e["rope_area"] for e in E.eps("real_train")], CN.eps("real_train"), DR.drift("real_train")
meta["rope"]["comb"] = comb(a, c, dr).tolist()
meta["rope"]["real_comb"] = [comb(x, y, z).tolist() for x, y, z, k in zip(RA, RC, RD, cal) if k]
meta["rope"]["real_comb_peaks"] = sorted(float(np.max(np.array(v)[2:])) for v in meta["rope"]["real_comb"])
json.dump(meta, open(A / "meta.json", "w"), indent=0)
cb = np.array(meta["rope"]["comb"]); k = np.nonzero(cb[2:] > 1)[0]; print("first combined crossing", int(k[0]) + 2 if len(k) else None, "real peaks top3", meta["rope"]["real_comb_peaks"][-3:])
