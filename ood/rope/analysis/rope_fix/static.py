"""static.py (2026-12-16): STATIC, an object-agnostic signal for 'a fixed object changes its look' (the dreamed clamp that blurs into a pillar).
Static objects = pixels that SAM3 calls 'black clip' in >= 80 % of the real training frames (the clamps never move in the data; a gripper
part that SAM3 sometimes also calls a clip moves, so it drops out). Per frame t of an episode, per static component k (one per clamp):
  visible V = component k minus dilate(rope | arm, 2) (SAM3 masks of frame t: only what is not covered counts);
  static_k = mean |gray_t - gray_0| over V (gray levels 0-255 at 128 px), 0 when fewer than 25 pixels are visible.  static = max over the components.
  (1 - NCC was tried first: the clamp patch has a gray std of only ~12, so the correlation is noise; real val frames reached 1.1.)
Threshold / alarm / evaluation as conn.py (2nd largest peak of the 36 real calibration episodes, 2 frames in a row).
-> res/static/<source>.npz, res/static_map.npz; printed: threshold, false alarms, per source."""
import glob, json, sys
from pathlib import Path
import numpy as np, zarr
from scipy import ndimage as ndi
from imagecodecs.numcodecs import register_codecs; register_codecs()
sys.path.insert(0, str(Path(__file__).parent)); import conn as CN
OR, O = CN.OR, CN.O; E, V = CN.E, CN.V; (O / "res/static").mkdir(parents=True, exist_ok=True)
RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"; MINV = 25
WHITE = __import__("os").environ.get("STATIC_WHITE", "0") == "1"; SUF = "W" if WHITE else ""   # also mask the white gripper fingers (res/white)


def static_map():
    f = O / "res/static_map.npz"
    if f.exists(): return np.load(f)["lab"]
    c = np.unpackbits(np.load(OR / "res/masks/real_train.npz")["clip"], -1).astype(bool); freq = c.mean(0)
    lab, n = ndi.label(freq >= .8); sz = ndi.sum(np.ones_like(lab), lab, range(1, n + 1)); keep = [i + 1 for i in range(n) if sz[i] >= 20]
    lab = np.where(np.isin(lab, keep), lab, 0); lab = np.searchsorted(np.r_[0, keep], lab) * (lab > 0)
    np.savez_compressed(f, lab=lab, freq=freq); print("static components", len(keep), "pixels", [int((lab == k).sum()) for k in range(1, len(keep) + 1)]); return lab


def frames_of(name):
    m = np.load(OR / f"res/masks/{name}.npz")
    if name.startswith("real"):
        return zarr.open(f"{RD}/{name.split('_')[1]}/cache.zarr", "r")["data"]["camera_0_color"][:]
    return np.load(str(m["src"]))["frames"].reshape(-1, 128, 128, 3)


def gray(f): return (f[..., 0] * .299 + f[..., 1] * .587 + f[..., 2] * .114).astype(np.float32)


def compute(name, lab):
    f = O / f"res/static/{name}{SUF}.npz"
    if f.exists(): return np.load(f)["static"]
    m = np.load(OR / f"res/masks/{name}.npz"); a = np.load(O / f"res/arm/{name}.npz"); L = m["ep_len"]
    R = np.unpackbits(m["rope"], -1).astype(bool); A = np.unpackbits(a["arm"], -1).astype(bool)
    if WHITE: A |= np.unpackbits(np.load(O / f"res/white/{name}.npz")["arm"], -1).astype(bool)
    G = gray(frames_of(name)); K = lab.max()
    out = np.zeros(len(R), np.float32); st = np.r_[0, np.cumsum(L)[:-1]]
    for s0, l in zip(st, L):
        g0 = G[s0]
        for t in range(s0, s0 + l):
            occ = ndi.binary_dilation(R[t] | A[t], iterations=2); v = []
            for k in range(1, K + 1):
                vis = (lab == k) & ~occ
                if vis.sum() < MINV: continue
                v.append(float(np.abs(G[t][vis] - g0[vis]).mean()))
            out[t] = max(v, default=0.)
    np.savez_compressed(f, static=out, ep_len=L); return out


def eps(name, lab):
    s = compute(name, lab); L = np.load(OR / f"res/masks/{name}.npz")["ep_len"]; st = np.r_[0, np.cumsum(L)[:-1]]
    return [s[a:a + l].astype(np.float64) for a, l in zip(st, L)]


if __name__ == "__main__":
    lab = static_map(); _, _, tr, cal = V.split(); C = [e for e, c in zip(eps("real_train", lab), cal) if c]
    pk = sorted(max(E.pers(e)[2:]) for e in C); thr = float(pk[-2]); print(f"static threshold {thr:.3f} (top 5 calibration peaks {np.round(pk[-5:], 3)})")
    ev = json.load(open(OR / "res/eval.json"))["src"]; res = {}
    for f in sorted(glob.glob(str(O / ("res/white/*.npz" if WHITE else "res/arm/*.npz")))):
        n = Path(f).stem
        if n == "real_train": continue
        S = eps(n, lab); fa = [E.first(s, thr) for s in S]; res[n] = fa
        if n.startswith(("real", "bc")):
            print(f"  {n:34s} episodes with an alarm {sum(x is not None for x in fa)}/{len(fa)}")
        else:
            fire = [r["fire"] for r in ev[n]]; pre = sum(x is not None and fi is not None and x <= fi for x, fi in zip(fa, fire))
            print(f"  {n:34s} alarm anywhere {sum(x is not None for x in fa):2d}/25 | at or before the first fire {pre:2d}")
    json.dump(dict(thr=thr, first=res), open(O / f"res/static_eval{SUF}.json", "w"))
