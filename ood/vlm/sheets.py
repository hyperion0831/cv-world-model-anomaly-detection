"""sheets.py ID_LIST.json OUT_PREFIX [--rows 9] (2026-12-07): contact sheets for labelling by eye, BLIND: no policy, alarm, score or step number. One row per win: 7 frames around its most suspicious moment
(-6 -3 -1 +1 +3 +5 +8 steps) | 3 around the second one (-3 0 +3); each a 56 px crop that follows the T. -> OUT_PREFIX_NN.jpg"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np
REPO = Path(__file__).resolve().parents[2]; V = REPO / "outputs/vlm_testset_20261207"; un = lambda M: np.unpackbits(M, axis=-1)[..., :128]; OFF = ([-6, -3, -1, 1, 3, 5, 8], [-3, 0, 3]); PX = 132


def crop(fr, m, half=28, px=PX):
    ys, xs = np.nonzero(m); cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (64, 64); y, x = np.clip([cy - half, cx - half], 0, 128 - 2 * half); return cv2.resize(fr[y:y + 2 * half, x:x + 2 * half], (px, px), interpolation=cv2.INTER_CUBIC)


def row(c, Z):
    z = Z.setdefault(c["src"], np.load(REPO / c["src"].replace(".json", ".npz"))); fr, m = z[f"f{c['ep']}"], un(z[f"m{c['ep']}"]); T = len(fr); out = []
    for j, off in enumerate(OFF):
        p = c["peaks"][min(j, len(c["peaks"]) - 1)]
        out += [crop(fr[t], m[t]) for t in np.clip([p + o for o in off], 0, T - 1)] + ([np.full((PX, 8, 3), 255, np.uint8)] if j == 0 else [])
    r = np.concatenate(out, 1); cv2.putText(r, c["id"], (3, 16), 0, .55, (0, 0, 160), 2); return np.concatenate([r, np.full((3, r.shape[1], 3), 255, np.uint8)])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("ids"); ap.add_argument("out"); ap.add_argument("--rows", type=int, default=9); a = ap.parse_args()
    C = {c["id"]: c for c in json.load(open(V / "cand.json"))}; ids = json.load(open(a.ids)); Z = {}
    for k in range(0, len(ids), a.rows):
        cv2.imwrite(f"{a.out}_{k // a.rows:02d}.jpg", np.concatenate([row(C[i], Z) for i in ids[k:k + a.rows]])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(len(ids), "rows", -(-len(ids) // a.rows), "sheets")
