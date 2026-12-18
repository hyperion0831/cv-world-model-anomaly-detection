"""sheets.py (2026-12-16): BLIND labelling sheets. Input res/label/windows.json = [{id, src, ep, t0}] (ids already shuffled); every window = 8 consecutive frames t0..t0+7,
each frame 224 px (the 128-px picture the world model draws, enlarged). 4 windows per sheet -> res/label/sheet_NN.png ; no source, policy, step or score on the picture."""
import json
from pathlib import Path
import numpy as np, cv2, zarr
from imagecodecs.numcodecs import register_codecs; register_codecs()
O = Path(__file__).resolve().parents[1]; LB = O / "res/label"; RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"; PX = 224
_C = {}


def frames(src, ep):
    if src.startswith("real"):
        g = _C.setdefault(src, zarr.open(f"{RD}/{src.split('_')[1]}/cache.zarr", "r")); e = g["meta"]["episode_ends"][:]; s = 0 if ep == 0 else e[ep - 1]; return g["data"]["camera_0_color"][s:e[ep]]
    f = str(np.load(O / f"res/masks/{src}.npz")["src"]); z = _C.setdefault(f, np.load(f)["frames"]); return z[ep]


if __name__ == "__main__":
    W = json.load(open(LB / "windows.json")); rows = []
    for w in W:
        fr = frames(w["src"], w["ep"]); r = np.concatenate([np.pad(cv2.resize(fr[min(t, len(fr) - 1)], (PX, PX), interpolation=cv2.INTER_CUBIC), ((0, 0), (0, 4), (0, 0)), constant_values=255) for t in range(w["t0"], w["t0"] + 8)], 1)
        bar = np.full((26, r.shape[1], 3), 255, np.uint8); cv2.putText(bar, f"{w['id']}   (frames 1-8, 0.1 s apart)", (6, 19), 0, .65, (0, 0, 0), 2); rows.append(np.concatenate([bar, r, np.full((10, r.shape[1], 3), 255, np.uint8)]))
    for k in range(0, len(rows), 4):
        cv2.imwrite(str(LB / f"sheet_{k // 4:02d}.png"), np.concatenate(rows[k:k + 4])[:, :, ::-1])
    print(len(rows), "windows,", -(-len(rows) // 4), "sheets")
