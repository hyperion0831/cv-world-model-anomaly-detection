"""real_seated.py: in the REAL world-model data, how often is the rope seated in both clamps (score.py's height rule), and what do the
arms do afterwards?  Answers: has the world model ever seen 'rope in the clamps, arms still moving'?"""
import sys
import numpy as np, zarr
from imagecodecs.numcodecs import register_codecs; register_codecs()
sys.path.insert(0, "/home/yiru/Documents/interactive_world_sim")
import importlib.util, cv2
RG = dict(left=(50, 61), right=(59, 71)); CX, DX = dict(left=53, right=83), 7
def rope_y(f):
    h = cv2.cvtColor(np.ascontiguousarray(f), cv2.COLOR_RGB2HSV); m = (h[..., 0] >= 95) & (h[..., 0] <= 125) & (h[..., 1] >= 90) & (h[..., 2] >= 60); out = []
    for k in ("left", "right"):
        side = [float(np.nonzero(m[10:120, x - 1:x + 2])[0].mean() + 10) for x in (CX[k] - DX, CX[k] + DX) if len(np.nonzero(m[10:120, x - 1:x + 2])[0]) >= 2]
        out.append(float(np.mean(side)) if len(side) == 2 else np.nan)
    return out
def rule(f):
    yl, yr = rope_y(f); return bool(RG["left"][0] <= yl <= RG["left"][1] and RG["right"][0] <= yr <= RG["right"][1])
RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"
for sp in ("train", "val"):
    g = zarr.open(f"{RD}/{sp}/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]; F = g["data"]["camera_0_color"]; X = g["data"]["ee_actual_task"][:]
    ids = g["meta"]["episode_ids"][:]; rows = []
    for i, (a, b) in enumerate(zip(np.r_[0, e[:-1]], e)):
        fr = F[a:b]; r = np.array([rule(f) for f in fr]); x = X[a:b]
        if r.any():
            t0 = int(np.argmax(r)); after = r[t0:].mean(); mv = np.linalg.norm(x[t0:] - x[t0], axis=1).max() * 1000 if t0 < len(x) else 0
            rows.append((int(ids[i]), t0, len(fr), round(float(after), 2), round(float(mv), 1), int(r[-20:].sum())))
        else: rows.append((int(ids[i]), -1, len(fr), 0, 0, 0))
    seated = [r for r in rows if r[1] >= 0]
    print(f"{sp}: {len(rows)} episodes, ever seated (rule) {len(seated)}, seated in >= 10 of the last 20 frames {sum(r[5] >= 10 for r in rows)}")
    print("   first-seated step median", np.median([r[1] for r in seated]) if seated else None, "| frac of frames seated after first: median", np.median([r[3] for r in seated]) if seated else None,
          "| max arm travel after first seated (mm): median", np.median([r[4] for r in seated]) if seated else None)
    print("   episode ids by condition (id // 25?) e.g.", [(r[0], r[1], r[3], r[4]) for r in rows[:: max(1, len(rows) // 12)]])
