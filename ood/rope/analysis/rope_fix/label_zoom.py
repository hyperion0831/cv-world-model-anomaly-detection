"""label_zoom.py (2026-12-16): a second Sonnet round on bigger crops. The first Sonnet round on the 30-crop sheets disagreed with the Opus
labellers (kappa ~0) and scored 51 / 41 of 60 on the controls; it went fast (about 5 s a sheet). Here: the 60 controls + 180 RL fire
crops drawn at random (seed 1217), crop zoom 5x instead of 3x (340 x 330 px), 9 per sheet (3 x 3), new ids Z000.. in a new random order.
Same instructions; each crop also needs a few words on where the rope is relative to the slot.  -> res/fire_label_zoom/ sheet_*.png,
ids.json, key.json (Z id -> F id)"""
import json, random, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, str(Path(__file__).parent)); import label_fire as LF
O = Path(__file__).resolve().parents[1]; Z = O / "res/fire_label_zoom"; Z.mkdir(exist_ok=True)
LF.S = 5
K = json.load(open(O / "res/fire_label/key.json")); rng = random.Random(1217)
ctl = [i for i in K if K[i]["g"] == "CTRL"]; rl = rng.sample([i for i in K if K[i]["g"] == "RL"], 180); sel = ctl + rl; rng.shuffle(sel)
EV = LF.EV; ep = np.load(LF.LR / "episodes.npz"); cache = {}


def frame(fid):
    k = K[fid]
    if k["g"] == "CTRL":
        return ep[k["src"][5:]][k["t"]]
    src = k["src"]
    if src not in cache:
        run, st = src.rsplit("_step_", 1); d = next(p for p in EV.glob("yam_rope_*") if run in p.name and "noebm_s42" not in p.name)
        cache[src] = np.load(d / f"step_{st}.npz")["frames"]
    return cache[src][k["ep"], k["t"]]


key, ids = {}, {}
for j in range(0, len(sel), 9):
    cells = []
    for fid in sel[j:j + 9]:
        zid = f"Z{len(key):03d}"; key[zid] = fid; cells.append(LF.crop(frame(fid), zid)); ids.setdefault(f"sheet_{j // 9:02d}", []).append(zid)
    while len(cells) % 3: cells.append(np.zeros_like(cells[0]))
    cv2.imwrite(str(Z / f"sheet_{j // 9:02d}.png"), np.vstack([np.hstack(cells[i:i + 3]) for i in range(0, len(cells), 3)]))
json.dump(key, open(Z / "key.json", "w"), indent=0); json.dump(ids, open(Z / "ids.json", "w"), indent=0)
print(len(key), "crops on", len(ids), "sheets; crop size", cells[0].shape)
