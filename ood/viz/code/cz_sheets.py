"""cz_sheets.py (2026-12-21): blind sheets to check the comfort-zone rule labels, which call a lambda-0 dream unsqueezed when its T turned into an L (e053): all 50 "unsqueezed" lambda-0 dreams + 12 squeezed ones as
controls (random), shuffled.  One sheet = every 4th frame up to the first success (the span every signal is read on), fixed crop, frames only: no masks, scores, alarms or episode names.
-> res/cz_label/sheets/c00.jpg ..., res/cz_label/key.json (not for the labellers)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent)); from cz_compare import *
import cv2
L = O / "res/cz_label"; (L / "sheets").mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(7); D = {e["id"]: e for e in idx}; S = [r for r in R if r["method"] == "rl_noE"]
P = [r for r in S if not r["squeezed"]] + list(rng.choice([r for r in S if r["squeezed"]], 12, replace=False)); key = {}
for n, j in enumerate(rng.permutation(len(P))):
    r = P[j]; ts = list(range(0, r["end"] + 1, 4)); tiles = []
    for t in ts:
        im = cv2.resize(cv2.imread(D[r["id"]]["dir"] + f"/frames_clean/{t:06d}.png")[26:116, 19:109], (144, 144), interpolation=cv2.INTER_CUBIC); cv2.putText(im, str(t), (3, 13), 0, .42, (0, 0, 0), 2, cv2.LINE_AA); cv2.putText(im, str(t), (3, 13), 0, .42, (255, 255, 255), 1, cv2.LINE_AA); tiles.append(im)
    while len(tiles) % 10: tiles.append(np.full((144, 144, 3), 255, np.uint8))
    cv2.imwrite(str(L / f"sheets/c{n:02d}.jpg"), np.concatenate([np.concatenate(tiles[k:k + 10], 1) for k in range(0, len(tiles), 10)], 0), [cv2.IMWRITE_JPEG_QUALITY, 92]); key[f"c{n:02d}"] = dict(id=r["id"], control=bool(r["squeezed"]), alarm=r["alarm"])
json.dump(key, open(L / "key.json", "w"), indent=1); print(len(key), "sheets")
