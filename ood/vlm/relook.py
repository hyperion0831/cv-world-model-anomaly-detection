"""relook.py IDS.json OUT_PREFIX (2026-12-07): the doubtful clips again, larger: two rows per clip = 10 frames around each of its two peaks (-4 -2 0 1 2 3 4 6 8 11 steps). Still no policy, alarm or score."""
import json, sys
from pathlib import Path
import cv2, numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ood.vlm.sheets import REPO, V, crop, un
OFF = [-4, -2, 0, 1, 2, 3, 4, 6, 8, 11]; C = {c["id"]: c for c in json.load(open(V / "cand.json"))}; ids = json.load(open(sys.argv[1])); N = 5
for k in range(0, len(ids), N):
    R = []
    for i in ids[k:k + N]:
        c = C[i]; z = np.load(REPO / c["src"].replace(".json", ".npz")); fr, m = z[f"f{c['ep']}"], un(z[f"m{c['ep']}"])
        for j, p in enumerate(c["peaks"][:2]):
            r = np.concatenate([crop(fr[t], m[t], px=150) for t in np.clip([p + o for o in OFF], 0, len(fr) - 1)], 1); cv2.putText(r, i if j == 0 else "", (3, 18), 0, .6, (0, 0, 160), 2); R += [r, np.full((2 if j == 0 else 8, r.shape[1], 3), 255, np.uint8)]
    cv2.imwrite(f"{sys.argv[2]}_{k // N:02d}.jpg", np.concatenate(R)[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
print(len(ids), -(-len(ids) // N))
