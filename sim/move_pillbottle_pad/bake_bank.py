"""bake_bank.py (2026-12-01) -- the 9-frame warm-up bank of the move_pillbottle_pad BC starts (render_starts.py) for record_mp_bc.py.
Frames exactly as the WM training data (convert_mp.frame128: stored JPEG -> INTER_AREA 128 -> Jpeg2k(50) round trip); the warm-up =
the LAST 9 recorded frames of the READY hold (the arm settled) + their act4 rows [x y z g] (achieved link6, commanded gripper).
-> <dir>/bank.npz (frames (N,9,128,128,3) uint8, act (N,9,4) float64), bank.json (per start: split, bottle, pad, seed, h5 md5), sheet.png."""
import hashlib, json, os, sys
from pathlib import Path
import cv2, h5py, numpy as np
D = Path(sys.argv[1]); W = 9
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_mp import frame128, codec   # noqa: E402
J = codec(); F, A, rows = [], [], []
for h5p in sorted((D / "episodes").glob("start*.h5")):
    with h5py.File(h5p, "r") as h:
        m = json.loads(h.attrs["meta"]); fj = h["frames_jpg"][:]; a4 = h["act4"][:]
    fr = np.stack([J.decode(J.encode(frame128(bytes(b)))) for b in fj[-W:]]); F.append(fr); A.append(a4[-W:])
    bx, by, px, py = m["pose"][1:5]
    rows.append(dict(start=int(h5p.stem[5:]), split=m["split"], seed=m["seed"], bottle=[bx, by], pad=[px, py],
                     pad_dist_cm=round(float(np.hypot(bx - px, by - py) * 100), 1), standing=m.get("standing"),
                     bottle_moved_in_preroll_cm=m.get("bottle_moved_in_preroll_cm"), preroll=m.get("preroll"),
                     h5=h5p.name, h5_md5=hashlib.md5(open(h5p, "rb").read()).hexdigest(), n_frames=len(fj)))
assert [r["start"] for r in rows] == list(range(len(rows))), [r["start"] for r in rows]
np.savez(D / "bank.npz", frames=np.stack(F), act=np.stack(A))
json.dump(dict(warm_frames=W, pad=rows[0]["pad"], frames="convert_mp.frame128 + Jpeg2k(50) round trip, last 9 frames of the READY hold",
               starts=rows), open(D / "bank.json", "w"), indent=1)
tiles = []
for r, fr in zip(rows, F):
    t = cv2.cvtColor(cv2.resize(fr[-1], (256, 256), interpolation=cv2.INTER_CUBIC), cv2.COLOR_RGB2BGR)
    cv2.putText(t, f"{r['start']:02d} {r['split'][:5]} {r['pad_dist_cm']}cm", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2, cv2.LINE_AA)
    tiles.append(t)
while len(tiles) % 5: tiles.append(np.zeros_like(tiles[0]))
cv2.imwrite(str(D / "sheet.png"), np.vstack([np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]))
print(len(rows), "starts;", sum(r["split"] == "train" for r in rows), "train;", "pad", rows[0]["pad"], "-> bank.npz, bank.json, sheet.png")
