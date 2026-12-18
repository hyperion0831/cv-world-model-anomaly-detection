"""peek_rope.py SRC EP: contact sheet of one rope eval episode, every 8th frame from 0 + the fire, masks overlaid (rope blue, arm grey, white fingers yellow, clip teal) -> peek_<SRC>_<EP>.png"""
import json, sys
from pathlib import Path
import numpy as np, cv2
OR = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216"); FX = Path("/home/yiru/Documents/iws_dice/outputs/diagnostics/rope_fix_20261216")
src, ep = sys.argv[1], int(sys.argv[2])
M = np.load(OR / f"res/masks/{src}.npz"); A = np.load(FX / f"res/arm/{src}.npz"); W = np.load(FX / f"res/white/{src}.npz")
o = np.r_[0, np.cumsum(M["ep_len"])][ep]; n = int(M["ep_len"][ep]); F = np.load(str(M["src"]))["frames"][ep]
un = lambda x: np.unpackbits(x, axis=-1)[..., :128].astype(bool)
sc = json.load(open(str(M["src"]).replace(".npz", ".score.json")))["episodes"][ep]; fire = sc["first_fire"]; print("fire", fire, "len", n, len(F))
cells = []
for t in sorted(set(list(range(0, n, 8)) + [fire, n - 1])):
    f = F[t].copy().astype(np.float32); r, a, w, c = un(M["rope"][o + t]), un(A["arm"][o + t]), un(W["arm"][o + t]), un(M["clip"][o + t])
    ov = f.copy()
    for m, col in ((a, (120, 120, 120)), (w, (230, 200, 40)), (c, (20, 150, 140)), (r, (40, 90, 230))):
        ov[m] = .45 * ov[m] + .55 * np.array(col)
    im = np.hstack([f, ov]).astype(np.uint8); im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    cv2.putText(im, f"t{t}{' FIRE' if t == fire else ''}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 0, 0), 1); cells.append(im)
while len(cells) % 4: cells.append(np.zeros_like(cells[0]))
cv2.imwrite(f"peek_{src}_{ep}.png", cv2.cvtColor(np.vstack([np.hstack(cells[i:i + 4]) for i in range(0, len(cells), 4)]), cv2.COLOR_RGB2BGR))
