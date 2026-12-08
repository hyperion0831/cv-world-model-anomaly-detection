"""sheet.py EVAL_NPZ OUT.jpg EPISODE[:STEP]... (2026-12-06): frame strips of ood/eval_rl.py episodes, 10 frames up to STEP (default: the first alarm, else the end), every 2nd step; the SAM3 mask in green, under it step / ENS / RIGID."""
import json, sys
import cv2, numpy as np
src, out, every = sys.argv[1], sys.argv[2], 2
z, J = np.load(src), json.load(open(src.replace(".npz", ".json")))["episodes"]; rows = []
for a in sys.argv[3:]:
    i, _, s = a.partition(":"); i = int(i); e = J[i]; fr, m = z[f"f{i}"], np.unpackbits(z[f"m{i}"], axis=-1)[..., :128]; T = int(s) if s else (e["alarm"][0] + 2 if e["alarm"] else len(fr)); T = min(T, len(fr)); row = []
    for t in range(T - 1 - 9 * every, T, every):
        if t < 0:
            row.append(np.zeros((192, 192, 3), np.uint8)); continue
        im = cv2.resize(fr[t], (192, 192), interpolation=cv2.INTER_CUBIC); c, _ = cv2.findContours(m[t], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(im, [(k * 1.5).astype(np.int32) for k in c], -1, (0, 255, 0), 1); cv2.putText(im, f"{t + 1} {e['ens'][t]:.1f} {e['rigid'][t]:.3f}", (3, 188), 0, .42, (255, 255, 0), 1); row.append(im)
    r = np.concatenate(row, 1); cv2.putText(r, f"ep{i} {'WIN' if e['success'] else 'fail'} {e['steps']} steps, alarm {e['alarm']}", (3, 14), 0, .5, (255, 0, 0), 1); rows.append(r)
cv2.imwrite(out, np.concatenate(rows)[:, :, ::-1])
