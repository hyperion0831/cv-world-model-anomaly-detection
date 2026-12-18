"""probe_arm.py: which SAM3 prompt finds BOTH arms (real + dream frames)? -> fig/probe_arm_<prompt>.png, printed instance counts / coverage."""
import sys, json
from pathlib import Path
import numpy as np, cv2, zarr
from imagecodecs.numcodecs import register_codecs; register_codecs()
sys.path.insert(0, "/home/yiru/Documents/iws_dice/outputs/diagnostics/ood_rope_20261216/code"); from seg import Seg
EV = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval")
g = zarr.open("/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws/val/cache.zarr", "r"); R = g["data"]["camera_0_color"]
fr = [R[i] for i in range(10, 4800, 400)]                               # 12 real frames
d = np.load(EV / "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346/step_20000_s0.npz")["frames"]
fr += [d[e, t] for e in (5, 12, 0) for t in (30, 100, 150, 200)]       # 12 dream frames
fr = np.stack(fr)
THR = __import__('os').environ.get('THR', '.3')
for pr in sys.argv[1:]:
    u, I = Seg(pr, 3, float(__import__("os").environ.get("THR", .3)), 128, keep=True).run(fr)
    n = [len(i) for i in I]; print(f"{pr!r:28s} inst/frame real {n[:12]} dream {n[12:]} cover {u.mean():.3f}", flush=True)
    tiles = []
    for f, m, i in zip(fr, u, I):
        im = f.copy(); im[m] = (0.5 * im[m] + [127, 0, 0]).astype(np.uint8); im = cv2.resize(im, (256, 256), interpolation=cv2.INTER_NEAREST)
        cv2.putText(im, f"{len(i)}:" + ",".join(f"{s:.2f}" for s, _, _ in i), (3, 14), 0, .45, (255, 255, 255), 1); tiles.append(im)
    rows = [np.concatenate(tiles[r * 6:(r + 1) * 6], 1) for r in range(4)]
    cv2.imwrite(f"fig/probe_arm_t{THR}_{pr.replace(' ', '_')}.png", cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR))
