"""probe_seg.py: which prompts segment rope / clips / grippers on real and dreamed 128 px frames -> fig/probe_<prompt>.png"""
import sys, zarr, numpy as np, cv2
from imagecodecs.numcodecs import register_codecs; register_codecs()
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from seg import Seg
R = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"; E = "/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval/"
im = zarr.open(f"{R}/val/cache.zarr", "r")["data"]["camera_0_color"]
real = np.stack([im[e * 200 + t] for e in (0, 5, 10, 15) for t in (0, 100, 199)])
z = np.load(E + "yam_rope_bc2000_bcw2.5_noebm_s43_1201-202346/step_10000_s0.npz")["frames"]
dream = np.stack([z[e, t] for e in (0, 3, 6, 9) for t in (20, 100, 200)]); F = np.concatenate([real, dream])
col = np.array([[255, 0, 0], [0, 255, 0], [255, 0, 255], [255, 255, 0], [0, 255, 255], [255, 128, 0]], np.uint8)
for pr in sys.argv[1:]:
    for tile in (1, 3):
        u, I = Seg(pr, tile=tile, thr=0.3, mask_res=256, keep=True).run(F)
        tiles = []
        for f, inst in zip(F, I):
            a = cv2.resize(f, (256, 256), interpolation=cv2.INTER_CUBIC).astype(float)
            for n, (s, b, mk) in enumerate(inst): a[mk] = .45 * a[mk] + .55 * col[n % 6]
            a = a.astype(np.uint8); cv2.putText(a, f"{len(inst)}:" + ",".join(f"{s:.2f}" for s, _, _ in inst[:4]), (2, 12), 0, .4, (255, 255, 255), 1); tiles.append(a)
        rows = [np.concatenate(tiles[i:i + 6], 1) for i in range(0, len(tiles), 6)]
        cv2.imwrite(f"fig/probe_{pr.replace(' ', '_')}_t{tile}.png", np.concatenate(rows)[:, :, ::-1]); print(pr, tile, "n inst per frame", [len(i) for i in I], flush=True)
