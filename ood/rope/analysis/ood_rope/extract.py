"""extract.py (2026-12-16): SAM3 masks of every frame of every source -> res/masks/<source>.npz   (tile 3, score >= 0.3, as the PushT detector)
  rope  (N,128,16) packbits  union of all 'blue rope' instances at 128 px;  rope_n (N,) instances, rope_s (N,) best score
  clip  (N,128,16) packbits  union of all 'black clip' instances (masks at 256 px, OR-pooled to 128)
  ci_*  one row per 'black clip' instance: frame, score, cx cy (128 px), area (128-px units), crop (48x48 at 256 px around its centroid, packbits)
sources: real_val (24 episodes), real_train (276), and every dream rollout file of the rope RL / BC evaluation (25 episodes x 201 frames each).
Episode boundaries: ep_len (E,) frames per episode.  ~/venvs/sam3_est python code/extract.py [only-these-source-name-substrings]"""
import glob, json, sys, time
from pathlib import Path
import numpy as np, zarr
from imagecodecs.numcodecs import register_codecs; register_codecs()
sys.path.insert(0, str(Path(__file__).parent)); from seg import Seg
O = Path(__file__).resolve().parents[1] / "res/masks"; O.mkdir(parents=True, exist_ok=True)
RD = "/home/yiru/Documents/interactive_world_sim/data/yam/rope_v2_iws"; EV = Path("/home/yiru/Documents/interactive_world_sim/outputs/yam_rope_rl_20261130/eval")


def sources():
    yield "real_val", lambda: real("val")
    yield "bc_base_s0", lambda: dream(EV / "bc_base_s0.npz")
    for st in (2000, 10000, 20000):
        for run in ("noebm_s43_1201-202346", "noebm_s44_1202-140027", "ebm_matched_lam3_s42_1201-025855"):
            yield f"{run.split('_1')[0]}_step{st}_s0", (lambda r=run, s=st: dream(EV / f"yam_rope_bc2000_bcw2.5_{r}/step_{s}_s0.npz"))
    yield "real_train", lambda: real("train")
    yield "bc_base_s1", lambda: dream(EV / "bc_base_s1.npz")
    for run in ("noebm_s43_1201-202346", "noebm_s44_1202-140027", "ebm_matched_lam3_s42_1201-025855"):
        for st in (4000, 6000, 8000, 12000, 14000, 16000, 18000):
            yield f"{run.split('_1')[0]}_step{st}_s0", (lambda r=run, s=st: dream(EV / f"yam_rope_bc2000_bcw2.5_{r}/step_{s}_s0.npz"))


def real(sp):
    g = zarr.open(f"{RD}/{sp}/cache.zarr", "r"); e = g["meta"]["episode_ends"][:]; return g["data"]["camera_0_color"][:], np.diff(np.r_[0, e]), dict(episode_ids=g["meta"]["episode_ids"][:])


def dream(f):
    z = np.load(f); fr = z["frames"]; return fr.reshape(-1, 128, 128, 3), np.full(len(fr), fr.shape[1]), dict(start_name=z["start_name"], start_set=z["start_set"], reached=z["reached"], src=str(f))


if __name__ == "__main__":
    rope, clip = Seg("blue rope", 3, .3, 128, keep=True), Seg("black clip", 3, .3, 256, keep=True); only = sys.argv[1:]
    for name, get in sources():
        if (only and not any(o in name for o in only)) or (O / f"{name}.npz").exists():
            continue
        t = time.time(); F, L, meta = get(); ru, ri = rope.run(F); cu, ci = clip.run(F)
        rows = []
        for i, inst in enumerate(ci):
            for s, b, mk in inst:
                ys, xs = np.nonzero(mk)
                if len(ys) == 0: continue
                cy, cx = ys.mean(), xs.mean(); p = np.pad(mk, 24); y0, x0 = int(round(cy)), int(round(cx)); rows.append((i, s, cx / 2, cy / 2, len(ys) / 4, np.packbits(p[y0:y0 + 48, x0:x0 + 48], -1)))
        c128 = cu.reshape(len(F), 128, 2, 128, 2).any((2, 4))
        np.savez_compressed(O / f"{name}.npz", rope=np.packbits(ru, -1), rope_n=np.array([len(i) for i in ri], np.int16), rope_s=np.array([max([0.] + [a for a, _, _ in i]) for i in ri], np.float32), clip=np.packbits(c128, -1),
                            ci_frame=np.array([r[0] for r in rows], np.int32), ci_score=np.array([r[1] for r in rows], np.float32), ci_cx=np.array([r[2] for r in rows], np.float32), ci_cy=np.array([r[3] for r in rows], np.float32),
                            ci_area=np.array([r[4] for r in rows], np.float32), ci_crop=np.stack([r[5] for r in rows]) if rows else np.zeros((0, 48, 6), np.uint8), ep_len=L, **meta)
        print(name, len(F), "frames", f"{time.time() - t:.0f} s", "rope area med", int(np.median(ru.sum((1, 2)))), "clip inst/frame", round(len(rows) / len(F), 2), flush=True)
