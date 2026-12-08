"""probe_real.py (2026-12-06): does the T really break in the REAL-PushT world model when the no-EBM policy takes the squeeze shortcut?

Data (read-only):
  10-16/jump_rate/roll_{all,noebm}/frames/noebm_s42_step*.npz   no-EBM policy dreaming from the 30 medium_up5 starts (clean frames, no goal outline)
  data/v2/train                                                 real robot frames, the world model's training set (the T cannot deform)
  python (iws env)   ood/probe_real.py dump --out DIR           real frames, every 8th -> DIR/real.npz
  ~/venvs/sam3_est   ood/probe_real.py sam3 --out DIR           SAM3 area / score / T-template IoU per frame -> DIR/feat.npz
"""
import argparse, glob, json, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
IWS = Path("/home/yiru/Documents/interactive_world_sim"); JR = Path("/mnt/slow/iws_data/outputs/10-16/jump_rate")
STEPS = [14000, 20000, 26000, 30000, 34000, 36000, 38000, 40000, 42000]
PROMPTS = ("pink block", "pink T-shaped block")          # shape-agnostic = the detector; T-shaped = the SAM3 reward's own prompt


def dump(out):
    import zarr
    sys.path.insert(0, str(IWS))
    from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs
    register_codecs()
    g = zarr.open(zarr.ZipStore(str(IWS / "data/v2/train/cache.zarr.zip"), mode="r"), "r")
    fr = g["data/camera_1_color"]; ends = g["meta/episode_ends"][:]; ix = np.arange(0, len(fr), 8)
    np.savez(out / "real.npz", frames=np.stack([fr[i] for i in ix]), idx=ix, ep=np.searchsorted(ends, ix, side="right"))


def rolls():
    import cv2
    for s in STEPS:
        d = JR / ("roll_noebm" if s == 42000 else "roll_all"); tag = f"noebm_s42_step{s}"
        z = np.load(d / "frames" / f"{tag}.npz")
        for e in json.loads((d / f"{tag}.json").read_text())["entries"]:
            i = e["entry"]; buf, off = z[f"e{i:02d}_jpg"], z[f"e{i:02d}_off"]
            fr = [cv2.cvtColor(cv2.imdecode(buf[a:b], 1), cv2.COLOR_BGR2RGB) for a, b in zip(off[:-1], off[1:])]
            yield f"{tag}|{i:02d}", np.stack(fr)


def sam3(out):
    from ood.sam3_labeler import Sam3Labeler
    sys.path.insert(0, str(JR / "code")); from tshape import fit
    r = np.load(out / "real.npz"); eps = [("real", r["frames"])] + list(rolls())
    frames = np.concatenate([e[1] for e in eps]); eid = np.concatenate([np.full(len(e[1]), k) for k, e in enumerate(eps)])
    t = np.concatenate([np.arange(len(e[1])) for e in eps]); N = len(frames); print(len(eps), "sequences", N, "frames", flush=True)
    w = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]
    lab = Sam3Labeler(w, tile=3, mask_res=128, score_thr=0.05, prompt=PROMPTS[0])
    perm = np.random.default_rng(0).permutation(N); M = np.zeros((N, 128, 128), bool); S = np.zeros((N, 2), np.float32)
    for k, p in enumerate(PROMPTS):
        lab.prompt = p; t0 = time.time()
        for b in range(0, N, 36):
            ix = perm[b:b + 36]; m, sc = lab.masks_batch([np.ascontiguousarray(frames[i]) for i in ix]); S[ix, k] = sc
            if k == 0:
                M[ix] = m > 0
        print(p, f"{(time.time() - t0) / N * 1e3:.1f} ms/frame", flush=True)
    F = np.array([fit(m) for m in M], np.float32)                    # iou with the T template, phi, area, cx, cy
    np.savez_compressed(out / "feat.npz", fit=F, score=S, eid=eid, t=t, name=np.array([e[0] for e in eps]), real_idx=r["idx"], real_ep=r["ep"],
                        masks=np.packbits(M, axis=-1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=["dump", "sam3"]); ap.add_argument("--out", required=True)
    a = ap.parse_args(); globals()[a.mode](Path(a.out))
