"""mask_data.py (2026-12-06): every real robot frame (data/v2 train + val, 10 Hz) -> SAM3 0/1 T mask, 128 px.
  dump  (iws env)           frames -> D/real_frames.npy (memmap), actions / episode ends -> D/real_meta.npz
  sam3  (~/venvs/sam3_est)  D/real_frames.npy -> D/real_masks.npy (packbits) ; also every D/dream/*.npz (ood/record_clean.py) -> D/dream/<name>.masks.npz"""
import glob, sys, time
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); D = REPO / "outputs/diagnostics/ood_mask_gru_20261206"; IWS = Path("/home/yiru/Documents/interactive_world_sim")


def dump():
    import zarr
    sys.path.insert(0, str(IWS)); from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs; register_codecs()
    gs = [zarr.open(zarr.ZipStore(str(IWS / f"data/v2/{s}/cache.zarr.zip"), mode="r"), "r") for s in ("train", "val")]; ns = [g["data/action"].shape[0] for g in gs]
    out = np.lib.format.open_memmap(D / "real_frames.npy", mode="w+", dtype=np.uint8, shape=(sum(ns), 128, 128, 3)); o = 0
    for g, n in zip(gs, ns):
        for b in range(0, n, 4000):
            out[o + b:o + min(n, b + 4000)] = g["data/camera_1_color"][b:b + 4000]
        o += n
    np.savez(D / "real_meta.npz", action=np.concatenate([g["data/action"][:] for g in gs]), ends=np.concatenate([gs[0]["meta/episode_ends"][:], ns[0] + gs[1]["meta/episode_ends"][:]]), n_train_ep=len(gs[0]["meta/episode_ends"]))


def _run(lab, fr):
    M = np.zeros((len(fr), 128, 16), np.uint8); S = np.zeros(len(fr), np.float32); perm = np.random.default_rng(0).permutation(len(fr)); t0 = time.time()
    for b in range(0, len(fr), 36):
        ix = perm[b:b + 36]; m, s = lab.masks_batch([np.ascontiguousarray(fr[i]) for i in ix]); M[ix] = np.packbits(m > 0, axis=-1); S[ix] = s
        if b % 7200 == 0:
            print(b, len(fr), f"{time.time() - t0:.0f}s", flush=True)
    return M, S


def sam3():
    from ood.sam3_labeler import Sam3Labeler
    w = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]; lab = Sam3Labeler(w, tile=3, mask_res=128, score_thr=0.05, prompt="pink block")
    if not (D / "real_masks.npz").exists():
        M, S = _run(lab, np.load(D / "real_frames.npy", mmap_mode="r")); np.savez(D / "real_masks.npz", M=M, S=S)
    dream(lab)


def dream(lab=None):
    if lab is None:
        from ood.sam3_labeler import Sam3Labeler
        w = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]; lab = Sam3Labeler(w, tile=3, mask_res=128, score_thr=0.05, prompt="pink block")
    for f in sorted(glob.glob(str(D / "dream/*.npz"))):
        o = Path(f[:-4] + ".masks")
        if f.endswith(".masks.npz") or Path(str(o) + ".npz").exists():
            continue
        z = np.load(f); n = sum(k[0] == "f" for k in z.files); fr = [z[f"f{i}"] for i in range(n)]; M, S = _run(lab, np.concatenate(fr)); np.savez(str(o) + ".npz", M=M, S=S, lens=[len(x) for x in fr]); print(f, len(M))


globals()[sys.argv[1]]()
