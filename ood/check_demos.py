"""check_demos.py (2026-12-06): do recorded dream demos (collect/teleop_wm.py folders) contain a squeezed T? The detector of ood/mask_gru3.py over every saved episode.
  masks  (~/venvs/sam3_est)  DEMO_DIR -> OUT/<name>.masks.npz (SAM3 0/1 masks)
  score  (iws env)           OUT/<name>.masks.npz -> one line per episode: peak of GRU-MS / VAE error / jump, over the thresholds of outputs/diagnostics/ood_mask_gru_20261206/eval3.npy"""
import glob, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); OUT = REPO / "outputs/diagnostics/ood_demo_check_20261206"
mode, dirs = sys.argv[1], [Path(d) for d in sys.argv[2:]]


def eps(d):
    import h5py
    for f in sorted(glob.glob(str(d / "ep*.hdf5"))):
        with h5py.File(f) as h:
            yield Path(f).stem, h["obs/images/top_pov"][:]


if mode == "masks":
    from ood.sam3_labeler import Sam3Labeler
    w = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]; lab = Sam3Labeler(w, tile=3, mask_res=128, score_thr=0.05, prompt="pink block")
    for d in dirs:
        names, M, lens = [], [], []
        for n, fr in eps(d):
            names.append(n); lens.append(len(fr)); m = np.zeros((len(fr), 128, 16), np.uint8)
            for b in range(0, len(fr), 36):
                m[b:b + 36] = np.packbits(lab.masks_batch([np.ascontiguousarray(x) for x in fr[b:b + 36]])[0] > 0, axis=-1)
            M.append(m)
        np.savez(OUT / f"{d.name}.masks.npz", M=np.concatenate(M), lens=lens, names=names); print(d.name, len(names), sum(lens), flush=True)
else:
    import torch, ood.mask_gru as g, ood.mask_gru3 as g3, ood.mask_eval as ev
    thr = np.load(g.D / "eval3.npy", allow_pickle=True).item()["thr"]; NEED = {"AE": 3, "GRU-MS": 2, "JUMP": 1}
    for d in dirs:
        q = np.load(OUT / f"{d.name}.masks.npz"); o = np.r_[0, np.cumsum(q["lens"])]; x, c = g.small(q["M"]); bad = {m: [] for m in NEED}
        for i, n in enumerate(q["names"]):
            xi, ci = np.asarray(x[o[i]:o[i + 1]]), np.asarray(c[o[i]:o[i + 1]]); s = g3.score(xi, ci); ae = g3._N.get("ae") or g.get_ae()
            with torch.no_grad():
                f = torch.as_tensor(xi).cuda().float() / 255; s["AE"] = (1 - g.iou(torch.sigmoid(ae.dec(ae.enc(f)[0])), f)).cpu().numpy()
            s["JUMP"] = ev.jump(xi)
            for m, k in NEED.items():
                v = np.asarray(s[m]); v = np.array([v[max(0, t - k + 1):t + 1].min() if t >= 5 else v.min() for t in range(len(v))])
                if v.max() > thr[m]:
                    bad[m].append((str(n), int(np.argmax(v > thr[m])), int(len(v)), round(float(v.max()), 2)))
        print(d.name, "episodes", len(q["names"]), "alarmed", {m: len(v) for m, v in bad.items()})
        for m, v in bad.items():
            print("  ", m, v)
