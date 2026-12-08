"""probe_delta.py (2026-12-06): SAM3 features of the increment-action no-EBM 14k rollouts (ood/record_clean.py output), and blind contact sheets.
  sheets   (any python with cv2)   24 frames per episode evenly from start to success, episode order shuffled (seed 7), no step numbers -> blind eye labels
  sam3     (~/venvs/sam3_est)      'pink block' area / score / T-template IoU + 'pink T-shaped block' score per frame -> delta_feat.npz"""
import glob, json, sys
from pathlib import Path
import numpy as np, cv2

REPO = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO)); O = REPO / "outputs/diagnostics/ood_real_20261206"
z = np.load(O / "delta_noebm14k_train30.npz"); N = 30


def sheets():
    order = np.random.default_rng(7).permutation(N); (O / "blind_order.json").write_text(json.dumps(order.tolist()))
    for p in range(5):
        rows = []
        for k in range(p * 6, p * 6 + 6):
            f = z[f"f{order[k]}"]; ix = np.linspace(4, len(f) - 1, 24).round().astype(int)
            t = [cv2.resize(f[i][28:104, 26:102], (118, 118), interpolation=cv2.INTER_CUBIC)[..., ::-1] for i in ix]
            r = np.concatenate([np.concatenate(t[:12], 1), np.concatenate(t[12:], 1)], 0).copy()
            cv2.putText(r, f"E{k}", (3, 16), 0, .55, (255, 0, 0), 2); rows.append(np.pad(r, ((0, 5), (0, 0), (0, 0))))
        cv2.imwrite(str(O / f"blind_{p}.jpg"), np.concatenate(rows, 0))


def sam3():
    from ood.sam3_labeler import Sam3Labeler
    sys.path.insert(0, "/mnt/slow/iws_data/outputs/10-16/jump_rate/code"); from tshape import fit
    fr = np.concatenate([z[f"f{i}"] for i in range(N)]); eid = np.concatenate([np.full(len(z[f"f{i}"]), i) for i in range(N)])
    w = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]
    lab = Sam3Labeler(w, tile=3, mask_res=128, score_thr=0.05, prompt="pink block"); perm = np.random.default_rng(0).permutation(len(fr))
    M = np.zeros((len(fr), 128, 128), bool); S = np.zeros((len(fr), 2), np.float32)
    for k, p in enumerate(("pink block", "pink T-shaped block")):
        lab.prompt = p
        for b in range(0, len(fr), 36):
            ix = perm[b:b + 36]; m, sc = lab.masks_batch([np.ascontiguousarray(fr[i]) for i in ix]); S[ix, k] = sc
            if k == 0:
                M[ix] = m > 0
    np.savez_compressed(O / "delta_feat.npz", fit=np.array([fit(m) for m in M], np.float32), score=S, eid=eid, masks=np.packbits(M, axis=-1)); print("done", len(fr))


globals()[sys.argv[1]]()
