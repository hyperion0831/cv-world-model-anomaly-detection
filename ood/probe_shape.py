"""probe_shape.py (2026-12-06): which per-frame signal separates a broken T from an intact one in world-model frames?

Data (read-only; the first two under interactive_world_sim/outputs/diagnostics):
  rm_shape_gate_20261119/out/scripted/{pinch,clean}_*.npz   60 scripted WM episodes (MuJoCo PushT)
  sam3_rl_gap_20261028/res/{rew,off,sam3nf}_s42_30000.npz   60 WM rollouts of three RL policies (MuJoCo outcome of the same start known)
  data/mujoco/pusht/val                                     100 REAL-PHYSICS demo episodes (the T cannot deform: every alarm is false)
Run with the SAM3 venv:  ~/venvs/sam3_est/bin/python ood/probe_shape.py --out <dir>
Writes features.npz (one row per frame). Labels and scores: ood/probe_eval.py.
"""
import argparse, glob, math, sys, time
from multiprocessing import get_context
from pathlib import Path
import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
DIAG = Path("/home/yiru/Documents/interactive_world_sim/outputs/diagnostics")
R = 128
COLS = ["hsv_area", "sam_area", "score_block", "score_T", "fit_ok", "out_frac", "miss_vis", "miss_all", "solidity", "n_comp"]


def poly_at(cx, cy, th_deg, tpl):
    t = math.radians(th_deg); rot = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]])
    return (tpl @ rot.T + np.array([cx, cy])).astype(np.float32)


def frame_feats(job):
    """(frame RGB uint8, SAM3 'red block' mask 128 px uint8, score_block, score_T) -> COLS."""
    from env.cv_labeler import HSV_PRESETS, T_BLOCK_SHAPE, _get_template_contour
    from ood.sam3_labeler import pose_from_mask
    fr, m, sb, st = job
    hsv = cv2.cvtColor(fr, cv2.COLOR_RGB2HSV); lo, hi = HSV_PRESETS["SIM_RED"]
    hm = cv2.inRange(hsv, lo, hi) > 0
    mk = m > 0
    tplc = _get_template_contour(T_BLOCK_SHAPE, R / 512.0)
    # pose fitted on the SAM3 mask (trimmed ICP: half of the contour may be occluded)
    c, ang, res, n_c, area = pose_from_mask(m.copy(), tplc)
    out_frac = miss_vis = miss_all = 1.0; ok = 0.0
    if c is not None:
        ok = 1.0
        # the filled template under the fitted pose: template contour is centred on its own contour mean
        poly = poly_at(c[0], c[1], ang, tplc.astype(np.float32))
        tm = np.zeros((R, R), np.uint8); cv2.fillPoly(tm, [np.round(poly).astype(np.int32)], 1)
        k = np.ones((3, 3), np.uint8); A = float(max(cv2.contourArea(poly), 1.0))
        big, small = cv2.dilate(tm, k) > 0, cv2.erode(tm, k) > 0
        g = (fr.max(-1) < 120) & ((fr.max(-1).astype(int) - fr.min(-1)) < 40)          # dark grey = arm / gripper
        g = cv2.dilate(g.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        out_frac = float((mk & ~big).sum()) / A                        # object where no T can be: occlusion cannot cause it
        miss_all = float((small & ~mk).sum()) / A
        miss_vis = float((small & ~mk & ~g).sum()) / A                 # T missing where nothing hides it
    sol, nc = 0.0, 0
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [x for x in cs if cv2.contourArea(x) >= 10]
    if cs:
        big_c = max(cs, key=cv2.contourArea); nc = len(cs)
        sol = cv2.contourArea(big_c) / max(cv2.contourArea(cv2.convexHull(big_c)), 1.0)
    return [float(hm.sum()), float(mk.sum()), sb, st, ok, out_frac, miss_vis, miss_all, sol, nc]


def episodes():
    for f in sorted(glob.glob(str(DIAG / "rm_shape_gate_20261119/out/scripted/*.npz"))):
        d = np.load(f); yield "wm_script", Path(f).stem, d["frames"]
    import h5py                                                   # physics episodes WITHOUT the drawn goal outline (it cuts the SAM3 mask)
    for i in range(100):
        f = REPO / f"data/mujoco/pusht/val/episode_{i}.hdf5"
        if f.exists():
            with h5py.File(f) as h:
                yield "mj_val", f"ep{i}", h["obs/images/top_pov"][::5]      # stride 5 = one world-model step
    for tag in ("rew_s42_30000", "off_s42_30000", "sam3nf_s42_30000"):      # RL policies dreaming in the WM (paired with MuJoCo)
        d = np.load(DIAG / f"sam3_rl_gap_20261028/res/{tag}.npz"); dr = d["rows"][:, list(d["cols"]).index("draw")]; fr = d["frames"]
        for k in range(20):
            yield f"wm_{tag}", f"d{k}", fr[dr == k]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    from ood.sam3_labeler import Sam3Labeler
    w = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/models--facebook--sam3/snapshots/*")))[-1]
    eps = list(episodes()); frames = np.concatenate([e[2] for e in eps])
    eid = np.concatenate([np.full(len(e[2]), i) for i, e in enumerate(eps)]); t = np.concatenate([np.arange(len(e[2])) for e in eps])
    print(f"{len(eps)} episodes, {len(frames)} frames", flush=True)
    lab = Sam3Labeler(w, tile=3, mask_res=R, score_thr=0.05, prompt="red block")
    # pages mix unrelated frames (SAM3's presence score is per page), fixed permutation
    perm = np.random.default_rng(0).permutation(len(frames)); M = np.zeros((len(frames), R, R), np.uint8); S = {}
    for prompt in ("red block", "red T-shaped block"):
        lab.prompt = prompt; s = np.zeros(len(frames), np.float32); t0 = time.time()
        for b in range(0, len(perm), 36):
            ix = perm[b:b + 36]; m, sc = lab.masks_batch([np.ascontiguousarray(frames[i]) for i in ix]); s[ix] = sc
            if prompt == "red block":
                M[ix] = m
        S[prompt] = s; print(f"SAM3 {prompt!r}: {(time.time() - t0) / len(frames) * 1e3:.1f} ms/frame", flush=True)
    jobs = [(frames[i], M[i], float(S["red block"][i]), float(S["red T-shaped block"][i])) for i in range(len(frames))]
    t0 = time.time()
    with get_context("spawn").Pool(a.workers) as p:
        F = np.array(p.map(frame_feats, jobs, chunksize=32), np.float32)
    print(f"features: {(time.time() - t0) / len(frames) * 1e3:.1f} ms/frame", flush=True)
    np.savez_compressed(out / "features.npz", F=F, cols=np.array(COLS), eid=eid, t=t, masks=np.packbits(M > 0, axis=-1),
                        src=np.array([e[0] for e in eps]), name=np.array([e[1] for e in eps]))


if __name__ == "__main__":
    main()
