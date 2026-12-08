#!/usr/bin/env python
"""RoboTwin adjust_bottle (ee8) expert episodes -> DICE-RL BC dataset.

    python -m rl.dice.convert_robotwin --n 50 --out data/dice/robotwin_bottle50

=== REFERENCE === rl/dice/convert.py (the MuJoCo / WM-teleop PushT converter). Same output
contract -- train.npz / normalization.npz / convert_meta.json in the StitchedSequenceDataset
layout, identity normalization because the data is written in the WORLD MODEL's own action
affine -- but none of the PushT machinery (CV labeler, box criterion, goal outline, MuJoCo
reset frame) applies here, so this is a separate file rather than a mode of convert.py.

SOURCE: the IWS training cache data/robotwin/ab_ee8_leftcoke/<split>/cache.zarr.zip
(frames uint8 THWC 128x128 JPEG2000, actions (T,8) raw = left-arm EE pose in the world frame
[x y z qw qx qy qz grip], 10 Hz, action[i] co-located with frame[i]) + manifest.json (kind per
episode, in the same order as meta/episode_ends -- asserted, not assumed).

SELECTION (user 2026-09-15: "选取 50 条 expert traj ... 瓶子 starting point 比较接近"): among the
plain_success episodes, the N whose bottle starts lie closest together. The bottle start is
read off the EXPERT'S GRASP POINT (EE xy at the first gripper-close frame): it is metric and
exact, and its correlation with the frame-0 red-blob centroid is 0.99 / -0.996 per axis
(outputs/diagnostics/robotwin_start_spread_20260915), whereas the blob itself is ~100 px and
noisy. Centre = the candidate whose N-th nearest neighbour is nearest (the tightest N-cluster);
--center x,y (metres) overrides. selection.json records every chosen episode with its cache
index, manifest index, source hdf5, grasp point and blob position, so the WM env can reset
from exactly these episodes' real frames (rl/dice/robotwin_wm_wrapper.py).

ALIGNMENT: the cache pairs action[i] WITH frame[i]. DICE wants obs[t] = the state BEFORE
action[t], so obs[t] = (frame[t-1], pose[t-1]) and action[t] = pose[t] for t = 1..T-1; the
first transition is dropped instead of fabricating a reset frame (frame[0] is the arm at home,
identical in every episode). This is exactly what the WM env presents at rollout: after the
9-frame real warm-up it shows frame[8] / pose[8] and asks for pose[9].

NORMALISATION: actions and states are mapped with the world-model checkpoint's own
LinearNormalizer affine (x * scale + offset, read from the checkpoint's state_dict, per-dim
range -> [-1, 1]) so the policy speaks the WM's action space exactly; normalization.npz is the
identity, as in convert.py.

CHANGED (2026-11-19; user: "彻底删除之前的绝对值方法，只保留跟dice rl一样的增量"): this converter still writes the 8-d ABSOLUTE
quaternion targets of the ee8 world model. Policies act in increments only now (rl/dice/delta_action.py) and increments are
not wired for this action layout, so rl.dice.agents refuses to train on its output (no delta_meta.json) and
RoboTwinWMWrapper.step() refuses. Kept for reading the cache; not a path to a policy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import zarr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from interactive_world_sim.utils.imagecodecs_numcodecs import register_codecs   # noqa: E402

OBS_KEY = "head_camera"
ACTION_DIM = 8
GRIP = 7
DEFAULT_DATA = "data/robotwin/ab_ee8_leftcoke"
# CHANGED (2026-09-20): new default WM (near-miss finetune step 164000). Read here only for the action
# affine, which is bit-identical to the previous default -- datasets converted before this change are unaffected.
# CHANGED (2026-10-17): default WM = adjust_bottle_wm.ckpt (wm_nm164k.ckpt deleted). Its action affine is the slow-data one
# (z scale +9.9 % vs wm_nm164k), so datasets converted before 2026-10-17 carry a different affine than new conversions.
DEFAULT_CKPT = "outputs/robotwin_wm/ee8_slow_s20260924/adjust_bottle_default/adjust_bottle_wm.ckpt"


def _abs_path(p: str) -> Path:                                   # CHANGED (ADDED 2026-09-15)
    return Path(p) if Path(p).is_absolute() else REPO_ROOT / p


def action_affine(ckpt: Path) -> tuple[np.ndarray, np.ndarray]:
    """(scale, offset) of the checkpoint's action LinearNormalizer: normalize = x*scale + offset."""
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["state_dict"]
    scale = sd["normalizer.params_dict.action.scale"].numpy().astype(np.float64)
    offset = sd["normalizer.params_dict.action.offset"].numpy().astype(np.float64)
    assert scale.shape == (ACTION_DIM,) and offset.shape == (ACTION_DIM,), (scale.shape, offset.shape)
    return scale, offset


def open_cache(data_dir: Path, split: str):
    """zarr group, episode starts/ends, and the manifest rows of `split` (order asserted)."""
    register_codecs()
    z = zarr.open(zarr.ZipStore(str(data_dir / split / "cache.zarr.zip"), mode="r"), mode="r")
    ends = z["meta/episode_ends"][:].astype(int)
    starts = np.concatenate([[0], ends[:-1]])
    man = json.load(open(data_dir / "manifest.json"))
    # CHANGED (2026-09-28): manifests without an "idx" field (ab_ee8_slow_s20260924) get their position in the
    # manifest, which is what "idx" equals in ab_ee8_leftcoke; only recorded as selection.json manifest_idx
    for k, e in enumerate(man["episodes"]):
        e.setdefault("idx", k)
    eps = [e for e in man["episodes"] if e["split"] == split]
    assert len(eps) == len(ends), (len(eps), len(ends))
    assert all(int(e["T"]) == int(t) for e, t in zip(eps, ends - starts)), \
        "manifest order != cache order"
    return z, starts, ends, eps


def grasp_frame(actions: np.ndarray) -> int | None:
    """First frame whose gripper command starts to close (None if it never closes)."""
    d = np.diff(actions[:, GRIP])
    idx = np.where(d < -1e-3)[0]
    return int(idx[0]) if len(idx) else None


def red_blob(img: np.ndarray) -> tuple[float, float, int]:
    """Coke-bottle pixels (red dominant): centroid x, y and area. Reporting only."""
    im = img.astype(np.int16)
    m = (im[..., 0] > 120) & (im[..., 0] - im[..., 1] > 60) & (im[..., 0] - im[..., 2] > 60)
    ys, xs = np.nonzero(m)
    if len(xs) < 15:
        return float("nan"), float("nan"), int(len(xs))
    return float(xs.mean()), float(ys.mean()), int(len(xs))


# CHANGED (ADDED 2026-09-15, user: "选择分布更加多样化的起点 ... 只取 30 条轨迹跑 BC"): the
# opposite of the tightest cluster -- farthest-point sampling over (grasp x, grasp y, bottle yaw)
# so a small demo set / test set spreads over the whole start distribution.
def grasp_yaw_deg(q: np.ndarray, q_ref: np.ndarray) -> float:
    """Signed rotation about world z between the grasp orientation and a reference (wxyz)."""
    def rot(q):
        w, x, y, z = q / np.linalg.norm(q)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    R = rot(q) @ rot(q_ref).T
    return float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))


def select_fps(feat: np.ndarray, n: int, allowed: np.ndarray):
    """Farthest-point sampling over already-scaled feature rows, restricted to `allowed` rows;
    starts from the allowed point farthest from the allowed mean (deterministic)."""
    idx = np.nonzero(allowed)[0]
    f = feat[idx]
    picked = [int(np.argmax(np.linalg.norm(f - f.mean(0), axis=1)))]
    d = np.linalg.norm(f - f[picked[0]], axis=1)
    while len(picked) < n:
        j = int(np.argmax(d)); picked.append(j)
        d = np.minimum(d, np.linalg.norm(f - f[j], axis=1))
    return idx[picked]


def select_tightest(xy: np.ndarray, n: int, center: np.ndarray | None):
    """Indices of the n points nearest `center`; center defaults to the point whose n-th nearest
    neighbour (itself included) is nearest, i.e. the centre of the tightest n-cluster."""
    if center is None:
        D = np.linalg.norm(xy[:, None] - xy[None], axis=-1)
        rad = np.sort(D, axis=1)[:, n - 1]
        center = xy[int(np.argmin(rad))]
    d = np.linalg.norm(xy - center, axis=1)
    order = np.argsort(d, kind="stable")[:n]
    return order, np.asarray(center, np.float64), float(d[order].max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data_dir", default=DEFAULT_DATA)
    ap.add_argument("--split", default="train")
    ap.add_argument("--kind", default="plain_success")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--center", default=None, help="x,y in metres (default: tightest n-cluster)")
    ap.add_argument("--wm_ckpt", default=DEFAULT_CKPT, help="source of the action affine")
    ap.add_argument("--out", required=True)
    # CHANGED (ADDED 2026-09-15): diverse selections and disjoint test sets
    ap.add_argument("--select", choices=["tightest", "fps"], default="tightest",
                    help="tightest: the n nearest grasp points; fps: farthest-point sampling over "
                         "(grasp x, grasp y, yaw) for maximum spread")
    ap.add_argument("--yaw_cm_per_deg", type=float, default=0.2,
                    help="fps feature scaling: 1 deg of bottle yaw counts as this many cm")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="selection.json files whose episodes must not be picked (disjoint sets)")
    ap.add_argument("--ref", nargs="*", default=[],
                    help="selection.json files; each picked episode records its distance (cm, "
                         "scaled feature space) to the nearest episode of each ref set")
    ap.add_argument("--selection_only", action="store_true",
                    help="write selection.json only (a TEST set), no dataset")
    args = ap.parse_args()

    data_dir = Path(args.data_dir) if Path(args.data_dir).is_absolute() else REPO_ROOT / args.data_dir
    ckpt = Path(args.wm_ckpt) if Path(args.wm_ckpt).is_absolute() else REPO_ROOT / args.wm_ckpt
    z, starts, ends, eps = open_cache(data_dir, args.split)
    A = z["data/action"][:].astype(np.float64)
    scale, offset = action_affine(ckpt)

    cand = [i for i, e in enumerate(eps) if e["kind"] == args.kind]
    if len(cand) < args.n:
        raise SystemExit(f"only {len(cand)} {args.kind} episodes in {args.split}, need {args.n}")
    g_idx, g_xy, g_q = [], [], []
    for i in cand:
        a = A[starts[i]:ends[i]]
        g = grasp_frame(a)
        if g is None:
            raise SystemExit(f"episode {i} ({eps[i]['src']}) never closes the gripper")
        g_idx.append(g)
        g_xy.append(a[g, :2])
        g_q.append(a[g, 3:7])
    g_xy = np.stack(g_xy); g_q = np.stack(g_q)
    # CHANGED (2026-09-15): yaw relative to the pool's mean orientation (first episode as ref,
    # then re-centred), and the scaled (x cm, y cm, yaw) feature used by fps / --ref distances
    yaw = np.array([grasp_yaw_deg(q, g_q[0]) for q in g_q]); yaw -= np.median(yaw)
    feat = np.column_stack([g_xy * 100.0, yaw * args.yaw_cm_per_deg])
    excluded = set()
    for p in args.exclude:
        excluded |= {int(r["cache_ep"]) for r in json.load(open(_abs_path(p)))["episodes"]}
    allowed = np.array([i not in excluded for i in cand])
    if args.select == "fps":
        order = select_fps(feat, args.n, allowed)
        center = feat[order].mean(0)[:2] / 100.0
        radius = float(np.linalg.norm(feat[order][:, :2] - center * 100.0, axis=1).max() / 100.0)
        print(f"[convert_robotwin] {len(cand)} {args.kind} episodes ({allowed.sum()} allowed); fps picked "
              f"{args.n}: x {g_xy[order,0].min()*100:.1f}..{g_xy[order,0].max()*100:.1f} cm, "
              f"y {g_xy[order,1].min()*100:.1f}..{g_xy[order,1].max()*100:.1f} cm, yaw {yaw[order].min():.0f}..{yaw[order].max():.0f} deg")
    else:
        center = None if args.center is None else np.array([float(v) for v in args.center.split(",")])
        xy_allowed = np.where(allowed[:, None], g_xy, np.inf)
        order, center, radius = select_tightest(xy_allowed, args.n, center)
        print(f"[convert_robotwin] {len(cand)} {args.kind} episodes; centre ({center[0]*100:.2f}, "
              f"{center[1]*100:.2f}) cm, radius of the {args.n} nearest {radius*100:.2f} cm")
    refs = {}
    for p in args.ref:
        rsel = json.load(open(_abs_path(p)))
        ref_eps = {int(r["cache_ep"]) for r in rsel["episodes"]}
        ref_feat = feat[[k for k, i in enumerate(cand) if i in ref_eps]]
        refs[Path(p).parent.name] = ref_feat
    chosen = [cand[k] for k in order]

    # -- build --------------------------------------------------------------------------
    rows, traj_lengths, S, AC, IM = [], [], [], [], []
    for k, i in enumerate(chosen):
        s, e = int(starts[i]), int(ends[i])
        a_raw = A[s:e]
        a_n = a_raw * scale + offset                             # the WM's own affine
        frames = z["data/" + OBS_KEY][s:e]                       # (T,128,128,3) uint8
        T = len(a_raw)
        cx, cy, area = red_blob(frames[0])
        rows.append({"cache_ep": int(i), "manifest_idx": int(eps[i]["idx"]), "src": eps[i]["src"],
                     "T": int(T), "grasp_frame": int(g_idx[order[k]]),
                     "grasp_xy_m": [float(v) for v in g_xy[order[k]]],
                     "yaw_deg": float(yaw[order[k]]),                       # CHANGED (2026-09-15)
                     "dist_to_center_m": float(np.linalg.norm(g_xy[order[k]] - center)),
                     # CHANGED (2026-09-15): nearest-neighbour distance to each --ref set (cm, scaled)
                     "dist_to_ref_cm": {name: float(np.linalg.norm(rf - feat[order[k]], axis=1).min())
                                        for name, rf in refs.items()},
                     "blob_cxcy_px": [cx, cy], "blob_area_px": area})
        if args.selection_only:
            continue
        # obs[t] = (frame[t-1], pose[t-1]); action[t] = pose[t]; t = 1..T-1
        S.append(a_n[:-1].astype(np.float32))
        AC.append(a_n[1:].astype(np.float32))
        IM.append(np.ascontiguousarray(frames[:-1].transpose(0, 3, 1, 2)))   # (T-1,C,H,W)
        traj_lengths.append(T - 1)

    if args.selection_only:                                       # CHANGED (ADDED 2026-09-15)
        out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        bx = np.array([r["blob_cxcy_px"] for r in rows]); gx = np.array([r["grasp_xy_m"] for r in rows]) * 100
        sel = {"n": args.n, "kind": args.kind, "split": args.split, "data_dir": str(data_dir), "select": args.select,
               "center_xy_m": [float(v) for v in center], "radius_m": radius,
               "grasp_xy_cm_range": [[float(gx[:, j].min()), float(gx[:, j].max())] for j in range(2)],
               "yaw_deg_range": [float(min(r["yaw_deg"] for r in rows)), float(max(r["yaw_deg"] for r in rows))],
               "blob_px_range": [[float(np.nanmin(bx[:, j])), float(np.nanmax(bx[:, j]))] for j in range(2)],
               "exclude": args.exclude, "ref": args.ref, "episodes": rows}
        (out / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
        for name in refs:
            d = np.array([r["dist_to_ref_cm"][name] for r in rows])
            print(f"[convert_robotwin]   distance to nearest {name} start: p10/p50/p90 = {np.percentile(d, [10, 50, 90]).round(2)} cm")
        print(f"[convert_robotwin] -> {out}/selection.json (selection only, {len(rows)} episodes)")
        return 0

    traj_lengths = np.asarray(traj_lengths, dtype=np.int64)
    states = np.concatenate(S).astype(np.float32)
    actions = np.concatenate(AC).astype(np.float32)
    images = np.concatenate(IM).astype(np.uint8)
    rewards = np.zeros(len(actions), dtype=np.float32)          # no reward in this domain
    terminals = np.zeros(len(actions), dtype=np.float32)
    terminals[np.cumsum(traj_lengths) - 1] = 1.0

    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "train.npz", traj_lengths=traj_lengths, states=states,
                        actions=actions, rewards=rewards, terminals=terminals, images=images)
    d = states.shape[1]
    np.savez(out / "normalization.npz",
             obs_min=-np.ones(d, np.float32), obs_max=np.ones(d, np.float32),
             action_min=-np.ones(d, np.float32), action_max=np.ones(d, np.float32))

    bx = np.array([r["blob_cxcy_px"] for r in rows]); gx = np.array([r["grasp_xy_m"] for r in rows]) * 100
    sel = {"n": args.n, "kind": args.kind, "split": args.split, "data_dir": str(data_dir), "select": args.select,
           "center_xy_m": [float(v) for v in center], "radius_m": radius,
           "grasp_xy_cm_range": [[float(gx[:, j].min()), float(gx[:, j].max())] for j in range(2)],
           "yaw_deg_range": [float(min(r["yaw_deg"] for r in rows)), float(max(r["yaw_deg"] for r in rows))],   # CHANGED (2026-09-15)
           "exclude": args.exclude, "ref": args.ref,
           "blob_px_range": [[float(np.nanmin(bx[:, j])), float(np.nanmax(bx[:, j]))] for j in range(2)],
           "episodes": rows}
    (out / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    meta = {"n_episodes": int(len(rows)), "total_steps": int(len(actions)),
            "obs_dim": int(d), "action_dim": int(actions.shape[1]),
            "image_shape_chw": list(images.shape[1:]),
            "action_range": [float(actions.min()), float(actions.max())],
            "state_range": [float(states.min()), float(states.max())],
            "normalization": "identity -- data already in [-1,1] under the WM checkpoint affine",
            "wm_ckpt": str(ckpt), "affine_scale": scale.tolist(), "affine_offset": offset.tolist(),
            "alignment": "obs[t]=(frame[t-1],pose[t-1]) action[t]=pose[t], t=1..T-1",
            "selection": "selection.json"}
    (out / "convert_meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"[convert_robotwin] {len(rows)} episodes, {len(actions)} steps, T p10/p50/p90 = "
          f"{np.percentile(traj_lengths, [10, 50, 90])}")
    print(f"[convert_robotwin]   grasp x {gx[:,0].min():.2f}..{gx[:,0].max():.2f} cm, "
          f"y {gx[:,1].min():.2f}..{gx[:,1].max():.2f} cm; blob cx {np.nanmin(bx[:,0]):.1f}..{np.nanmax(bx[:,0]):.1f}, "
          f"cy {np.nanmin(bx[:,1]):.1f}..{np.nanmax(bx[:,1]):.1f} px")
    print(f"[convert_robotwin]   states {states.shape} [{states.min():+.3f},{states.max():+.3f}]  "
          f"actions {actions.shape} [{actions.min():+.3f},{actions.max():+.3f}]  images {images.shape}")
    print(f"[convert_robotwin] -> {out}/train.npz normalization.npz selection.json convert_meta.json")
    if actions.min() < -1.001 or actions.max() > 1.001:
        print("[convert_robotwin] WARNING: actions leave [-1,1] under the checkpoint affine")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
