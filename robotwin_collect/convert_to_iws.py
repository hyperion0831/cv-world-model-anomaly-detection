#!/usr/bin/env python
"""Convert RoboTwin 2.0 `adjust_bottle` episodes into the IWS world-model schema.

Reads BOTH RoboTwin on-disk layouts (auto-detected per file):

  XPolicyLab (RoboTwin main since 2026-08-06):
      /state/{left,right}_{arm_joint_states(6), ee_joint_states(1), ee_poses(7)}
      /vision/cam_head/colors        (T,) JPEG bytes  -- rgb[:-1], SAME frame as /state
  legacy (HF *_clean_50 / *_randomized_500 zips):
      /joint_action/{left_arm, left_gripper, right_arm, right_gripper, vector(14)}
      /endpose/{left_endpose(7), right_endpose(7)}
      /observation/head_camera/rgb   (T,) JPEG bytes

and writes one IWS episode per input file:

      /action                     (T,14) float32   [qL1..6, gL | qR1..6, gR]
      /obs/joint_pos              (T,14) float32   == /action (Phase 0)
      /obs/ee_pos                 (T,2,4,4) float32  world-frame EE mats (arm0=left)
      /obs/images/head_camera     (T,128,128,3) uint8 RGB, chunks (1,128,128,3)

Semantics (Phase 0): the 14-d action is the COMMANDED PD drive target RoboTwin
records (measured qpos is not in the stock files; it leads the achieved state by
~1 frame / 60 ms, r=0.94). This is stamped in the root attrs so a checkpoint's
provenance can always be audited:

      action_semantics = "commanded_drive_target"     (Phase 1+: "measured_qpos")

Alignment: frame[i] and action[i] come from the SAME RoboTwin pkl frame
(XPolicyLab pairs colors[i] with /state[i], both frames[:-1]; legacy stores all
frames colocated), matching the IWS colocated/INBOUND convention.

Images: JPEG decoded with cv2.imdecode -> already RGB (RoboTwin encodes the RGB
array directly; do NOT cvtColor) -> center-crop to square -> INTER_AREA resize
to --resolution, i.e. the exact preprocessing of the PushT collector.

Usage:
    python robotwin_collect/convert_to_iws.py \
        --src "data/robotwin_raw/demo_clean/**/*.hdf5" \
              "data/robotwin_raw/clean_50/**/*.hdf5" \
        --out data/robotwin/adjust_bottle --val_n 4
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import cv2
import h5py
import numpy as np

CONVERTER_VERSION = "robotwin_to_iws_v1"
RES_DEFAULT = 128


# ---------------------------------------------------------------- geometry --
def pose7_to_mat(p7: np.ndarray) -> np.ndarray:
    """[x,y,z,qw,qx,qy,qz] (transforms3d order) -> (4,4) homogeneous matrix."""
    x, y, z, w, qx, qy, qz = [float(v) for v in p7]
    n = w * w + qx * qx + qy * qy + qz * qz
    s = 0.0 if n < 1e-12 else 2.0 / n
    wx, wy, wz = s * w * qx, s * w * qy, s * w * qz
    xx, xy, xz = s * qx * qx, s * qx * qy, s * qx * qz
    yy, yz, zz = s * qy * qy, s * qy * qz, s * qz * qz
    m = np.eye(4, dtype=np.float32)
    m[:3, :3] = [
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ]
    m[:3, 3] = [x, y, z]
    return m


def decode_frames(ds, resolution: int, stride: int = 1) -> np.ndarray:
    """(T,) JPEG bytes -> (T,res,res,3) uint8 RGB (full frame + INTER_AREA).

    CHANGED (2026-08-22): this used to centre-crop to a square before resizing.
    On adjust_bottle that threw away 40 px on each side of the 320x240 head
    camera -- 25% of the horizontal FOV, and exactly where the end of the
    episode happens. Measured over 5 episodes: the bottle fell partly outside
    the crop window in 17-23% of frames and was cut away entirely in the worst
    ones. The whole frame is kept now and squeezed anisotropically into the
    square the model wants. The aspect distortion is a fixed, consistent
    transform the dynamics simply learns; cropped-away pixels are gone for good.
    """
    keep = list(range(0, len(ds), stride))          # CHANGED: --stride support
    out = np.empty((len(keep), resolution, resolution, 3), np.uint8)
    for o, i in enumerate(keep):
        buf = np.frombuffer(ds[i], np.uint8)
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)  # returns the stored RGB as-is
        if img is None:
            raise ValueError(f"JPEG decode failed at frame {i}")
        if img.shape[:2] != (resolution, resolution):
            img = cv2.resize(img, (resolution, resolution),
                             interpolation=cv2.INTER_AREA)
        out[o] = img
    return out


# ------------------------------------------------------------ two readers --
def read_xpolicylab(f: h5py.File, cam: str, resolution: int, stride: int = 1) -> dict:
    """RoboTwin-main layout: /state + /vision/cam_head/colors (both frames[:-1])."""
    st = f["state"]
    action = np.concatenate(
        [st["left_arm_joint_states"][()], st["left_ee_joint_states"][()],
         st["right_arm_joint_states"][()], st["right_ee_joint_states"][()]],
        axis=1).astype(np.float32)                                   # (T,14)
    lee = st["left_ee_poses"][()]
    ree = st["right_ee_poses"][()]
    ee = np.stack(
        [np.stack([pose7_to_mat(p) for p in lee]),
         np.stack([pose7_to_mat(p) for p in ree])], axis=1)          # (T,2,4,4)
    frames = decode_frames(f[f"vision/{cam}/colors"], resolution, stride)
    freq = int(f["additional_info/frequency"][()]) \
        if "additional_info/frequency" in f else -1
    return dict(action=action[::stride], ee_pos=ee.astype(np.float32)[::stride],
                frames=frames, frequency=freq, source_format="xpolicylab")


def read_legacy(f: h5py.File, cam: str, resolution: int, stride: int = 1) -> dict:
    """HF legacy layout: /joint_action + /endpose + /observation/<cam>/rgb."""
    ja = f["joint_action"]
    action = ja["vector"][()].astype(np.float32)                     # (T,14)
    ep = f["endpose"]
    ee = np.stack(
        [np.stack([pose7_to_mat(p) for p in ep["left_endpose"][()]]),
         np.stack([pose7_to_mat(p) for p in ep["right_endpose"][()]])],
        axis=1)                                                      # (T,2,4,4)
    legacy_cam = {"cam_head": "head_camera", "cam_third_view": "front_camera",
                  "cam_left_wrist": "left_camera",
                  "cam_right_wrist": "right_camera"}.get(cam, cam)
    frames = decode_frames(f[f"observation/{legacy_cam}/rgb"], resolution, stride)
    return dict(action=action[::stride], ee_pos=ee.astype(np.float32)[::stride],
                frames=frames, frequency=-1, source_format="legacy")


def read_episode(path: str, cam: str, resolution: int, stride: int = 1) -> dict:
    with h5py.File(path, "r") as f:
        if "vision" in f:
            ep = read_xpolicylab(f, cam, resolution, stride)
        elif "observation" in f:
            ep = read_legacy(f, cam, resolution, stride)
        else:
            raise ValueError(f"{path}: neither XPolicyLab nor legacy layout")
    T = ep["action"].shape[0]
    for k, n in (("frames", ep["frames"].shape[0]),
                 ("ee_pos", ep["ee_pos"].shape[0])):
        if n != T:
            raise ValueError(f"{path}: {k} length {n} != action length {T}")
    if not np.isfinite(ep["action"]).all():
        raise ValueError(f"{path}: non-finite action values")
    ep["source_file"] = path
    ep["stride"] = stride
    return ep


# ------------------------------------------------------------------ writer --
def write_iws_episode(ep: dict, out_path: Path, cam_key: str) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    res = ep["frames"].shape[1]
    with h5py.File(out_path, "w") as f:
        f.create_dataset("action", data=ep["action"], dtype=np.float32)
        obs = f.create_group("obs")
        obs.create_dataset("joint_pos", data=ep["action"], dtype=np.float32)
        obs.create_dataset("ee_pos", data=ep["ee_pos"], dtype=np.float32)
        img = obs.create_group("images")
        img.create_dataset(cam_key, data=ep["frames"], dtype=np.uint8,
                           chunks=(1, res, res, 3))
        f.attrs["action_semantics"] = "commanded_drive_target"
        f.attrs["action_layout"] = "qL1..6,gL,qR1..6,gR"
        f.attrs["source_format"] = ep["source_format"]
        f.attrs["source_file"] = ep["source_file"]
        f.attrs["frequency"] = ep["frequency"]      # RoboTwin save_freq (sim steps/frame)
        f.attrs["stride"] = ep.get("stride", 1)     # CHANGED: frames kept every `stride`
        f.attrs["converter_version"] = CONVERTER_VERSION


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", nargs="+", required=True,
                    help="glob(s) of RoboTwin episode hdf5 files (recursive ** ok)")
    ap.add_argument("--out", required=True,
                    help="output dataset dir (train/ + val/ created inside)")
    ap.add_argument("--cam", default="cam_head",
                    help="XPolicyLab camera group (legacy name auto-mapped)")
    ap.add_argument("--cam_key", default="head_camera",
                    help="obs/images/<key> name in the output")
    ap.add_argument("--resolution", type=int, default=RES_DEFAULT)
    ap.add_argument("--val_n", type=int, default=4,
                    help="last N episodes (sorted order) -> val/")
    ap.add_argument("--limit", type=int, default=None,
                    help="convert at most N episodes (smoke)")
    ap.add_argument("--stride", type=int, default=1,
                    help="keep every k-th frame AND action (e.g. 5: 50 Hz -> 10 Hz)")
    ap.add_argument("--shard", default=None,
                    help="'i/n': convert only paths[i::n] (parallel shards; give each its own --out)")
    args = ap.parse_args()

    paths: list[str] = []
    for pat in args.src:
        paths.extend(sorted(glob.glob(pat, recursive=True)))
    paths = [p for p in paths if p.endswith(".hdf5")]
    if not paths:
        raise SystemExit(f"no episodes matched {args.src}")
    if args.limit:
        paths = paths[: args.limit]
    if args.shard:                                   # CHANGED: parallel shards
        i, n = (int(v) for v in args.shard.split("/"))
        paths = paths[i::n]
        if not paths:
            raise SystemExit(f"shard {args.shard}: no paths")
    if args.val_n >= len(paths):
        raise SystemExit(f"--val_n {args.val_n} >= n_episodes {len(paths)}")

    out = Path(args.out)
    manifest = {"converter_version": CONVERTER_VERSION, "cam": args.cam,
                "resolution": args.resolution, "stride": args.stride, "episodes": []}
    n_train = n_val = 0
    n_skipped = 0
    for i, p in enumerate(paths):
        split = "val" if i >= len(paths) - args.val_n else "train"
        idx = n_val if split == "val" else n_train
        # CHANGED: tolerate unreadable files (e.g. an episode still being written
        # by a live collector) -- skip with a warning instead of aborting the run.
        try:
            ep = read_episode(p, args.cam, args.resolution, args.stride)
        except Exception as e:  # noqa: BLE001
            n_skipped += 1
            print(f"[WARN] skipping {p}: {type(e).__name__}: {e}", flush=True)
            continue
        write_iws_episode(ep, out / split / f"episode_{idx}.hdf5", args.cam_key)
        manifest["episodes"].append(
            {"src": p, "split": split, "idx": idx,
             "T": int(ep["action"].shape[0]), "format": ep["source_format"]})
        if split == "val":
            n_val += 1
        else:
            n_train += 1
        print(f"[{i + 1}/{len(paths)}] {split}/episode_{idx}.hdf5  "
              f"T={ep['action'].shape[0]}  ({ep['source_format']})", flush=True)

    (out / "convert_manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"done: {n_train} train / {n_val} val -> {out}  (skipped {n_skipped})")


if __name__ == "__main__":
    main()
