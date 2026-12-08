"""Export a YAM collection to a scene-camera-only copy (for upload / training).

    python scripts/data_collection/export_yam_scene_only.py \
        -i data/yam/rope_routing_play -o data/yam/rope_routing_play_scene

Per episode it keeps every low-dim dataset unchanged, keeps only the static scene camera
(``obs/images/camera_0_*``; the wrist cameras are dropped), stores the images losslessly with
gzip level 1 (one chunk per frame, readable by plain h5py), and adds
``bimanual_push_action`` (T, 4): the world-frame xy of both grippers as computed by
``env/expert_action.py`` (arm 0 = right follower, arm 1 = left follower, both through
``world_t_robot_base[:, 0]``). Every written array is read back and compared with the source.
The source directory is never modified.
"""

import glob
import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed

import click
import h5py
import numpy as np

SCENE = "obs/images/camera_0_"
WRIST_PREFIXES = ("obs/images/camera_1_", "obs/images/camera_2_")


def bimanual_push_action(ee_pos: np.ndarray, world_t_robot_base: np.ndarray) -> np.ndarray:
    base = world_t_robot_base[:, 0]  # (T, 4, 4): arm 0's base, as in env/expert_action.py
    out = []
    for sl in (slice(0, 3), slice(7, 10)):
        p = np.concatenate([ee_pos[:, sl], np.ones((len(ee_pos), 1))], axis=1)
        out.append(np.einsum("tij,tj->ti", base, p)[:, :2])
    return np.concatenate(out, axis=1).astype(np.float32)


def _json_attr(v, fallback):
    try:
        return json.loads(v)
    except (TypeError, ValueError):
        return fallback


def export_one(src_path: str, dst_path: str) -> dict:
    tmp = dst_path + ".tmp"
    written = {}
    with h5py.File(src_path, "r") as src, h5py.File(tmp, "w") as dst:
        names = []
        src.visititems(lambda n, o: names.append(n) if isinstance(o, h5py.Dataset) else None)
        for n in names:
            if n.startswith(WRIST_PREFIXES):
                continue
            data = src[n][()]
            if n == SCENE + "color":
                dst.create_dataset(n, data=data, chunks=(1,) + data.shape[1:],
                                   compression="gzip", compression_opts=1)
            else:
                dst.create_dataset(n, data=data)
            written[n] = data
        act = bimanual_push_action(src["obs/ee_pos"][()], src["obs/world_t_robot_base"][()])
        d = dst.create_dataset("bimanual_push_action", data=act)
        d.attrs["convention"] = ("world (calibration board) frame xy [m] of [arm0 = right follower, "
                                 "arm1 = left follower] grippers, both via world_t_robot_base[0] "
                                 "(env/expert_action.py)")
        written["bimanual_push_action"] = act

        for k, v in src.attrs.items():
            dst.attrs[k] = v
        names_attr = _json_attr(src.attrs.get("camera_names"), [])
        serials = _json_attr(src.attrs.get("camera_serials"), [])
        dist = _json_attr(src.attrs.get("camera_dist_coeffs"), None)
        if not names_attr or not serials or dist is None:
            raise RuntimeError(f"{src_path}: camera attrs missing")
        dst.attrs["camera_names"] = json.dumps(names_attr[:1])
        dst.attrs["camera_serials"] = json.dumps(serials[:1])
        dst.attrs["camera_dist_coeffs"] = json.dumps(dist[:1])
        dst.attrs["export"] = json.dumps({
            "source": os.path.abspath(src_path),
            "kept_cameras": "camera_0 = scene_0 (static D435i); wrist cameras dropped",
            "image_compression": "gzip level 1, lossless, chunk = 1 frame",
            "added": "bimanual_push_action",
        })
    # verify: read everything back and compare with the source arrays
    with h5py.File(tmp, "r") as chk:
        for n, data in written.items():
            if not np.array_equal(chk[n][()], data):
                raise RuntimeError(f"{dst_path}: {n} differs after write")
        if any(k.startswith(("camera_1", "camera_2")) for k in chk["obs/images"].keys()):
            raise RuntimeError(f"{dst_path}: wrist camera left in the export")
        steps = int(chk["timestamp"].shape[0])
    os.replace(tmp, dst_path)
    return {"episode": os.path.basename(src_path), "steps": steps, "bytes": os.path.getsize(dst_path)}


@click.command()
@click.option("--input_dir", "-i", required=True)
@click.option("--output_dir", "-o", required=True)
@click.option("--workers", "-j", default=12, type=int)
@click.option("--videos/--no_videos", default=True, help="Also copy the scene camera mp4s.")
def main(input_dir: str, output_dir: str, workers: int, videos: bool) -> None:
    if os.path.abspath(input_dir) == os.path.abspath(output_dir):
        raise click.UsageError("output_dir must differ from input_dir")
    os.makedirs(output_dir, exist_ok=True)
    srcs = sorted(glob.glob(os.path.join(input_dir, "episode_*.hdf5")),
                  key=lambda p: int(p.rsplit("_", 1)[1][:-5]))
    todo = [p for p in srcs if not os.path.exists(os.path.join(output_dir, os.path.basename(p)))]
    print(f"{len(srcs)} episodes, {len(todo)} to export with {workers} workers")
    done = 0
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(export_one, p, os.path.join(output_dir, os.path.basename(p))): p for p in todo}
        for f in as_completed(futs):
            f.result()
            done += 1
            if done % 50 == 0 or done == len(todo):
                print(f"  {done}/{len(todo)}", flush=True)
    for extra in ("session_log.jsonl",):
        if os.path.exists(os.path.join(input_dir, extra)):
            shutil.copy2(os.path.join(input_dir, extra), output_dir)
    if videos:
        for p in srcs:
            eid = p.rsplit("_", 1)[1][:-5]
            mp4 = os.path.join(input_dir, "videos", eid, "0.mp4")
            if os.path.exists(mp4):
                os.makedirs(os.path.join(output_dir, "videos", eid), exist_ok=True)
                shutil.copy2(mp4, os.path.join(output_dir, "videos", eid, "0.mp4"))
    print("done")


if __name__ == "__main__":
    main()
