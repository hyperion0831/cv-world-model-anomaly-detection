"""Build the IWS world-model dataset of a YAM end-effector-control collection.

    python scripts/data_collection/build_yam_iws_dataset.py -i data/rope/rope_v2_scene -o data/yam/rope_v2_iws

Input (-i, read only, repeatable): a directory with ``episode_<i>.hdf5`` (the output of
``collect_real_yam.py --ctrl ee`` or its scene-only export), a directory of ``.zip`` files holding
such a collection (e.g. the parts Google Drive splits a shared folder into), or one such ``.zip``.
Zip members are read straight from the archive into memory, so nothing is unpacked to disk.

Output:
    <out>/train/cache.zarr       frames + reached fingertip xyz; RealYamDataset opens it in place
    <out>/train/cache.zarr.zip   the same arrays in one file, for copying (--no_zip to skip)
    <out>/val/...
    <out>/manifest.json          split, condition and source of every episode, conventions, checks

What is stored is defined in interactive_world_sim/real_world/yam/iws_data.py: the frames of one
static camera, and the action = the xyz the two fingertips ACTUALLY reached (obs/ee_actual_task,
6 numbers, task frame). The teleop commands are never read. Every episode is checked: that xyz
is the forward kinematics of the measured joints, the grippers stay closed and the gripper
orientation stays fixed; a file that fails stops the build.

Split: a condition (rope layout x gripper mode) is recorded as one continuous run that is cut
every ``total_steps``, so neighbouring episodes of a run are 0.1 s apart and a randomly drawn
episode would be held out next to its own continuation. Held out are therefore the last
``--val_per_run`` episodes of every run (a run = consecutive episode ids with the same
``condition``): every condition is in the validation set, and each held-out block touches the
training data on one side only.
"""

import glob
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from typing import Dict, List, Optional, Tuple

import click
import h5py
import numpy as np
import zarr

from interactive_world_sim.real_world.yam.iws_data import (
    ACTION_KEY,
    ACTION_MODE,
    ACTION_NAMES,
    CACHE_FORMAT,
    COMMANDED_KEYS,
    SCENE_CAMERA,
    fit_image,
    parse_crop,
    read_achieved_xyz,
)
from interactive_world_sim.utils.imagecodecs_numcodecs import Jpeg2k, register_codecs

register_codecs()

EPISODE_RE = re.compile(r"(?:^|/)episode_(\d+)\.hdf5$")
JPEG2K_LEVEL = 50  # as RealAlohaDataset
# the task frame and the fixed settings of the end-effector control, as recorded in every episode
TASK_ATTRS = ("world_T_task", "ee_box_task", "table_z_local", "ee_orientation")
Source = Tuple[str, Optional[str]]  # (hdf5 path, None) or (zip path, member name)


# --------------------------------------------------------------------------------- inputs
def index_episodes(inputs: List[str]) -> Dict[int, Source]:
    """episode id -> where its hdf5 is, over all inputs. An id found twice is an error."""
    found: Dict[int, Source] = {}

    def add(eid: int, src: Source) -> None:
        if eid in found:
            raise click.UsageError(f"episode {eid} is in both {found[eid]} and {src}")
        found[eid] = src

    def add_zip(path: str) -> None:
        with zipfile.ZipFile(path) as zf:
            for name in zf.namelist():
                m = EPISODE_RE.search(name)
                if m:
                    add(int(m.group(1)), (path, name))

    for inp in inputs:
        if os.path.isfile(inp) and inp.endswith(".zip"):
            add_zip(inp)
        elif os.path.isdir(inp):
            for path in sorted(glob.glob(os.path.join(inp, "episode_*.hdf5"))):
                add(int(EPISODE_RE.search(path).group(1)), (path, None))
            for path in sorted(glob.glob(os.path.join(inp, "*.zip"))):
                add_zip(path)
        else:
            raise click.UsageError(f"{inp}: not a directory or a .zip")
    if not found:
        raise click.UsageError(f"no episode_<i>.hdf5 in {inputs}")
    return found


def parse_ids(spec: str) -> List[int]:
    """'0-9,20' -> [0..9, 20]"""
    out: List[int] = []
    for part in spec.split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


# -------------------------------------------------------------------------------- convert
def convert_one(eid: int, src: Source, camera: str, crop_spec: str, res: int, tmp_dir: str) -> dict:
    """One episode -> <tmp_dir>/ep_<id>.npz (resized frames + reached xyz); returns its summary."""
    path, member = src
    if member is None:
        f = h5py.File(path, "r")
    else:
        with zipfile.ZipFile(path) as zf:
            f = h5py.File(io.BytesIO(zf.read(member)), "r")
    with f:
        try:
            xyz, checks = read_achieved_xyz(f)
        except ValueError as err:
            raise ValueError(f"episode {eid} ({path if member is None else member}): {err}") from None
        images = f[f"obs/images/{camera}"]
        n_steps = int(images.shape[0])
        ts = f["timestamp"][()].astype(np.float64)
        if not (len(ts) == n_steps == len(xyz)):
            raise ValueError(f"episode {eid}: {n_steps} frames, {len(ts)} timestamps, {len(xyz)} actions")
        height, width = (int(v) for v in images.shape[1:3])
        crop = parse_crop(crop_spec, height, width)
        frames = np.stack([fit_image(img, crop, res) for img in images[()]])
        stem = "obs/images/" + (camera[: -len("_color")] if camera.endswith("_color") else camera)
        cam_ts = f[f"{stem}_timestamp"][()].astype(np.float64) if f"{stem}_timestamp" in f else ts

        def first(key: str) -> Optional[list]:  # the rig is fixed within an episode: step 0 stands for all
            return f[key][0].tolist() if key in f else None

        summary = {
            "id": eid,
            "T": n_steps,
            "source": path if member is None else f"{path}::{member}",
            "src_hw": [height, width],
            "crop": list(crop),
            "frequency": float(f.attrs["frequency"]) if "frequency" in f.attrs else None,
            "dt_max": float(np.diff(ts).max()) if n_steps > 1 else 0.0,
            "camera_lag_max": float((ts - cam_ts).max()),
            "world_T_base": first("obs/world_t_robot_base"),
            "camera_K": first(f"{stem}_intrinsics"),
            "cam_T_world": first(f"{stem}_extrinsics"),
            "condition": str(f.attrs["condition"]) if "condition" in f.attrs else None,
            "task_frame": {k: json.loads(f.attrs[k]) for k in TASK_ATTRS},
            "checks": checks,
            "xyz_min": xyz.min(axis=0).tolist(),
            "xyz_max": xyz.max(axis=0).tolist(),
        }
    np.savez(os.path.join(tmp_dir, f"ep_{eid}.npz"), frames=frames, timestamp=ts, camera_timestamp=cam_ts,
             **{ACTION_KEY: xyz})
    return summary


# ---------------------------------------------------------------------------------- split
def choose_val_episodes(conditions: Dict[int, Optional[str]], per_run: int) -> List[int]:
    """Held-out episode ids (see the module docstring). ``conditions``: episode id -> condition."""
    if per_run < 1:
        raise click.UsageError("--val_per_run must be at least 1")
    ids = sorted(conditions)
    unlabeled = [e for e in ids if not conditions[e]]
    if unlabeled:
        raise click.UsageError(f"episodes {unlabeled[:10]} carry no `condition` attribute "
                               "(collect_real_yam.py --per_condition writes it)")
    runs: List[List[int]] = []
    for e in ids:
        if runs and conditions[runs[-1][-1]] == conditions[e]:
            runs[-1].append(e)
        else:
            runs.append([e])
    short = [f"{r[0]}..{r[-1]}" for r in runs if len(r) <= per_run]
    if short:
        raise click.UsageError(f"runs {short} have {per_run} episodes or fewer: none would be left to train on")
    return sorted(e for r in runs for e in r[-per_run:])


# --------------------------------------------------------------------------------- write
def write_split(split_dir: str, eids: List[int], lengths: Dict[int, int], tmp_dir: str, camera: str, res: int,
                attrs: dict, make_zip: bool, threads: int) -> dict:
    """<split_dir>/cache.zarr (+ .zip) from the per-episode npz files, episodes in id order."""
    os.makedirs(split_dir, exist_ok=True)
    dir_path = os.path.join(split_dir, "cache.zarr")
    store = zarr.DirectoryStore(dir_path)
    root = zarr.group(store=store, overwrite=True)
    root.attrs.update(attrs)
    data, meta = root.create_group("data"), root.create_group("meta")
    ends = np.cumsum([lengths[e] for e in eids]).astype(np.int64)
    starts = ends - np.array([lengths[e] for e in eids])
    n_steps = int(ends[-1])
    meta.array("episode_ends", ends, dtype=np.int64, compressor=None)
    meta.array("episode_ids", np.array(eids, dtype=np.int64), dtype=np.int64, compressor=None)
    img = data.require_dataset(camera, shape=(n_steps, res, res, 3), chunks=(1, res, res, 3),
                               compressor=Jpeg2k(level=JPEG2K_LEVEL), dtype=np.uint8)
    low_keys = (ACTION_KEY, "timestamp", "camera_timestamp")

    def put(k: int) -> Tuple[dict, List[float]]:
        with np.load(os.path.join(tmp_dir, f"ep_{eids[k]}.npz")) as z:
            frames = z["frames"]
            img[starts[k]:ends[k]] = frames
            # what the codec costs: PSNR of every 20th stored frame against the frame handed to it
            psnr = []
            for t in range(0, len(frames), 20):
                mse = np.mean((img[starts[k] + t].astype(np.float32) - frames[t].astype(np.float32)) ** 2)
                psnr.append(99.0 if mse < 1e-9 else float(10 * np.log10(255.0**2 / mse)))
            return {key: z[key] for key in low_keys}, psnr

    with ThreadPoolExecutor(threads) as ex:
        results = list(ex.map(put, range(len(eids))))
    for key in low_keys:
        arr = np.concatenate([r[0][key] for r in results], axis=0)
        assert arr.shape[0] == n_steps, (key, arr.shape, n_steps)
        data.array(name=key, data=arr, shape=arr.shape, chunks=arr.shape, compressor=None, dtype=arr.dtype)
    psnr = np.concatenate([r[1] for r in results])
    out = {
        "episodes": len(eids),
        "steps": n_steps,
        "jpeg2k_psnr_db": {"min": round(float(psnr.min()), 2), "median": round(float(np.median(psnr)), 2)},
    }
    if make_zip:
        zip_path = dir_path + ".zip"
        if os.path.exists(zip_path):
            os.remove(zip_path)
        with zarr.ZipStore(zip_path, mode="w") as zip_store:
            zarr.copy_store(store, zip_store)
        md5 = hashlib.md5()
        with open(zip_path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                md5.update(chunk)
        out["zip"] = {"md5": md5.hexdigest(), "bytes": os.path.getsize(zip_path)}
    return out


def _git_state() -> dict:
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=here,
                                    capture_output=True, text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


@click.command()
@click.option("--input", "-i", "inputs", required=True, multiple=True, help="Collection dir, dir of zips, or a zip.")
@click.option("--output", "-o", "output_dir", required=True, help="Dataset dir to create (dataset.dataset_dir).")
@click.option("--camera", default=SCENE_CAMERA, show_default=True, help="Image dataset under obs/images.")
@click.option("--res", default=128, show_default=True, type=int, help="Model resolution (dataset.resolution).")
@click.option("--crop", default="full", show_default=True, help="full | center | x0,y0,x1,y1 (source pixels).")
@click.option("--val_per_run", default=2, show_default=True, type=int,
              help="Held out: the last N episodes of every run of one condition.")
@click.option("--episodes", default=None, help="Only these ids, e.g. 0-49,100 (default: all).")
@click.option("--workers", "-j", default=8, show_default=True, type=int)
@click.option("--zip/--no_zip", "make_zip", default=True, help="Also write cache.zarr.zip next to cache.zarr.")
@click.option("--overwrite", is_flag=True, help="Replace <out>/train, <out>/val and <out>/manifest.json.")
def main(inputs: Tuple[str, ...], output_dir: str, camera: str, res: int, crop: str, val_per_run: int,
         episodes: Optional[str], workers: int, make_zip: bool, overwrite: bool) -> None:
    t0 = time.time()
    sources = index_episodes(list(inputs))
    if episodes:
        want = parse_ids(episodes)
        missing = [e for e in want if e not in sources]
        if missing:
            raise click.UsageError(f"episodes {missing} are not in the input")
        sources = {e: sources[e] for e in want}
    ids = sorted(sources)
    gaps = sorted(set(range(ids[0], ids[-1] + 1)) - set(ids))
    print(f"{len(ids)} episodes ({ids[0]}..{ids[-1]}" + (f", missing {gaps}" if gaps else "") + ")")

    targets = [os.path.join(output_dir, name) for name in ("train", "val", "manifest.json")]
    existing = [t for t in targets if os.path.exists(t)]
    if existing and not overwrite:
        raise click.UsageError(f"{existing} exist; pass --overwrite to replace them")
    for t in existing:
        if os.path.isdir(t):
            shutil.rmtree(t)
        else:
            os.remove(t)
    os.makedirs(output_dir, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".build_", dir=output_dir) as tmp_dir:
        summaries: Dict[int, dict] = {}
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(convert_one, e, sources[e], camera, crop, res, tmp_dir) for e in ids]
            for fut in as_completed(futs):
                s = fut.result()
                summaries[s["id"]] = s
                if len(summaries) % 50 == 0 or len(summaries) == len(ids):
                    print(f"  converted {len(summaries)}/{len(ids)} ({time.time() - t0:.0f} s)", flush=True)

        ref = summaries[ids[0]]
        for key in ("src_hw", "crop", "frequency", "world_T_base", "camera_K", "cam_T_world", "task_frame"):
            moved = [e for e in ids if summaries[e][key] != ref[key]]
            if moved:
                raise click.ClickException(f"{key} of episodes {moved[:10]}... differs from episode {ids[0]}: "
                                           "the rig changed inside this collection, convert the parts separately")
        lengths = {e: summaries[e]["T"] for e in ids}
        val_ids = choose_val_episodes({e: summaries[e]["condition"] for e in ids}, val_per_run)
        split_of = {e: ("val" if e in set(val_ids) else "train") for e in ids}
        attrs = {
            "format": CACHE_FORMAT,
            "camera": camera,
            "image": {"src_hw": ref["src_hw"], "crop": ref["crop"], "res": res},
            "arms": ["right", "left"],
            "action": {"mode": ACTION_MODE, "names": ACTION_NAMES},
        }
        counts = {}
        for split in ("train", "val"):
            eids = [e for e in ids if split_of[e] == split]
            counts[split] = write_split(os.path.join(output_dir, split), eids, lengths, tmp_dir, camera, res,
                                        dict(attrs, split=split), make_zip, max(workers, 1))
            print(f"  {split}: {counts[split]}", flush=True)

    manifest = {
        "format": CACHE_FORMAT,
        "built": time.strftime("%Y-%m-%d %H:%M:%S"),
        "builder": "scripts/data_collection/build_yam_iws_dataset.py",
        "git": _git_state(),
        "inputs": [os.path.abspath(i) for i in inputs],
        "camera": camera,
        "image": {"src_hw": ref["src_hw"], "crop_spec": crop, "crop_xyxy": ref["crop"], "res": res,
                  "resize": "cv2.INTER_AREA", "codec": f"JPEG 2000, level {JPEG2K_LEVEL}"},
        "frequency_hz": ref["frequency"],
        "arms": {"arm0": "right follower", "arm1": "left follower"},
        "action": {
            "mode": ACTION_MODE,
            "names": ACTION_NAMES,
            "unit": "m",
            "source": f"obs/{ACTION_KEY}: grasp_site (fingertip centre) of each arm, forward kinematics of the "
                      "measured follower joints",
            "frame": "task frame: origin midway between the arm bases on the table surface, x forward, "
                     "y toward arm 0, z up (height above the table)",
            "never_read": list(COMMANDED_KEYS),
            "reached_range_all_episodes": {
                "min": np.min([summaries[e]["xyz_min"] for e in ids], axis=0).tolist(),
                "max": np.max([summaries[e]["xyz_max"] for e in ids], axis=0).tolist(),
            },
        },
        "task_frame": ref["task_frame"],
        "calibration": {"world_T_base": ref["world_T_base"], "camera_K": ref["camera_K"],
                        "cam_T_world": ref["cam_T_world"]},
        "split": {"rule": "the last val_per_run episodes of every run of consecutive episodes with one condition",
                  "val_per_run": val_per_run, "val_episodes": val_ids},
        "counts": counts,
        "checks": {"dt_max_s": max(s["dt_max"] for s in summaries.values()),
                   "camera_lag_max_s": max(s["camera_lag_max"] for s in summaries.values()),
                   **{k: max(s["checks"][k] for s in summaries.values()) for k in ref["checks"]}},
        "episodes": [{"id": e, "split": split_of[e], "T": lengths[e], "condition": summaries[e]["condition"],
                      "source": summaries[e]["source"]} for e in ids],
    }
    with open(os.path.join(output_dir, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    print(f"done in {time.time() - t0:.0f} s: {output_dir} "
          f"(train {counts['train']['episodes']} episodes / {counts['train']['steps']} steps, "
          f"val {counts['val']['episodes']} / {counts['val']['steps']})")


if __name__ == "__main__":
    main()
