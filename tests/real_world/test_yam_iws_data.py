"""YAM recordings -> IWS training data (no hardware, no GPU): synthetic end-effector-control
episodes in the collector's hdf5 layout go through the cache builder and RealYamDataset."""

import importlib.util
import json
import os
import shutil
import sys
import zipfile
from dataclasses import asdict
from typing import Dict

import click
import h5py
import numpy as np
import pytest
from click.testing import CliRunner
from omegaconf import OmegaConf
from scipy.spatial.transform import Rotation as Rot

from interactive_world_sim.real_world.yam import iws_data
from interactive_world_sim.real_world.yam.rig import SIDES, EEControl

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
H, W, RES = 48, 64, 32
EE = EEControl()


def _builder():
    name = "build_yam_iws_dataset"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(REPO, "scripts", "data_collection", "build_yam_iws_dataset.py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module  # the worker processes unpickle convert_one by this name
        spec.loader.exec_module(module)
    return sys.modules[name]


def _write_episode(path: str, eid: int, n_steps: int, condition: str = "top/in-in",
                   commands: str = "as_recorded") -> Dict[str, np.ndarray]:
    """One episode in the layout of ``collect_real_yam.py --ctrl ee``. Returns what a conversion
    must reproduce: ``xyz`` (T, 6) reached fingertip positions in the task frame, and the frames."""
    rng = np.random.default_rng(1000 + eid)
    world_t_base = np.stack([np.eye(4), np.eye(4)])
    world_t_base[0, :3, :3] = Rot.from_euler("z", 20, degrees=True).as_matrix()
    world_t_base[0, :3, 3] = [0.1, -0.3, 0.02]
    world_t_base[1, :3, :3] = Rot.from_euler("z", -160, degrees=True).as_matrix()
    world_t_base[1, :3, 3] = [0.5, 0.3, 0.0]
    joint_pos = rng.uniform(-1.5, 1.5, size=(n_steps, 14))
    joint_pos[:, 6::7] = rng.uniform(0.0, 0.01, size=(n_steps, 2))  # grippers locked closed
    xyz = np.zeros((n_steps, 6))
    ee_pose = np.tile(np.eye(4), (n_steps, 2, 1, 1))
    for k, side in enumerate(SIDES):
        lo, hi = EE.box_task(side)
        xyz[:, 3 * k:3 * k + 3] = rng.uniform(lo - [0, 0, 0.012], hi, size=(n_steps, 3))  # sags to the table
        base_t_ee = np.tile(np.eye(4), (n_steps, 1, 1))
        wobble = Rot.from_rotvec(rng.uniform(-0.03, 0.03, size=(n_steps, 3))).as_matrix()  # < 3 deg
        base_t_ee[:, :3, :3] = EE.ee_rotation(side) @ wobble
        base_t_ee[:, :3, 3] = xyz[:, 3 * k:3 * k + 3] - EE.base_in_task(side)
        ee_pose[:, k] = world_t_base[k] @ base_t_ee
    # a frame whose pixels tell the episode, the step and the column apart
    frames = np.zeros((n_steps, H, W, 3), np.uint8)
    frames[..., 0] = (np.arange(W) * 255 // (W - 1))[None, None, :]
    frames[..., 1] = (np.arange(n_steps) * 7 % 256)[:, None, None]
    frames[..., 2] = eid * 9 % 256
    ts = 1.7e9 + eid * 100.0 + 0.1 * np.arange(n_steps)
    target = xyz + rng.normal(scale=0.015, size=xyz.shape)  # the command is NOT where the arm is
    handle = joint_pos + rng.normal(scale=0.2, size=joint_pos.shape)
    follower_cmd = joint_pos + rng.normal(scale=0.1, size=joint_pos.shape)
    if commands == "garbage":
        target, handle, follower_cmd = target * 0 + 123.0, handle * 0 + 123.0, follower_cmd * 0 - 77.0
    with h5py.File(path, "w") as f:
        f.attrs["frequency"] = 10.0
        f.attrs["ctrl_mode"] = "ee"
        f.attrs["condition"] = condition
        f.attrs["rig"] = json.dumps({"follower_arm_type": "yam", "ee": asdict(EE)})
        f.attrs["world_T_task"] = json.dumps((world_t_base[1] @ np.linalg.inv(EE.task_T_base("left"))).tolist())
        f.attrs["ee_box_task"] = json.dumps({s: EE.box_task(s).tolist() for s in SIDES})
        f.attrs["table_z_local"] = json.dumps(EE.table_z_local)
        f.attrs["ee_orientation"] = json.dumps({s: {"pitch_deg": EE.pitch_deg, "yaw_deg": EE.yaw_deg(s),
                                                    "roll_deg": EE.roll_deg[s]} for s in SIDES})
        f["timestamp"] = ts
        if commands != "absent":
            f["action"] = target
            f["joint_action"] = handle
            f["obs/ee_leader_task"] = target + 0.05
            f["obs/follower_cmd"] = follower_cmd
        f["obs/ee_actual_task"] = xyz
        f["obs/joint_pos"] = joint_pos
        f["obs/ee_pose"] = ee_pose
        f["obs/world_t_robot_base"] = np.tile(world_t_base, (n_steps, 1, 1, 1))
        f.create_dataset("obs/images/camera_0_color", data=frames, chunks=(1, H, W, 3), compression="gzip",
                         compression_opts=1)
        f["obs/images/camera_0_intrinsics"] = np.tile(np.eye(3), (n_steps, 1, 1))
        f["obs/images/camera_0_extrinsics"] = np.tile(np.eye(4), (n_steps, 1, 1))
        f["obs/images/camera_0_timestamp"] = ts - 0.02
    return {"xyz": xyz, "frames": frames}


# 3 conditions x 4 consecutive episodes; one episode is shorter than the others
CONDITIONS = ["top/in-in"] * 4 + ["top/in-out"] * 4 + ["middle/in-in"] * 4
LENGTHS = [30] * 12
LENGTHS[5] = 12
VAL_IDS = [3, 7, 11]  # the last episode of every condition (--val_per_run 1)


@pytest.fixture(scope="module")
def collection(tmp_path_factory):
    """12 synthetic episodes as a directory and as two zip parts with a top-level folder (Google Drive)."""
    root = tmp_path_factory.mktemp("yam")
    src = root / "collection"
    src.mkdir()
    truth = {e: _write_episode(str(src / f"episode_{e}.hdf5"), e, n, CONDITIONS[e]) for e, n in enumerate(LENGTHS)}
    zips = root / "zips"
    zips.mkdir()
    for part, eids in enumerate((range(0, 7), range(7, 12))):
        with zipfile.ZipFile(zips / f"collection-part-{part:03d}.zip", "w", zipfile.ZIP_DEFLATED) as zf:
            for e in eids:
                zf.write(src / f"episode_{e}.hdf5", f"collection/episode_{e}.hdf5")
            zf.writestr(f"collection/videos/{part}/0.mp4", b"not an episode")
    return {"root": root, "dir": src, "zips": zips, "truth": truth}


def _build(inp, out, *extra: str) -> dict:
    res = CliRunner().invoke(_builder().main, ["-i", str(inp), "-o", str(out), "--res", str(RES), "--val_per_run",
                                               "1", "-j", "2", *extra], catch_exceptions=False)
    assert res.exit_code == 0, res.output
    with open(os.path.join(out, "manifest.json")) as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def built(collection):
    out = collection["root"] / "iws_from_dir"
    return {"out": out, "manifest": _build(collection["dir"], out)}


def _cfg(dataset_dir, horizon: int = 4):
    cfg = OmegaConf.load(os.path.join(REPO, "configurations", "dataset", "real_yam_dataset.yaml"))
    cfg.dataset_dir = str(dataset_dir)
    cfg.resolution = RES
    cfg.shape_meta.obs.camera_0_color.shape = [3, RES, RES]
    cfg.horizon = horizon
    cfg.val_horizon = 8
    return cfg


# ------------------------------------------------------------------------------- unit level
def test_the_yaml_default_is_the_six_dim_action() -> None:
    cfg = OmegaConf.load(os.path.join(REPO, "configurations", "dataset", "real_yam_dataset.yaml"))
    assert cfg.action_mode == iws_data.ACTION_MODE
    assert list(cfg.shape_meta.action.shape) == [len(iws_data.ACTION_NAMES)] == [6]
    assert iws_data.ACTION_NAMES == ["arm0_x", "arm0_y", "arm0_z", "arm1_x", "arm1_y", "arm1_z"]


def test_action_is_the_reached_xyz_and_ignores_the_commands(tmp_path) -> None:
    actions = {}
    for commands in ("as_recorded", "garbage", "absent"):
        path = str(tmp_path / f"{commands}.hdf5")
        truth = _write_episode(path, 3, 20, commands=commands)
        with h5py.File(path, "r") as f:
            actions[commands], checks = iws_data.read_achieved_xyz(f)
            if commands == "as_recorded":
                assert np.abs(f["action"][()] - truth["xyz"]).max() > 0.01  # the command really differs
        np.testing.assert_array_equal(actions[commands], truth["xyz"])
        assert checks["fk_residual_m"] < 1e-9 and checks["gripper_max"] <= 0.01
        assert 0.0 < checks["orientation_dev_max_deg"] < 3.5
    assert actions["as_recorded"].shape == (20, 6) and actions["as_recorded"].dtype == np.float64
    np.testing.assert_array_equal(actions["as_recorded"], actions["garbage"])
    np.testing.assert_array_equal(actions["as_recorded"], actions["absent"])


def test_a_file_where_xyz_is_not_the_whole_story_is_rejected(tmp_path) -> None:
    path = str(tmp_path / "bad.hdf5")

    def rejected(match: str) -> None:
        with h5py.File(path, "r") as f, pytest.raises(ValueError, match=match):
            iws_data.read_achieved_xyz(f)

    _write_episode(path, 5, 10)
    with h5py.File(path, "r+") as f:
        del f["obs/ee_actual_task"]  # a joint-mode recording
    rejected("not an end-effector-control collection")

    _write_episode(path, 5, 10)
    with h5py.File(path, "r+") as f:
        f["obs/ee_actual_task"][3, 4] += 0.001  # 1 mm away from the FK of the measured joints
    rejected("not the forward kinematics")

    _write_episode(path, 5, 10)
    with h5py.File(path, "r+") as f:
        f["obs/ee_actual_task"][...] = f["action"][()]  # the command in place of the measurement
    rejected("not the forward kinematics")

    _write_episode(path, 5, 10)
    with h5py.File(path, "r+") as f:
        f["obs/joint_pos"][7, 13] = 0.4  # the left gripper opened
    rejected("gripper opened")

    _write_episode(path, 5, 10)
    with h5py.File(path, "r+") as f:
        pose = f["obs/ee_pose"][2, 0]
        pose[:3, :3] = pose[:3, :3] @ Rot.from_euler("x", 30, degrees=True).as_matrix()  # the wrist turned
        f["obs/ee_pose"][2, 0] = pose
    rejected("orientation")

    _write_episode(path, 5, 10)
    with h5py.File(path, "r+") as f:
        del f.attrs["rig"]
    rejected("rig")


def test_crop_modes() -> None:
    assert iws_data.parse_crop("full", 480, 640) == (0, 0, 640, 480)
    assert iws_data.parse_crop("center", 480, 640) == (80, 0, 560, 480)
    assert iws_data.parse_crop("10,20,300,400", 480, 640) == (10, 20, 300, 400)
    for bad in ("0,0,641,480", "5,5,5,9", "left"):
        with pytest.raises(ValueError):
            iws_data.parse_crop(bad, 480, 640)
    img = np.zeros((H, W, 3), np.uint8)
    img[:, :, 0] = (np.arange(W) * 255 // (W - 1))[None, :]
    full = iws_data.fit_image(img, iws_data.parse_crop("full", H, W), RES)
    center = iws_data.fit_image(img, iws_data.parse_crop("center", H, W), RES)
    assert full.shape == center.shape == (RES, RES, 3)
    assert full[0, 0, 0] < 10 and full[0, -1, 0] > 245  # the whole width is kept
    assert center[0, 0, 0] > 25 and center[0, -1, 0] < 230  # the sides are cut


def test_val_is_the_tail_of_every_condition_run() -> None:
    b = _builder()
    names = [f"{lay}/{mode}" for lay in ("top", "middle", "bottom") for mode in ("in-in", "in-out", "out-in", "out-out")]
    conditions = {e: names[e // 25] for e in range(300)}  # rope v2: 12 conditions x 25, in order
    val = b.choose_val_episodes(conditions, 2)
    assert val == [e for run in range(12) for e in (run * 25 + 23, run * 25 + 24)]
    assert {conditions[e] for e in val} == set(names)
    assert len(b.choose_val_episodes(conditions, 3)) == 36

    # a missing episode does not split a run; a second collection pass adds runs of its own
    gappy = {e: c for e, c in conditions.items() if e not in (24, 100)}
    assert b.choose_val_episodes(gappy, 2)[:4] == [22, 23, 48, 49]
    twice = {**conditions, **{300 + e: names[e // 25] for e in range(300)}}
    assert len(b.choose_val_episodes(twice, 2)) == 48

    with pytest.raises(click.UsageError, match="no `condition`"):
        b.choose_val_episodes({**conditions, 7: None}, 2)
    with pytest.raises(click.UsageError, match="none would be left"):
        b.choose_val_episodes({0: "a", 1: "a", 2: "b", 3: "b"}, 2)
    with pytest.raises(click.UsageError, match="at least 1"):
        b.choose_val_episodes(conditions, 0)


# ------------------------------------------------------------------------- builder + dataset
def test_manifest_and_split(collection, built) -> None:
    m, truth = built["manifest"], collection["truth"]
    assert m["format"] == iws_data.CACHE_FORMAT == "yam_iws_v2" and m["camera"] == "camera_0_color"
    assert m["image"]["crop_xyxy"] == [0, 0, W, H] and m["image"]["res"] == RES
    assert m["split"]["val_episodes"] == VAL_IDS and m["split"]["val_per_run"] == 1
    assert m["counts"]["val"]["episodes"] == 3 and m["counts"]["val"]["steps"] == 90
    assert m["counts"]["train"]["steps"] == sum(LENGTHS) - 90
    assert [(e["id"], e["condition"], e["T"]) for e in m["episodes"]] == list(zip(range(12), CONDITIONS, LENGTHS))
    assert m["action"]["mode"] == "yam_task_xyz" and m["action"]["names"] == iws_data.ACTION_NAMES
    assert set(m["action"]["never_read"]) == {"action", "joint_action", "obs/ee_leader_task", "obs/follower_cmd"}
    every = np.concatenate([truth[e]["xyz"] for e in range(12)])
    np.testing.assert_allclose(m["action"]["reached_range_all_episodes"]["min"], every.min(axis=0))
    np.testing.assert_allclose(m["action"]["reached_range_all_episodes"]["max"], every.max(axis=0))
    assert m["task_frame"]["ee_box_task"]["right"] == EE.box_task("right").tolist()
    assert m["checks"]["fk_residual_m"] < 1e-9 and m["checks"]["gripper_max"] <= 0.01
    assert m["counts"]["train"]["jpeg2k_psnr_db"]["min"] > 30


def test_zip_parts_give_the_same_dataset_as_the_directory(collection, built) -> None:
    import zarr

    out = collection["root"] / "iws_from_zips"
    m = _build(collection["zips"], out)
    assert m["split"]["val_episodes"] == built["manifest"]["split"]["val_episodes"]
    for split in ("train", "val"):
        a = zarr.open_group(str(built["out"] / split / "cache.zarr"), mode="r")
        b = zarr.open_group(str(out / split / "cache.zarr"), mode="r")
        assert sorted(a["data"].keys()) == ["camera_0_color", "camera_timestamp", "ee_actual_task", "timestamp"]
        with zarr.ZipStore(str(out / split / "cache.zarr.zip"), mode="r") as zs:
            c = zarr.open_group(zs, mode="r")
            for key in a["data"].keys():
                np.testing.assert_array_equal(a["data"][key][:], b["data"][key][:])
                np.testing.assert_array_equal(a["data"][key][:], c["data"][key][:])
            np.testing.assert_array_equal(a["meta/episode_ends"][:], c["meta/episode_ends"][:])
            np.testing.assert_array_equal(a["meta/episode_ids"][:], c["meta/episode_ids"][:])


def test_build_refuses_to_overwrite(collection, built) -> None:
    res = CliRunner().invoke(_builder().main, ["-i", str(collection["dir"]), "-o", str(built["out"])])
    assert res.exit_code != 0 and "--overwrite" in res.output


def test_build_stops_on_an_episode_that_fails_the_checks(collection, tmp_path) -> None:
    src = tmp_path / "collection"
    shutil.copytree(collection["dir"], src)
    with h5py.File(src / "episode_6.hdf5", "r+") as f:
        f["obs/joint_pos"][0, 6] = 0.9
    res = CliRunner().invoke(_builder().main, ["-i", str(src), "-o", str(tmp_path / "out"), "--res", str(RES),
                                               "--val_per_run", "1", "-j", "2"])
    assert res.exit_code != 0
    assert isinstance(res.exception, ValueError) and "episode 6" in str(res.exception)
    assert "gripper opened" in str(res.exception)
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_dataset_serves_frames_with_the_reached_xyz(collection, built) -> None:
    from interactive_world_sim.datasets.latent_dynamics import RealYamDataset

    truth = collection["truth"]
    train_ids = [e for e in range(12) if e not in VAL_IDS]
    ds = RealYamDataset(_cfg(built["out"]))
    all_actions = np.concatenate([truth[e]["xyz"] for e in train_ids])
    np.testing.assert_array_equal(ds.replay_buffer["action"], all_actions)
    assert set(ds.replay_buffer.keys()) == {"action", "camera_0_color"}

    # a training window in the middle of the first train episode: frames and actions of the same steps
    idx = next(i for i in range(len(ds)) if tuple(ds.sampler.indices[i][:2]) == (5, 9))
    item = ds[idx]
    assert item["obs"]["camera_0_color"].shape == (4, 3, RES, RES) and item["action"].shape == (4, 6)
    np.testing.assert_allclose(item["action"].numpy(), all_actions[5:9].astype(np.float32))
    frames = truth[train_ids[0]]["frames"][5:9]
    want = np.stack([iws_data.fit_image(f, (0, 0, W, H), RES) for f in frames]).transpose(0, 3, 1, 2) / 255.0
    assert np.abs(item["obs"]["camera_0_color"].numpy() - want).max() < 0.08  # JPEG 2000 is lossy

    norm = ds.get_normalizer()
    scaled = norm["action"].normalize(item["action"]).detach().numpy()
    assert scaled.min() >= -1 - 1e-5 and scaled.max() <= 1 + 1e-5

    val = ds.get_validation_dataset()
    assert len(val) == len(VAL_IDS)
    vitem = val[1]  # the first val_horizon steps of the second held-out episode
    assert vitem["obs"]["camera_0_color"].shape == (8, 3, RES, RES)
    np.testing.assert_allclose(vitem["action"].numpy(), truth[VAL_IDS[1]]["xyz"][:8].astype(np.float32))


def test_dataset_reads_the_zip_when_there_is_no_directory_cache(collection, built, tmp_path) -> None:
    from interactive_world_sim.datasets.latent_dynamics import RealYamDataset

    only_zip = tmp_path / "only_zip"
    for split in ("train", "val"):
        (only_zip / split).mkdir(parents=True)
        os.link(built["out"] / split / "cache.zarr.zip", only_zip / split / "cache.zarr.zip")
    a, b = RealYamDataset(_cfg(built["out"])), RealYamDataset(_cfg(only_zip))
    assert len(a) == len(b)
    for i in (0, len(a) // 2, len(a) - 1):
        np.testing.assert_array_equal(a[i]["action"].numpy(), b[i]["action"].numpy())
        np.testing.assert_array_equal(a[i]["obs"]["camera_0_color"].numpy(), b[i]["obs"]["camera_0_color"].numpy())


def test_dataset_refuses_a_config_that_does_not_match_the_cache(collection, built, tmp_path) -> None:
    import zarr

    from interactive_world_sim.datasets.latent_dynamics import RealYamDataset

    cfg = _cfg(built["out"])
    cfg.shape_meta.action.shape = [8]
    with pytest.raises(ValueError, match="algorithm.action_dim to 6"):
        RealYamDataset(cfg)
    cfg = _cfg(built["out"])
    cfg.shape_meta.obs.camera_0_color.shape = [3, 64, 64]
    with pytest.raises(ValueError, match="rebuild the cache"):
        RealYamDataset(cfg)
    cfg = _cfg(built["out"])
    cfg.action_mode = "bimanual_rope"
    with pytest.raises(ValueError, match="has one action, 'yam_task_xyz'"):
        RealYamDataset(cfg)
    with pytest.raises(FileNotFoundError, match="build_yam_iws_dataset"):
        RealYamDataset(_cfg(tmp_path / "nowhere"))

    other = tmp_path / "other_format"  # a cache with another layout is not opened
    shutil.copytree(built["out"], other)
    for split in ("train", "val"):
        os.remove(other / split / "cache.zarr.zip")
        zarr.open_group(str(other / split / "cache.zarr"), mode="r+").attrs["format"] = "something_else"
    with pytest.raises(ValueError, match="cache format 'something_else', expected 'yam_iws_v2'"):
        RealYamDataset(_cfg(other))
