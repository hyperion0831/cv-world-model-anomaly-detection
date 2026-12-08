"""YAM recordings -> what an IWS world model is trained on.

This module is the single definition of how an episode of an end-effector-control collection
(``collect_real_yam.py --ctrl ee``, or its scene-only export) turns into world-model training
data. The cache builder (``scripts/data_collection/build_yam_iws_dataset.py``) and the dataset
class (``datasets/latent_dynamics/real_yam_dataset.py``) both go through it.

image   one static camera (default ``camera_0_color``, the scene D435i), cropped and resized to
        the model resolution (``fit_image``).

action  where the two fingertips ACTUALLY were, never where they were told to go
        (``read_achieved_xyz``): ``obs/ee_actual_task``, (T, 6) = [arm 0 x, y, z, arm 1 x, y, z]
        in metres (``ACTION_NAMES``). Arm 0 = right follower, arm 1 = left follower (``rig.SIDES``).
        - Frame: the task frame of ``rig.EEControl`` -- origin midway between the two arm bases
          on the table surface, x forward into the workspace, y toward arm 0, z up (height above
          the table).
        - The point is the grasp_site (fingertip centre); the value is the forward kinematics of
          the measured follower joints.
        - Never read: the teleop commands -- ``action`` (commanded xyz), ``joint_action`` (handle
          joints), ``obs/ee_leader_task`` (handle target) and ``obs/follower_cmd`` (IK joints).
          On rope v2 (2026-11-24) the commanded point is 17 / 9 mm (median, right / left) away
          from the reached one.

        Why xyz is the whole action: in an end-effector-control collection IK holds the gripper
        orientation fixed and the grippers are locked closed, so nothing else about the arms
        changes the picture. ``read_achieved_xyz`` verifies both on every step and rejects a
        file where they do not hold. A joint-mode recording (free 6-DoF handles) has no
        ``obs/ee_actual_task`` and is rejected too.

The task frame does not depend on the hand-eye calibration: it is built from each arm's own
base frame, the distance between the bases and the measured table heights (``EEControl``).
"""

import json
from typing import Dict, List, Tuple

import cv2
import h5py
import numpy as np

from interactive_world_sim.real_world.yam.rig import SIDES, EEControl

SCENE_CAMERA = "camera_0_color"
N_ARMS = len(SIDES)
ACTION_MODE = "yam_task_xyz"  # dataset.action_mode
ACTION_NAMES: List[str] = [f"arm{k}_{axis}" for k in range(N_ARMS) for axis in "xyz"]
ACTION_KEY = "ee_actual_task"  # obs/<ACTION_KEY> in an episode, data/<ACTION_KEY> in a cache
CACHE_FORMAT = "yam_iws_v2"
# what the teleop COMMANDED; a conversion never opens these
COMMANDED_KEYS = ("action", "joint_action", "obs/ee_leader_task", "obs/follower_cmd")
GRIPPER_CLOSED_MAX = 0.05  # measured opening (0 = closed .. 1 = open) that still counts as closed
ORIENTATION_TOL_DEG = 15.0  # allowed distance from the recorded fixed orientation (rope v2: at most 9.2)
FK_TOL_M = 1e-6


# --------------------------------------------------------------------------------- action
def ee_control_of(f: h5py.File) -> EEControl:
    """The end-effector-control settings an episode was recorded with (root attribute ``rig``)."""
    if "rig" not in f.attrs:
        raise ValueError("no `rig` attribute: not written by collect_real_yam.py")
    recorded = json.loads(f.attrs["rig"]).get("ee")
    if not recorded:
        raise ValueError("the `rig` attribute has no end-effector-control settings (`ee`)")
    return EEControl(**{k: v for k, v in recorded.items() if k in EEControl.__dataclass_fields__})


def read_achieved_xyz(f: h5py.File) -> Tuple[np.ndarray, Dict[str, float]]:
    """(T, 6) float64 reached fingertip positions of one episode (see the module docstring).

    Raises ValueError unless the file is an end-effector-control recording in which this xyz is
    the forward kinematics of the measured joints, the grippers stay closed and the gripper
    orientation stays at the recorded fixed one. Also returns how close each check came:
    ``fk_residual_m``, ``gripper_max`` and ``orientation_dev_max_deg``.
    """
    key = f"obs/{ACTION_KEY}"
    if key not in f:
        raise ValueError(f"no {key}: not an end-effector-control collection (collect_real_yam.py --ctrl ee)")
    xyz = f[key][()].astype(np.float64)
    n_steps = xyz.shape[0]
    if xyz.shape != (n_steps, 3 * N_ARMS):
        raise ValueError(f"{key} has shape {xyz.shape}, expected (T, {3 * N_ARMS})")
    if not np.all(np.isfinite(xyz)):
        raise ValueError(f"{key} has non-finite values")
    for name in ("obs/ee_pose", "obs/world_t_robot_base", "obs/joint_pos"):
        if name not in f:
            raise ValueError(f"no {name}: cannot verify {key} against the measured joints")
    ee_pose = f["obs/ee_pose"][()].astype(np.float64)  # (T, 2, 4, 4) world_T_ee = world_T_base @ FK(joints)
    base_t_world = np.linalg.inv(f["obs/world_t_robot_base"][()].astype(np.float64))  # (T, 2, 4, 4)
    gripper = f["obs/joint_pos"][()].astype(np.float64)[:, 6::7]  # (T, 2)
    if ee_pose.shape != (n_steps, N_ARMS, 4, 4) or base_t_world.shape != ee_pose.shape or gripper.shape != (
            n_steps, N_ARMS):
        raise ValueError(f"ee_pose {ee_pose.shape} / joint_pos do not match {n_steps} steps of {N_ARMS} arms")
    base_t_ee = base_t_world @ ee_pose  # each arm's grasp_site in its own base frame
    ee = ee_control_of(f)
    fk_residual, rot_dev = 0.0, 0.0
    for k, side in enumerate(SIDES):
        from_joints = ee.local_to_task(side, base_t_ee[:, k, :3, 3])
        fk_residual = max(fk_residual, float(np.abs(from_joints - xyz[:, 3 * k:3 * k + 3]).max()))
        cos = (np.einsum("tij,ij->t", base_t_ee[:, k, :3, :3], ee.ee_rotation(side)) - 1.0) / 2.0
        rot_dev = max(rot_dev, float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))).max()))
    if fk_residual > FK_TOL_M:
        raise ValueError(f"{key} is not the forward kinematics of the measured joints "
                         f"(differs from obs/ee_pose by {fk_residual * 1e3:.3f} mm)")
    if gripper.max() > GRIPPER_CLOSED_MAX:
        raise ValueError(f"a gripper opened ({gripper.max():.3f} > {GRIPPER_CLOSED_MAX}): "
                         "xyz alone does not describe the arms")
    if rot_dev > ORIENTATION_TOL_DEG:
        raise ValueError(f"the gripper orientation is {rot_dev:.1f} deg from the recorded fixed one "
                         f"(> {ORIENTATION_TOL_DEG}): xyz alone does not describe the arms")
    return xyz, {"fk_residual_m": fk_residual, "gripper_max": float(gripper.max()),
                 "orientation_dev_max_deg": rot_dev}


# --------------------------------------------------------------------------------- image
def parse_crop(spec: str, height: int, width: int) -> Tuple[int, int, int, int]:
    """Crop box (x0, y0, x1, y1) in source pixels.

    full      the whole frame; a 4:3 frame is squeezed horizontally into the square model input.
              Default for YAM: the clip boxes of rope v2 span most of the frame's width (the
              grasp points project to u = 40 .. 556 of 640 px), which a centre square would cut.
    center    the largest centred square (what RealAlohaDataset does with its 640 x 480 cameras)
    x0,y0,x1,y1   an explicit box
    """
    if spec == "full":
        box = (0, 0, width, height)
    elif spec == "center":
        side = min(height, width)
        x0, y0 = (width - side) // 2, (height - side) // 2
        box = (x0, y0, x0 + side, y0 + side)
    else:
        try:
            x0, y0, x1, y1 = (int(v) for v in spec.split(","))
        except ValueError:
            raise ValueError(f"crop '{spec}': expected full, center or x0,y0,x1,y1") from None
        box = (x0, y0, x1, y1)
    x0, y0, x1, y1 = box
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"crop {box} does not fit a {width} x {height} frame")
    return box


def fit_image(img: np.ndarray, crop: Tuple[int, int, int, int], res: int) -> np.ndarray:
    """(H, W, 3) uint8 -> (res, res, 3) uint8: crop, then area-average resize (as RealAlohaDataset)."""
    x0, y0, x1, y1 = crop
    return cv2.resize(img[y0:y1, x0:x1], (res, res), interpolation=cv2.INTER_AREA)
