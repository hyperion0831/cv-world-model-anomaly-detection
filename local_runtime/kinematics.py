"""NumPy FK for the official PushT initialization; no robotics engine required.

The official demo uses KinHelper("trossen_vx300s") and the ee_arm_link frame.
This module evaluates the same URDF chain, clips XY in each robot's own frame,
then maps into the world frame exactly as joint_pos_to_action_primitive does.
Gripper coordinates do not affect ee_arm_link, so their master/puppet conversion
is unnecessary here. See assets/SOURCES.md for the pinned model and sources.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np


_URDF = Path(__file__).parent / "assets" / "vx300s.urdf"
_ARM_JOINTS = (
    "waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"
)


def _axis_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def _origin_transform(element: ET.Element) -> np.ndarray:
    transform = np.eye(4)
    origin = element.find("origin")
    if origin is None:
        return transform
    transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
    roll, pitch, yaw = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
    # URDF fixed-axis roll, pitch, yaw: Rz(yaw) Ry(pitch) Rx(roll).
    transform[:3, :3] = (
        _axis_rotation(np.array([0.0, 0.0, 1.0]), yaw)
        @ _axis_rotation(np.array([0.0, 1.0, 0.0]), pitch)
        @ _axis_rotation(np.array([1.0, 0.0, 0.0]), roll)
    )
    return transform


@lru_cache(maxsize=1)
def _arm_chain() -> tuple:
    robot = ET.parse(_URDF).getroot()
    by_child = {joint.find("child").get("link"): joint for joint in robot.findall("joint")}
    chain = []
    link = "vx300s/ee_arm_link"
    while link != "vx300s/base_link":
        joint = by_child[link]
        axis_node = joint.find("axis")
        axis = np.fromstring(axis_node.get("xyz", "1 0 0"), sep=" ")
        chain.append((joint.get("name"), joint.get("type"), _origin_transform(joint), axis))
        link = joint.find("parent").get("link")
    chain.reverse()
    moving = tuple(name for name, kind, _, _ in chain if kind != "fixed")
    if moving != _ARM_JOINTS:
        raise ValueError(f"Unexpected VX300S arm joint order: {moving}")
    return tuple(chain)


def vx300s_ee_arm_pose(arm_joint_positions: np.ndarray) -> np.ndarray:
    """Return base_link_T_ee_arm_link from six arm angles, in URDF order."""
    angles = np.asarray(arm_joint_positions, dtype=np.float64)
    if angles.shape != (6,) or not np.isfinite(angles).all():
        raise ValueError("Expected six finite VX300S arm joint angles.")
    positions = dict(zip(_ARM_JOINTS, angles))
    pose = np.eye(4)
    for name, kind, origin, axis in _arm_chain():
        pose = pose @ origin
        if kind == "revolute":
            rotation = np.eye(4)
            rotation[:3, :3] = _axis_rotation(axis, positions[name])
            pose = pose @ rotation
        elif kind != "fixed":
            raise ValueError(f"Unsupported joint type on arm chain: {kind}")
    return pose


def pusht_action_from_joints(joint_positions: np.ndarray, world_t_robot: np.ndarray) -> np.ndarray:
    """Match the official bimanual_push action conversion; return world XYXY."""
    joints = np.asarray(joint_positions, dtype=np.float64)
    bases = np.asarray(world_t_robot, dtype=np.float64)
    if joints.shape != (14,) or not np.isfinite(joints).all():
        raise ValueError("PushT requires two arms, each with six joint angles and one gripper value.")
    if bases.shape != (2, 4, 4) or not np.isfinite(bases).all():
        raise ValueError("PushT requires two finite 4x4 robot-base-to-world poses.")
    if not np.allclose(bases[:, 3, :], [0.0, 0.0, 0.0, 1.0], atol=1e-6):
        raise ValueError("Robot base poses must be homogeneous transforms.")
    action = np.empty(4, dtype=np.float32)
    for robot_index in range(2):
        pose = vx300s_ee_arm_pose(joints[robot_index * 7:robot_index * 7 + 6])
        pose[0, 3] = np.clip(pose[0, 3], 0.25, 1.0)
        pose[1, 3] = np.clip(pose[1, 3], -0.25, 0.25)
        world_pose = bases[robot_index] @ pose
        action[robot_index * 2:robot_index * 2 + 2] = world_pose[:2, 3]
    return action


def initial_pusht_action(episode_file: Any) -> np.ndarray:
    """Read the first observation from an open official h5py.File; shape (4,).

    Uses joint positions, not recorded action commands or obs/ee_pos. The latter
    stores flattened XYZ/RPY/gripper values in the FIRST robot's frame, whereas
    model actions use world XY after clipping separately in each robot frame.
    """
    joints = episode_file["obs/joint_pos"][0]
    base_key = "robot_bases" if "robot_bases" in episode_file else "obs/world_t_robot_base"
    bases = episode_file[base_key][0]
    return pusht_action_from_joints(joints, bases)
