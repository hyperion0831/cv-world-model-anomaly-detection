"""Static description of the bimanual YAM rig (CAN channels, arm types, cameras).

Everything that depends on how the rig is wired lives here, so the collection,
check and calibration scripts all agree on it.

CAN names come from /etc/udev/rules.d/90-can.rules on the collection desktop
(leader = teaching handle, motors 1-6; follower = standard yam + linear_4310, motors 1-7).
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

# Arm order used everywhere (joint vectors, per-arm arrays): same as the ALOHA
# collector's default robot_sides, so a 14-dim joint vector is [right(7), left(7)].
SIDES: List[str] = ["right", "left"]

# Joint configuration the followers are parked at before their motors are released
# (YAM all-zero = folded on the base).
REST_JOINT_POS: np.ndarray = np.zeros(7)  # 6 arm joints + gripper (0 = closed)


@dataclass
class EEControl:
    """End-effector teleop (Yixuan's ALOHA bimanual_rope, adapted to YAM).

    Each follower only tracks the xyz of its leader's grasp_site (leader joints -> follower
    FK), clipped to a box, speed limited, solved back to joints with IK at a fixed gripper
    orientation. Everything runs in each arm's own base frame, so the control loop does not
    depend on the hand-eye calibration.

    Task frame (recorded actions): origin midway between the two bases on the table surface,
    axes = the base axes (x forward to the workspace, y toward the right arm, z up). The bases
    are parallel and side by side, the right one at task y = +base_separation / 2; their heights
    above the table differ (``table_z_local``), so z is always the height above the table. The clip box is
    the same for both arms and mirrored in y, so every action dimension has the same range
    for the two arms (easy normalisation).
    """

    # Distance between the two base origins (hand-eye calibration 2026-11-18: 0.642 m).
    base_separation_m: float = 0.642
    # Box of the right arm's grasp_site in the task frame; the left arm gets y mirrored.
    # Sized for the rope (2026-11-24): it is 47.7 cm long (measured in the scene camera), so the
    # outer y edges are 44 cm apart: with each gripper ~2 cm in from a rope end, the rope is taut
    # when both grippers are on their outer walls. The grasp point stays inside the scene image
    # everywhere in the box; the fingers and housing leave it near the outer walls. The inner
    # edge keeps the two grippers >= 2.5 cm apart (they point at each other). The whole box is
    # reachable at pitch 60 (at pitch 30, y = 0.22 needs x >= 0.20). Tightest spot: the near,
    # outer, high corner, where the gripper passes ~2 cm from its own base / shoulder (model
    # without the wrist camera and cables).
    box_x: tuple = (0.12, 0.40)
    box_y_right: tuple = (0.02, 0.22)  # 20 cm; inner edges 4 cm apart, outer edges 44 cm apart
    # grasp_site (fingertip centre) height above the table. The followers sag ~0.3 (right) to
    # ~1 cm (left, far reach) below the command, so at the floor the lowest gripper point runs
    # a few mm above the table.
    box_z: tuple = (0.012, 0.10)
    # Table surface height in each arm's own base frame, measured 2026-11-24 by sliding each
    # closed gripper over the table in the collection pose (lowest point of the gripper mesh,
    # both arms compliant; several spots, spread about +-0.3 cm). The right base stands ~3.8 cm
    # higher above the table than the left one (hand-eye calibration: 4.2 cm). Episodes 0-10
    # of rope_v2 used the earlier single-spot values {right: -0.044, left: 0.003} with a 0.02
    # floor (each episode stores its own values).
    table_z_local: Dict[str, float] = field(default_factory=lambda: {"right": -0.033, "left": 0.005})
    # Gripper orientation, as in ALOHA relative to the rope: the two grippers point at each
    # other (ALOHA's arms face each other; here the bases stand side by side, so the approach
    # axis is turned 90 deg inward), tilted down, fingers closing front / back. ALOHA's
    # bimanual_rope tilts the approach 15 deg down; 60 is what reaches the whole box on YAM
    # (the box is 44 cm wide in total to match the rope).
    pitch_deg: float = 60.0  # approach axis below horizontal
    yaw_inward_deg: float = 90.0  # approach axis turned from forward toward the other arm
    # Per-arm trim, a rotation about the approach axis, so that both fingertips reach the table
    # together. Measured 2026-11-24 with both fingertips held flat on the table: the finger axis
    # then reads -4.6 deg (right) / -3.1 deg (left) from horizontal in the model, while teleop
    # at roll 0 held it at -3.0 / +0.8 (the left gripper visibly had one fingertip in the air).
    # At pitch 60 a roll r tilts the finger axis by asin(sin(r) / 2). Episodes 0-10 of rope_v2
    # were recorded without this trim.
    roll_deg: Dict[str, float] = field(default_factory=lambda: {"right": -3.0, "left": -8.0})
    # True: the handle position at the moment teleop is engaged maps to the box centre, and the
    # follower then copies the handle's displacement from there. The handles are comfortable in
    # front of their own bases, 20-30 cm outside the boxes; with the absolute mapping (False) the
    # targets sat on the outer box wall for whole episodes.
    handle_relative: bool = True
    max_speed: float = 0.10  # m/s of the grasp_site target (10 mm per 10 Hz step)
    filter_tau: float = 0.05  # s, low-pass on the leader target before the speed limit
    sync_time: float = 3.0  # s, joint-space ramp from the follower's pose when teleop starts
    gripper_closed: float = 0.0  # follower gripper command while locked (0 = closed)

    def ee_rotation(self, side: str) -> np.ndarray:
        """Fixed grasp_site orientation of one arm in its own base frame."""
        from interactive_world_sim.real_world.yam.geometry import fixed_ee_rotation

        r = np.radians(self.roll_deg[side])
        rz = np.array([[np.cos(r), -np.sin(r), 0.0], [np.sin(r), np.cos(r), 0.0], [0.0, 0.0, 1.0]])
        return fixed_ee_rotation(self.pitch_deg, self.yaw_deg(side)) @ rz

    def base_y(self, side: str) -> float:
        return (0.5 if side == "right" else -0.5) * self.base_separation_m

    def yaw_deg(self, side: str) -> float:
        """Yaw about the base z axis that points the gripper at the other arm (right arm: -y)."""
        return -self.yaw_inward_deg if side == "right" else self.yaw_inward_deg

    def box_task(self, side: str) -> np.ndarray:
        """(2, 3) [lo, hi] of the clip box in the task frame."""
        ylo, yhi = self.box_y_right if side == "right" else (-self.box_y_right[1], -self.box_y_right[0])
        return np.array([[self.box_x[0], ylo, self.box_z[0]], [self.box_x[1], yhi, self.box_z[1]]])

    def base_in_task(self, side: str) -> np.ndarray:
        """Position of the arm's base origin in the task frame."""
        return np.array([0.0, self.base_y(side), -self.table_z_local[side]])

    def box_local(self, side: str) -> np.ndarray:
        """(2, 3) [lo, hi] of the clip box in the arm's own base frame."""
        return self.box_task(side) - self.base_in_task(side)

    def local_to_task(self, side: str, p: np.ndarray) -> np.ndarray:
        return np.asarray(p) + self.base_in_task(side)

    def task_T_base(self, side: str) -> np.ndarray:
        T = np.eye(4)
        T[:3, 3] = self.base_in_task(side)
        return T


# The 12 collection conditions (Yixuan's supplementary I.D): initial rope layout on the table x
# where each gripper starts relative to its clamp, as (right, left).
ROPE_LAYOUTS: List[str] = ["top", "middle", "bottom"]
GRIPPER_MODES: List[str] = ["in-in", "in-out", "out-in", "out-out"]
CONDITIONS: List[str] = [f"{lay}/{mode}" for lay in ROPE_LAYOUTS for mode in GRIPPER_MODES]


@dataclass
class ArmConfig:
    side: str
    leader_channel: str
    follower_channel: str
    wrist_camera_serial: Optional[str]


@dataclass
class RigConfig:
    arms: Dict[str, ArmConfig] = field(
        default_factory=lambda: {
            "right": ArmConfig(
                side="right",
                leader_channel="can_leader_r",
                follower_channel="can_follower_r",
                # TODO(verify on hardware): which D405 sits on which wrist.
                wrist_camera_serial="352122271006",
            ),
            "left": ArmConfig(
                side="left",
                leader_channel="can_leader_l",
                follower_channel="can_follower_l",
                wrist_camera_serial="335122270956",
            ),
        }
    )
    leader_arm_type: str = "yam"
    leader_gripper_type: str = "yam_teaching_handle_v1"
    follower_arm_type: str = "yam"  # standard YAM (confirmed on the rig 2026-11-18)
    follower_gripper_type: str = "linear_4310"
    # Static third-person camera(s), D435i.
    scene_camera_serials: List[str] = field(default_factory=lambda: ["317222070925"])
    calib_dir: str = os.path.join(os.path.dirname(__file__), "calib")
    # The calibration board lies on the table and is 6 mm thick. The world frame is its top
    # surface with +z pointing down into the table, so the table surface is at world z = +0.006.
    board_thickness_m: float = 0.006
    # End-effector teleop settings (collect_real_yam --ctrl ee).
    ee: EEControl = field(default_factory=EEControl)
    # Rope clamps: pixel boxes (x0, y0, x1, y1) of each clamp in calib/scene_reference.png
    # (scene camera). Used as templates to locate the clamps at every episode start.
    clamp_ref_image: str = "scene_reference.png"
    clamp_ref_boxes: List[tuple] = field(default_factory=lambda: [(225, 165, 280, 250), (375, 220, 435, 312)])

    def camera_serials(self) -> List[str]:
        """Camera order of the recorded data: scene camera(s), then wrist cams in SIDES order."""
        serials = list(self.scene_camera_serials)
        for side in SIDES:
            s = self.arms[side].wrist_camera_serial
            if s is not None:
                serials.append(s)
        return serials

    def camera_names(self) -> List[str]:
        names = [f"scene_{i}" for i in range(len(self.scene_camera_serials))]
        for side in SIDES:
            if self.arms[side].wrist_camera_serial is not None:
                names.append(f"wrist_{side}")
        return names
