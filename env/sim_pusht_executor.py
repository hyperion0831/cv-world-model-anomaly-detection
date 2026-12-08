"""Faithful MuJoCo executor for closed-loop evaluation.

Steps the RAW gym-aloha AlohaEnv("pusht") with a VERBATIM port of Yixuan's
data-collection controller so action -> next-frame dynamics match the
sim-trained IWS training data exactly.

  === REFERENCE ===
  scripts/data_collection/sim_aloha_dataset_collection_scripted.py
    - trajectory_to_joint_actions (:137-203)   verbatim, unmodified
    - get_current_arm_positions   (:109-134)   verbatim, unmodified
    - runtime params              (:489-501)   dt=0.1, k_p=50, k_v=10,
                                               acc_lim=10.0, vel_lim=0.04
    - frame preprocessing         (:409-412)   center_crop -> resize 128
  interactive_world_sim/environments/sim_aloha_pusht_env.py
    - compute_init_state          (:222-247)   ported as a function

Deliberately NOT used: SimAlohaPushTEnv.step (different gains/dt/limits/
frame — unfaithful to the collector), and AlohaEnv.reset after construction
(re-randomizes the T via BOX_POSE — the documented trap).

Timing contract: ONE AlohaEnv.step per executor step = one dm_control
control step of DT=0.02s = one recorded training frame. The PID's dt=0.1
is an integration constant inherited from the collector; do NOT "fix" it
or add substeps — either change breaks WM<->env time alignment.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from gym_aloha.constants import convert_puppet_from_joint_to_position
from gym_aloha.env import AlohaEnv
from yixuan_utilities.draw_utils import center_crop
from yixuan_utilities.hdf5_utils import load_dict_from_hdf5
from yixuan_utilities.kinematics_helper import KinHelper

from interactive_world_sim.utils.pose_utils import PoseType, pose_convert

# Collector runtime parameters (sim_aloha_dataset_collection_scripted.py:489-501)
COLLECTOR_K_P = 50.0
COLLECTOR_K_V = 10.0
COLLECTOR_ACC_LIM = 10.0
COLLECTOR_VEL_LIM = 0.04

# Controller LOOKAHEAD horizon (collector freq=10.0 -> dt=0.1s;
# sim_aloha_dataset_collection_scripted.py:489-490). NOT the sim step:
# env.step advances one control_timestep=0.02s, and the collector records
# 1 frame per env.step = 50 Hz. dt=0.1 is the PID's aim-ahead, re-evaluated
# every 0.02s frame. The 5x lookahead-vs-step ratio is LOAD-BEARING: it
# inflates each frame's commanded displacement to cover proposal-scale
# motion. Verified: replaying recorded targets at 1 env.step/frame
# reproduces achieved-EE to <0.25mm; a stride-5 action step reaches its
# proposal at dt=0.1 but stalls at dt=0.02. Do NOT lower to 0.02 "to match
# the step" — that detunes the controller 5x and the arm can't track the
# WM proposal.
COLLECTOR_DT = 1.0 / 10.0


# === REFERENCE: sim_aloha_dataset_collection_scripted.py:137-203 (verbatim) ===
def trajectory_to_joint_actions(
    target_xy: np.ndarray,
    world_t_bases: np.ndarray,
    kin_helper: KinHelper,
    curr_puppet_joint: np.ndarray,
    curr_vel: np.ndarray,
    dt: float,
    k_p: float = 50,
    k_v: float = 10,
    acc_lim: float = 1.0,
    vel_lim: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 2D trajectory to joint actions using the existing PID controller."""
    assert target_xy.shape == (4,), f"action shape must be (4,), got {target_xy.shape}"
    puppet_target_state = np.zeros(14)
    target_xy_clip = target_xy.copy()

    for rob_i in range(2):  # left and right arms
        # Target end-effector pose
        world_t_ee_pose = np.eye(4)
        world_t_ee_pose[:2, 3] = target_xy[rob_i * 2 : rob_i * 2 + 2]
        world_t_ee_pose[2, 3] = 0.02

        theta = np.pi * 5.0 / 12.0
        target_ee_pose = np.linalg.inv(world_t_bases[rob_i]) @ world_t_ee_pose
        target_ee_pose[:3, :3] = np.array(
            [
                [np.sin(theta), 0.0, np.cos(theta)],
                [0.0, 1.0, 0.0],
                [-np.cos(theta), 0.0, np.sin(theta)],
            ]
        )
        target_ee_pose[0, 3] = np.clip(target_ee_pose[0, 3], 0.25, 0.6)
        target_ee_pose[1, 3] = np.clip(target_ee_pose[1, 3], -0.2, 0.2)
        target_ee_pose[2, 3] = 0.02

        world_t_ee_pose_clip = world_t_bases[rob_i] @ target_ee_pose
        target_xy_clip[rob_i * 2 : rob_i * 2 + 2] = world_t_ee_pose_clip[:2, 3]

        # Get current joint positions
        ik_init_joint = np.concatenate(
            [curr_puppet_joint[7 * rob_i : 7 * rob_i + 6], np.zeros(2)]
        )

        # Compute current end-effector pose
        curr_ee_pose = kin_helper.compute_fk_from_link_idx(
            ik_init_joint, [kin_helper.sapien_eef_idx]
        )[0]

        # PID control
        pid_ee_pose = target_ee_pose.copy()
        acceleration = k_p * (target_ee_pose[:3, 3] - curr_ee_pose[:3, 3]) + k_v * (
            np.zeros(3) - curr_vel[rob_i * 3 : rob_i * 3 + 3]
        )
        acceleration = np.clip(acceleration, -acc_lim, acc_lim)
        next_vel = acceleration * dt + curr_vel[rob_i * 3 : rob_i * 3 + 3]
        next_vel = np.clip(next_vel, -vel_lim, vel_lim)
        avg_vel = (next_vel + curr_vel[rob_i * 3 : rob_i * 3 + 3]) / 2.0
        pid_ee_pose[:3, 3] = curr_ee_pose[:3, 3] + avg_vel * dt
        curr_vel[rob_i * 3 : rob_i * 3 + 3] = next_vel

        # Inverse kinematics
        ik_joint = kin_helper.compute_ik_from_mat(ik_init_joint, pid_ee_pose)
        puppet_target_state[7 * rob_i : 7 * rob_i + 6] = ik_joint[:6]
        puppet_target_state[7 * rob_i + 6] = 0.0  # Gripper closed

    return puppet_target_state, target_xy_clip
# === END REFERENCE ===


# === REFERENCE: sim_aloha_dataset_collection_scripted.py:109-134 (verbatim) ===
def get_current_arm_positions(
    obs: dict, kin_helper: KinHelper, world_t_bases: np.ndarray
) -> np.ndarray:
    """Get current end-effector positions for both arms in left base frame."""
    # Extract joint positions
    left_qpos = obs["qpos"][:7]
    right_qpos = obs["qpos"][7:]

    # Compute forward kinematics
    left_qpos_extended = np.concatenate([left_qpos, left_qpos[6:7]])
    right_qpos_extended = np.concatenate([right_qpos, right_qpos[6:7]])

    left_ee_pose = kin_helper.compute_fk_from_link_idx(
        left_qpos_extended, [kin_helper.sapien_eef_idx]
    )[0]
    right_ee_pose = kin_helper.compute_fk_from_link_idx(
        right_qpos_extended, [kin_helper.sapien_eef_idx]
    )[0]
    world_t_left_ee = world_t_bases[0] @ left_ee_pose
    world_t_right_ee = world_t_bases[1] @ right_ee_pose

    # Extract XY positions
    left_xy = world_t_left_ee[:2, 3]
    right_xy = world_t_right_ee[:2, 3]

    return np.concatenate([left_xy, right_xy])
# === END REFERENCE ===
# NOTE: despite the docstring ("left base frame"), with world_t_bases built
# from obs left_base/right_base these are WORLD-frame XY — same quantity the
# collector stored in obs/ee_pos, rebuilt as the WM training action
# (sim_aloha_dataset.py:96-100).


# Ported from SimAlohaPushTEnv.compute_init_state
# (interactive_world_sim/environments/sim_aloha_pusht_env.py:222-247)
def compute_init_state_from_hdf5(hdf5_file_path: str, t: int = 0) -> np.ndarray:
    """Build the 23-d qpos [left 6+2, right 6+2, T 7] for a demo frame."""
    hdf5_data, _ = load_dict_from_hdf5(hdf5_file_path)
    env_state = hdf5_data["env_state"][t]
    joint_qpos = hdf5_data["obs"]["joint_pos"][t]
    qpos = np.concatenate([joint_qpos, env_state])

    left_arm = qpos[:6]
    right_arm = qpos[7:13]
    left_gripper_joint = qpos[6]
    left_gripper_pos = convert_puppet_from_joint_to_position(left_gripper_joint)
    left_gripper_qpos = np.array([left_gripper_pos, left_gripper_pos])
    right_gripper_joint = qpos[13]
    right_gripper_pos = convert_puppet_from_joint_to_position(right_gripper_joint)
    right_gripper_qpos = np.array([right_gripper_pos, right_gripper_pos])
    robot_qpos = np.concatenate(
        [
            left_arm,
            left_gripper_qpos,
            right_arm,
            right_gripper_qpos,
        ]
    )
    new_qpos = np.concatenate([robot_qpos, qpos[14:]])

    return new_qpos


def quat_wxyz_to_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


@dataclass
class ExecutorStepResult:
    achieved_ee_world: np.ndarray  # (4,) [Lx,Ly,Rx,Ry] world m, FK AFTER step
    frame_u8: np.ndarray  # (128,128,3) uint8 RGB, collector preprocessing
    t_pose: tuple  # (x, y, yaw_rad) physics ground truth
    target_xy_clip: np.ndarray  # (4,) workspace-clipped commanded target
    joint_cmd: np.ndarray  # (14,) puppet joint command (debug)


class SimPushTExecutor:
    """Serial, stateful MuJoCo executor. High-level gives a position target;
    track() runs n_substeps low-level 0.02s PID steps (one WM action step =
    frame_stride substeps = 0.1s for stride-5)."""

    def __init__(self, seed: int = 0):
        self.env = AlohaEnv("pusht")
        self.env.reset(seed=seed)  # one-time; T pose irrelevant, reset_to_frame overwrites full qpos
        self.kin_helper = KinHelper(robot_name="trossen_vx300s")
        self.curr_vel = np.zeros(6)  # collector: persistent 3-D vel per arm
        self.dt = COLLECTOR_DT
        obs = self._obs()
        left_base = obs["left_base"][None]
        right_base = obs["right_base"][None]
        left_base_mat = pose_convert(left_base, PoseType.POS_QUAT, PoseType.MAT)[0]
        right_base_mat = pose_convert(right_base, PoseType.POS_QUAT, PoseType.MAT)[0]
        self.world_t_bases = np.stack([left_base_mat, right_base_mat])

    # -- internals ---------------------------------------------------------
    def _obs(self) -> dict:
        return self.env._env.task.get_observation(self.env._env.physics)  # noqa

    @property
    def _physics(self):
        return self.env._env.physics  # noqa

    # -- state control -----------------------------------------------------
    def reset_to_frame(self, hdf5_path: str, t: int) -> None:
        """Restore a demo frame's full qpos; zero qvel; clear PID state.

        qvel isn't stored in the hdf5 (documented caveat: mm-scale replay
        transient, gated by G1). Stale ctrl needs no handling — every step
        goes through AlohaEnv.step -> task.before_step, which overwrites
        ctrl from our joint command before physics advances.
        """
        qpos = compute_init_state_from_hdf5(hdf5_path, t)
        assert qpos.shape == (23,), qpos.shape
        ph = self._physics
        ph.data.qpos[:] = qpos
        ph.data.qvel[:] = 0.0
        ph.forward()
        self.curr_vel[:] = 0.0


    def _pid_substep(self, target_xy_world: np.ndarray) -> ExecutorStepResult:
        """LOW-LEVEL: one 0.02s PID step toward a world-frame [Lx,Ly,Rx,Ry]
        target, re-evaluated from current qpos + persistent curr_vel — so
        track()'s substeps form a closed-loop PID, not open-loop repetition."""
        target = np.asarray(target_xy_world, dtype=np.float64).reshape(4)
        obs = self._obs()
        joint_cmd, target_xy_clip = trajectory_to_joint_actions(
            target,
            self.world_t_bases,
            self.kin_helper,
            obs["qpos"][:14],
            self.curr_vel,
            self.dt,
            COLLECTOR_K_P,
            COLLECTOR_K_V,
            COLLECTOR_ACC_LIM,
            COLLECTOR_VEL_LIM,
        )
        self.env.step(joint_cmd)  # one 0.02s env step (dt=0.1 is PID lookahead)
        obs_after = self._obs()
        achieved = get_current_arm_positions(
            obs_after, self.kin_helper, self.world_t_bases
        )
        return ExecutorStepResult(
            achieved_ee_world=achieved.astype(np.float32),
            frame_u8=self._preprocess(obs_after["images"]["top_pov"]),
            t_pose=self.get_t_pose(),
            target_xy_clip=target_xy_clip.astype(np.float32),
            joint_cmd=joint_cmd.astype(np.float32),
        )

    def track(self, target_xy_world: np.ndarray, n_substeps: int
              ) -> ExecutorStepResult:
        """HIGH-LEVEL: drive n_substeps closed-loop PID steps (each 0.02s /
        one env.step) toward a single target; curr_vel persists across
        substeps. Returns the FINAL substep's result — what the WM
        re-encodes for one action step (n_substeps = frame_stride)."""
        assert int(n_substeps) >= 1, f"n_substeps must be >= 1, got {n_substeps}"
        res = None
        for _ in range(int(n_substeps)):
            res = self._pid_substep(target_xy_world)
        return res

    # -- readouts ----------------------------------------------------------
    def get_achieved_ee(self) -> np.ndarray:
        """FK of the CURRENT state — the WM's colocated action quantity."""
        return get_current_arm_positions(
            self._obs(), self.kin_helper, self.world_t_bases
        ).astype(np.float32)

    def render_frame(self) -> np.ndarray:
        """(128,128,3) uint8 RGB via the collector's exact preprocessing."""
        return self._preprocess(self._obs()["images"]["top_pov"])

    def get_t_pose(self) -> tuple:
        """(x, y, yaw_rad) ground truth of the T free joint."""
        tq = np.array(self._physics.named.data.qpos["pusht_joint"])
        return (float(tq[0]), float(tq[1]), quat_wxyz_to_yaw(tq[3:7]))

    @staticmethod
    def _preprocess(img_480x640: np.ndarray) -> np.ndarray:
        # collector :409-412: center_crop to square then resize 128, INTER_AREA
        crop_img = center_crop(img_480x640, (128, 128))
        return cv2.resize(crop_img, (128, 128), interpolation=cv2.INTER_AREA)
