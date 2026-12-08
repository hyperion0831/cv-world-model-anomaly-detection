"""MuJoCo executor with a render-free planning path.

The main stack's ``env/sim_pusht_executor.SimPushTExecutor`` renders three camera images per
0.02 s substep -- two inside ``_obs()``, one inside ``AlohaEnv.step`` -- and planning throws
all of them away. Measured on this machine:

    physics.step()                       0.056 ms
    _obs()  (renders)                    1.809 ms   x2 per substep
    env.step(cmd)  (renders + formats)   2.504 ms
    trajectory_to_joint_actions (IK)     0.098 ms
    _preprocess(render)                  0.299 ms
    ------------------------------------------------
    _pid_substep total                   6.863 ms
    what planning actually needs        ~0.160 ms

Hence two step functions here:

    substep_plan   qpos -> IK -> physics. No render, no observation dict, no FK readback.
    substep_exec   the full thing, for the action that is actually executed and recorded.

They must produce IDENTICAL physics. ``check_step_equivalence`` is the reason that claim is
allowed: it runs both from the same restored state and compares the whole simulator state
bitwise. Two traps it exists to catch:

  1. ``obs['qpos']`` is NOT ``physics.data.qpos[:14]`` -- they differ by 1.498 because the
     gripper joints are rescaled. Reading raw qpos in the fast path feeds the PID a wrong
     input, and nothing errors.
  2. Bypassing ``AlohaEnv.step`` means hand-rolling dm_control's ``Environment.step``. What
     that method does besides before/step/after cannot be settled by reading it.

STATE
  ``get_state()`` is MuJoCo's own ``mjSTATE_INTEGRATION`` plus ``curr_vel``. Both halves are
  load-bearing and were established by measurement, not taste:
    - qpos|qvel alone leaves ``qacc_warmstart`` behind (the constraint solver warm-starts
      from the previous solve), which showed up as a 2.8e-8 mismatch between two identical
      rollouts and grew to 0.45 over 60 contact-rich steps;
    - ``curr_vel`` is the PID's persistent velocity and lives on this object, not in
      ``physics.data``; dropping it diverges by 1.5.
  float64 throughout: a float32 round-trip alone breaks exactness.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

# Pure functions reused rather than copied: kinematics is the last thing that should exist
# in two versions. Only the control flow is new here.
from env.sim_pusht_executor import (
    COLLECTOR_ACC_LIM,
    COLLECTOR_DT,
    COLLECTOR_K_P,
    COLLECTOR_K_V,
    COLLECTOR_VEL_LIM,
    compute_init_state_from_hdf5,
    get_current_arm_positions,
    quat_wxyz_to_yaw,
    trajectory_to_joint_actions,
)

T_JOINT_NAME = "pusht_joint"


@dataclass
class ExecResult:
    achieved_ee_world: np.ndarray     # (4,) FK of the arms after the step
    frame_u8: np.ndarray              # (128,128,3) RGB, the collector's preprocessing
    t_pose: tuple[float, float, float]
    target_xy_clip: np.ndarray
    joint_cmd: np.ndarray


class FastExecutor:
    """Serial, stateful MuJoCo PushT executor. One instance == one physics world."""

    def __init__(self, seed: int = 0) -> None:
        import mujoco
        from gym_aloha.env import AlohaEnv
        from interactive_world_sim.utils.pose_utils import PoseType, pose_convert
        from yixuan_utilities.kinematics_helper import KinHelper

        self.env = AlohaEnv("pusht")
        self.env.reset(seed=seed)     # one-time; reset_to_frame overwrites the full qpos
        self.kin_helper = KinHelper(robot_name="trossen_vx300s")
        self.curr_vel = np.zeros(6)
        self.dt = COLLECTOR_DT

        self._mj = mujoco
        self._dm = self.env._env                       # dm_control Environment
        self._task = self._dm.task
        self._physics = self._dm.physics
        # dm_control runs several physics steps per control step; the count is what
        # AlohaEnv.step relies on and what the fast path has to reproduce.
        self._n_sub_steps = int(getattr(self._dm, "_n_sub_steps", 1))

        m = self._physics.model
        d = self._physics.data
        self._m = m.ptr if hasattr(m, "ptr") else m
        self._d = d.ptr if hasattr(d, "ptr") else d
        self._spec = int(mujoco.mjtState.mjSTATE_INTEGRATION)
        self.n_mj = int(mujoco.mj_stateSize(self._m, self._spec))
        self._qpos_off = int(
            mujoco.mj_stateSize(self._m, int(mujoco.mjtState.mjSTATE_TIME)))
        self.nq = int(d.qpos.shape[0])
        self.nv = int(d.qvel.shape[0])
        self.n_pid = int(self.curr_vel.size)
        self.state_dim = self.n_mj + self.n_pid
        self._t_adr = self._find_t_qpos_adr()

        obs = self._obs()
        left = pose_convert(obs["left_base"][None], PoseType.POS_QUAT, PoseType.MAT)[0]
        right = pose_convert(obs["right_base"][None], PoseType.POS_QUAT, PoseType.MAT)[0]
        self.world_t_bases = np.stack([left, right])

        # a wrong joint address would corrupt every reward without erroring
        got = self.t_pose_from_qpos(np.asarray(d.qpos, dtype=np.float64)[None])
        want = self.get_t_pose()
        if not max(abs(float(got[i][0]) - want[i]) for i in range(3)) < 1e-12:
            raise RuntimeError(
                f"{T_JOINT_NAME} qpos address {self._t_adr} disagrees with the live "
                "readout; the MuJoCo model changed")

    # -- introspection ---------------------------------------------------

    def _find_t_qpos_adr(self) -> int:
        try:
            return int(self._physics.named.model.jnt_qposadr[T_JOINT_NAME])
        except Exception:
            jid = self._mj.mj_name2id(
                self._m, self._mj.mjtObj.mjOBJ_JOINT, T_JOINT_NAME)
            if jid < 0:
                raise RuntimeError(f"joint {T_JOINT_NAME!r} not in the model")
            return int(self._physics.model.jnt_qposadr[jid])

    def t_pose_from_qpos(
        self, qpos: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(B, nq) -> (x, y, yaw_rad)``. Same formula as quat_wxyz_to_yaw, vectorized."""
        a = self._t_adr
        q = qpos[:, a + 3:a + 7]
        yaw = np.arctan2(2.0 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]),
                         1.0 - 2.0 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        return qpos[:, a + 0], qpos[:, a + 1], yaw

    def _obs(self) -> dict:
        """The full observation, renders included. Execution path only."""
        return self._task.get_observation(self._physics)

    # -- state -----------------------------------------------------------

    def get_state(self, out: np.ndarray | None = None) -> np.ndarray:
        v = np.empty(self.state_dim, dtype=np.float64) if out is None else out
        self._mj.mj_getState(self._m, self._d, v[:self.n_mj], self._spec)
        v[self.n_mj:] = self.curr_vel
        return v

    def set_state(self, z: np.ndarray) -> None:
        v = np.ascontiguousarray(z, dtype=np.float64).ravel()
        if v.shape != (self.state_dim,):
            raise ValueError(f"state must be ({self.state_dim},); got {v.shape}")
        self._mj.mj_setState(self._m, self._d, v[:self.n_mj], self._spec)
        # forward() refreshes what the controller reads before it steps. It re-solves from
        # the restored warmstart and lands on the same answer, so restore is idempotent
        # everywhere except that solver block, at ~1e-13.
        self._physics.forward()
        self.curr_vel[:] = v[self.n_mj:]

    def reset_to_frame(self, hdf5_path: str, t: int) -> None:
        """Restore a demo frame's full qpos; zero qvel; clear the controller."""
        qpos = compute_init_state_from_hdf5(hdf5_path, t)
        assert qpos.shape == (23,), qpos.shape
        ph = self._physics
        ph.data.qpos[:] = qpos
        ph.data.qvel[:] = 0.0
        ph.forward()
        self.curr_vel[:] = 0.0

    # -- stepping --------------------------------------------------------

    def _joint_cmd(self, target_xy_world: np.ndarray, qpos14: np.ndarray):
        return trajectory_to_joint_actions(
            np.asarray(target_xy_world, dtype=np.float64).reshape(4),
            self.world_t_bases, self.kin_helper, qpos14, self.curr_vel, self.dt,
            COLLECTOR_K_P, COLLECTOR_K_V, COLLECTOR_ACC_LIM, COLLECTOR_VEL_LIM)

    def _advance_physics(self, joint_cmd: np.ndarray) -> None:
        """dm_control's Environment.step minus the reward and the observation.

        Those two are the only parts that render, and neither feeds back into the physics.
        """
        self._task.before_step(joint_cmd, self._physics)
        for _ in range(self._n_sub_steps):
            self._physics.step()
        self._task.after_step(self._physics)

    def substep_plan(self, target_xy_world: np.ndarray) -> None:
        """One 0.02 s PID substep, nothing observed. ``curr_vel`` is mutated in place by
        ``trajectory_to_joint_actions``, exactly as on the execution path."""
        qpos14 = self._task.get_qpos(self._physics)      # NOT physics.data.qpos[:14]
        joint_cmd, _ = self._joint_cmd(target_xy_world, qpos14)
        self._advance_physics(joint_cmd)

    def substep_exec(self, target_xy_world: np.ndarray) -> ExecResult:
        """One 0.02 s PID substep with the frame and the FK readback."""
        obs = self._obs()
        joint_cmd, target_clip = self._joint_cmd(target_xy_world, obs["qpos"][:14])
        self._advance_physics(joint_cmd)
        obs_after = self._obs()
        return ExecResult(
            achieved_ee_world=get_current_arm_positions(
                obs_after, self.kin_helper, self.world_t_bases).astype(np.float32),
            frame_u8=self._preprocess(obs_after["images"]["top_pov"]),
            t_pose=self.get_t_pose(),
            target_xy_clip=target_clip.astype(np.float32),
            joint_cmd=joint_cmd.astype(np.float32),
        )

    def track_plan(self, target_xy_world: np.ndarray, n_substeps: int) -> None:
        for _ in range(int(n_substeps)):
            self.substep_plan(target_xy_world)

    def track_exec(self, target_xy_world: np.ndarray, n_substeps: int) -> ExecResult:
        assert int(n_substeps) >= 1
        res = None
        for _ in range(int(n_substeps)):
            res = self.substep_exec(target_xy_world)
        return res      # type: ignore[return-value]

    # -- readouts --------------------------------------------------------

    def get_achieved_ee(self) -> np.ndarray:
        return get_current_arm_positions(
            self._obs(), self.kin_helper, self.world_t_bases).astype(np.float32)

    def get_t_pose(self) -> tuple[float, float, float]:
        tq = np.array(self._physics.named.data.qpos[T_JOINT_NAME])
        return (float(tq[0]), float(tq[1]), quat_wxyz_to_yaw(tq[3:7]))

    def render_frame(self) -> np.ndarray:
        return self._preprocess(self._obs()["images"]["top_pov"])

    def env_state(self) -> np.ndarray:
        """The 7-d T free-joint pose, in the demo hdf5's own schema."""
        a = self._t_adr
        return np.asarray(
            self._physics.data.qpos[a:a + 7], dtype=np.float32).copy()

    def joint_pos(self) -> np.ndarray:
        return np.asarray(self._task.get_qpos(self._physics), dtype=np.float32).copy()

    @staticmethod
    def _preprocess(img_480x640: np.ndarray) -> np.ndarray:
        """=== REFERENCE === env/sim_pusht_executor.py:_preprocess (collector :409-412)."""
        from yixuan_utilities.draw_utils import center_crop
        crop = center_crop(img_480x640, (128, 128))
        return cv2.resize(crop, (128, 128), interpolation=cv2.INTER_AREA)


# ── equivalence check ────────────────────────────────────────────────────


def check_step_equivalence(
    hdf5: str = "data/mujoco/pusht/val/episode_2.hdf5",
    frame: int = 45,
    n_substeps: int = 150,
    scale: float = 0.01,
    seed: int = 0,
) -> dict[str, Any]:
    """Fast vs full stepping, from the same restored state, compared bitwise.

    ``n_substeps`` defaults to a whole H=30 action sequence, not one step: a 2.8e-8
    discrepancy is invisible at one step and reaches 0.45 by step 60 under contact.

    Also runs the negative control -- ``physics.data.qpos[:14]`` in place of
    ``task.get_qpos`` -- which MUST diverge, otherwise this check could be passing
    vacuously.
    """
    import time

    ex = FastExecutor(seed=0)
    ex.reset_to_frame(hdf5, frame)
    rng = np.random.default_rng(seed)
    base = ex.get_achieved_ee().astype(np.float64)
    # float32 targets: the planner emits float32 and both paths unnormalize through it
    targets = (base[None] + np.cumsum(
        rng.normal(0.0, scale, size=(n_substeps, 4)), axis=0)).astype(np.float32)
    z0 = ex.get_state().copy()

    def run(step_fn, timed: bool = False) -> tuple[np.ndarray, float]:
        ex.set_state(z0)
        t0 = time.perf_counter()
        for t in range(n_substeps):
            step_fn(targets[t])
        dt = (time.perf_counter() - t0) / n_substeps * 1000.0
        return ex.get_state().copy(), dt

    z_exec, ms_exec = run(lambda a: ex.substep_exec(a))
    z_plan, ms_plan = run(lambda a: ex.substep_plan(a))

    def bad_step(a):
        qpos14 = np.asarray(ex._physics.data.qpos, dtype=np.float64)[:14]
        cmd, _ = ex._joint_cmd(a, qpos14)
        ex._advance_physics(cmd)

    z_bad, _ = run(bad_step)

    return {
        "n_substeps": n_substeps,
        "max_abs_diff": float(np.abs(z_exec - z_plan).max()),
        "bitwise_equal": bool(np.array_equal(z_exec, z_plan)),
        "negative_control_diff": float(np.abs(z_exec - z_bad).max()),
        "ms_per_substep_exec": ms_exec,
        "ms_per_substep_plan": ms_plan,
        "speedup": ms_exec / ms_plan if ms_plan else float("nan"),
    }


__all__ = ["FastExecutor", "ExecResult", "check_step_equivalence"]
