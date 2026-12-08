"""local_ctrl.py (ADDED 2026-11-20) -- LOCAL CONTROLLERS for the world-model envs: the command a policy sends -> the pose the arm
actually reaches, so that a dream feeds the world model what it was trained on.

User 11-20: "训练的时候我们的WM记录的是achieved pos而不是我们实际输入的action ... 我们应该在本地也有一个local controller模拟出real env
arm和mujoco可能存在的滞后。否则迁移就会出现问题", then "我希望部署这个改进，包括robotwin和mujoco以及real aloha环境".

WHY. The world models are trained on ACHIEVED end-effector poses (the bottle's gripper dim excepted: commanded). A
dream used to feed them the policy's COMMAND as if the arm had reached it (rl/dice/wm_env.py step_abs, "S1"), with no lag and no
speed limit. Measured on the bottle (outputs/diagnostics/cmd_vs_achieved_20261120/step1_replay): in a dream the wrist is 74 mm
from where physics has it at the same step and the gripper closes 62 steps early; fed the achieved poses, the world model's
frames are closer to a physics episode than a second physics run of the same policy is.

WHAT. One controller object per env. All poses are in the layout and normalised units of the command the world model consumes
(the output of the env's _sanitise: PushT [xL yL xR yR], bottle 8-d ee8):
    reset(state, meta)   the arm is at rest at `state` (the pose the env reports after its warm-up window)
    step(target)         one env step (0.1 s) towards `target`; returns the pose reached. The controller keeps its own state
                         (joint positions / velocities, filters) between steps.
With a controller, the env reports the REACHED pose as `state`, so an increment action is added to the reached pose -- the
convention of the MuJoCo and RoboTwin physics envs (user 11-20, decision 1).

A controller models the arm in FREE SPACE. What it cannot know is the load of a contact the world model draws (the T being
pushed, the bottle being carried): there the real arm is slower than the controller says.

SWITCH. env.specific.local_ctrl (a mapping, see build()); absent / null = no controller = the behaviour before 2026-11-20,
bit for bit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def _abs(p) -> str:
    p = Path(str(p))
    return str(p if p.is_absolute() else REPO_ROOT / p)


class LocalController:
    """The interface (module text). `kind` names the model in logs and run records."""
    kind = "none"

    def reset(self, state: np.ndarray, meta: dict | None = None) -> None:
        raise NotImplementedError

    def step(self, target: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass


# ---- MuJoCo PushT ------------------------------------------------------------------------------------------------------------
class MujocoPushTArm(LocalController):
    """The MuJoCo PushT env's own arms: env/fast_executor.FastExecutor (Yixuan's collection controller, verbatim: task-space PD
    k_p 50 / k_v 10 / dt 0.1 with the end-effector velocity clamped to 0.04, IK, MuJoCo's joint position actuators) stepped
    `frame_stride` 0.02 s substeps per env step -- what rl/dice/wrapper.IWSPushTImageWrapper.step_abs runs -- with the T parked
    out of reach. In free space this is the simulator the policy is evaluated in, bit for bit; it lacks the T's resistance.
    reset: the bank's own warm-up, replayed -- the env's base frame (initial_hdf5 / initial_frame, where every MuJoCo episode
    and every bank window starts), then the arms held where that frame left them for `warmup_substeps` (env/mj_warmup.py:
    SETTLE_SUBSTEPS 10 + (WARMUP_LEN 10 - 1) x stride 5 = 55), so the arm's joint and controller state is the one behind the
    window's last pose. `reset_err_mm` = how far that is from the `state` the env reports (0 for a bank made that way); a
    `state` further than `retarget_mm` away (a bank from other starts) is reached by holding the arms AT it until they rest."""
    kind = "mujoco_pusht"
    PARK = np.array([3.0, 3.0, 1.0])               # m, the T's parking place (re-applied before every env step: it falls ~5 cm in one)

    def __init__(self, norm, initial_hdf5: str, initial_frame: int, frame_stride: int = 5, warmup_substeps: int = 55,
                 retarget_mm: float = 0.5, settle_max: int = 500, seed: int = 0) -> None:
        from env.fast_executor import FastExecutor
        from env.sim_pusht_executor import get_current_arm_positions
        self.norm, self._fk = norm, get_current_arm_positions
        self.hdf5, self.frame, self.stride = _abs(initial_hdf5), int(initial_frame), int(frame_stride)
        self.warmup, self.retarget, self.settle_max = int(warmup_substeps), float(retarget_mm) * 1e-3, int(settle_max)
        self.ex = FastExecutor(seed=int(seed))
        jid = self.ex._mj.mj_name2id(self.ex._m, self.ex._mj.mjtObj.mjOBJ_JOINT, "pusht_joint")
        self._t_dof = int(self.ex._physics.model.jnt_dofadr[jid])
        self.reset_err_mm, self.settle_substeps = 0.0, 0

    def _park(self) -> None:
        ph, a = self.ex._physics, self.ex._t_adr
        ph.data.qpos[a:a + 3] = self.PARK
        ph.data.qvel[self._t_dof:self._t_dof + 6] = 0.0

    def _ee(self) -> np.ndarray:                   # world xy of both arms (4,), no render
        ex = self.ex
        return np.asarray(self._fk({"qpos": ex._task.get_qpos(ex._physics)}, ex.kin_helper, ex.world_t_bases), np.float64)

    def reset(self, state: np.ndarray, meta: dict | None = None) -> None:
        self.ex.reset_to_frame(self.hdf5, self.frame)
        self._park()
        self.ex._physics.forward()
        want = np.asarray(self.norm.unnormalize(np.asarray(state, np.float64).reshape(4)), np.float64)
        hold, n = self._ee(), 0
        while n < self.warmup:                     # the bank's settle + hold (module text)
            k = min(self.stride, self.warmup - n)
            self._park()
            self.ex.track_plan(hold, k)
            n += k
        prev = self._ee()
        while np.abs(prev - want).max() > self.retarget and n < self.warmup + self.settle_max:
            self._park()
            self.ex.track_plan(want, self.stride)
            n += self.stride
            cur = self._ee()
            if np.abs(cur - prev).max() < 2e-5:    # at rest (a held arm stops ~1 mm short of its target: the actuators' offset)
                break
            prev = cur
        self.settle_substeps = n
        self.reset_err_mm = float(1000 * np.linalg.norm((self._ee() - want).reshape(2, 2), axis=1).max())

    def step(self, target: np.ndarray) -> np.ndarray:
        self._park()
        self.ex.track_plan(np.asarray(self.norm.unnormalize(np.asarray(target, np.float64).reshape(4)), np.float64), self.stride)
        return np.asarray(self.norm.normalize(self._ee()), np.float64)

    def close(self) -> None:
        self.ex = None


# ---- real ALOHA PushT --------------------------------------------------------------------------------------------------------
class RealAlohaLag(LocalController):
    """The real ALOHA puppets under the collector's command path, per axis in world metres. Each env step = `ticks` 0.02 s
    ticks of interactive_world_sim/real_world/aloha_bimanual_puppet.py: the joint command moves `gain` of the way to the IK of
    the target (its code: 0.2 new + 0.8 old), and the position servo follows the command by `servo` of the gap per tick
    (fitted on data v2: outputs/diagnostics/cmd_vs_achieved_20261120/step2_controller; 0.25). `dead_ticks` = ticks of a step
    still spent on the previous command (the fit prefers 0). The puppet's 1 rad/s joint limit and its IK are not modelled: a
    joint-space version was no better on the data. KNOWN GAP: on held-out teleop data this leaves ~3 mm per axis (median,
    free-running) unexplained, against 4.2 mm with no controller."""
    kind = "real_aloha"

    def __init__(self, norm, gain: float = 0.2, servo: float = 0.25, ticks: int = 5, dead_ticks: int = 0) -> None:
        self.norm, self.gain, self.servo, self.ticks, self.dead = norm, float(gain), float(servo), int(ticks), int(dead_ticks)
        self.x = self.e = self.prev = None

    def reset(self, state: np.ndarray, meta: dict | None = None) -> None:
        w = np.asarray(self.norm.unnormalize(np.asarray(state, np.float64).reshape(-1)), np.float64)
        self.x, self.e, self.prev = w.copy(), w.copy(), w.copy()

    def step(self, target: np.ndarray) -> np.ndarray:
        c = np.asarray(self.norm.unnormalize(np.asarray(target, np.float64).reshape(-1)), np.float64)
        for k in range(self.ticks):
            self.x = self.x + self.gain * ((self.prev if k < self.dead else c) - self.x)
            self.e = self.e + self.servo * (self.x - self.e)
        self.prev = c
        return np.asarray(self.norm.normalize(self.e), np.float64)


# ---- RoboTwin (bottle) -------------------------------------------------------------------------------------------------------
class RobotwinSimArm(LocalController):
    """The RoboTwin simulator's own left arm and driver (sim/robotwin/ee8_driver.EE8Driver: IK seeded with the commanded
    joints, the joint drive ramped over 25 substeps) in a CHILD PROCESS of the simulator's python and code tree
    (rl/dice/robotwin_ctrl_server.py), with the bottle moved out of reach. Before the arm touches anything this is physics,
    bit for bit (step2_controller: 0.00 mm before the gripper closes, 5 mm median after -- the arm carries no bottle here);
    6 ms per step, 0.5 GB of GPU memory and 1.6 GB of RAM per env. Poses: the 8-d normalised ee8 the world model consumes
    (the reached wrist pose + the COMMANDED gripper).
    reset: the scene of the draw's physics start (start id = the draw's index, or meta[start_key]), then the arm is driven to
    the reported start pose and held there until it rests (a dream starts at the demo's frame 8, physics at frame 0)."""
    kind = "robotwin_sim"
    server = "robotwin_ctrl_server.py"      # CHANGED (2026-11-26): the child's script and its extra argv, a subclass's hook
    server_argv: tuple = ()                 # (RobotwinBimArm); the bottle's command line is unchanged

    def __init__(self, python: str, sim_repo: str, robotwin_root: str, gpu=None, start_key: str = "reset_idx",
                 settle_mm: float = 0.5, settle_max: int = 40, boot_timeout: float = 240.0, log: str | None = None) -> None:
        import os
        import subprocess
        import tempfile
        from multiprocessing.connection import Listener
        self.start_key, self.settle_mm, self.settle_max = str(start_key), float(settle_mm), int(settle_max)
        self._dir = tempfile.mkdtemp(prefix="rtctrl_")
        addr = os.path.join(self._dir, "sock")
        self._listener = Listener(addr, family="AF_UNIX")
        env = dict(os.environ, IWS_REPO=_abs(sim_repo), ROBOTWIN_ROOT=str(robotwin_root), PYTHONDONTWRITEBYTECODE="1",
                   PYTHONPATH=os.pathsep.join([_abs(sim_repo), os.path.join(_abs(sim_repo), "external", "dice-rl")]))
        env.pop("PYOPENGL_PLATFORM", None)
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        self._log = open(log, "ab") if log else subprocess.DEVNULL
        self._proc = subprocess.Popen([str(python), "-u", str(Path(__file__).with_name(self.server)), addr, *self.server_argv],
                                      env=env, stdout=self._log, stderr=subprocess.STDOUT, start_new_session=True)
        self._listener._listener._socket.settimeout(float(boot_timeout))
        self._conn = self._listener.accept()
        self.reset_err_mm, self.settle_steps = 0.0, 0

    def _call(self, *msg):
        self._conn.send(msg)
        tag, val = self._conn.recv()
        if tag != "ok":
            raise RuntimeError(f"robotwin controller child: {val}")
        return val

    def reset(self, state: np.ndarray, meta: dict | None = None) -> None:
        sid = int((meta or {}).get(self.start_key, 0))
        r = self._call("reset", sid, np.asarray(state, np.float64).tolist(), self.settle_mm, self.settle_max)
        self.reset_err_mm, self.settle_steps = float(r["err_mm"]), int(r["steps"])

    def step(self, target: np.ndarray) -> np.ndarray:
        return np.asarray(self._call("step", np.asarray(target, np.float64).tolist()), np.float64)

    def close(self) -> None:
        try:
            self._conn.send(("close",))
        except Exception:
            pass
        try:
            self._proc.wait(timeout=10)
        except Exception:
            self._proc.kill()
        self._listener.close()


# CHANGED (ADDED 2026-11-26; user: "给所有robotwin的iws都部署类似于adjust bottle那种low controller"): the two-arm RoboTwin tasks
class RobotwinBimArm(RobotwinSimArm):
    """handover_block (task "hb") / lift_pot ("lp"): the RoboTwin simulator's TWO arms and their bim8 driver (lp_sim.BiDriver, the
    physics env's step path: the command clipped to the task's physics box, each link6 position target held at the task's locked
    orientation) in a child process (rl/dice/robotwin_bim8_ctrl_server.py), every task object out of reach. Poses: 8-d
    [xL yL zL gL xR yR zR gR], the reached link6 positions + the COMMANDED grippers. `norm` = None: raw world units (m) in and out
    (the teleop); an ActionNormalizer: the env's normalised units, converted to raw and back here (the simulator's affine is not
    the world model's for these tasks). reset: the scene of physics start meta[start_key] (default 0), the arms driven to `state`
    and held until they rest; reset_state = where they rest."""
    kind = "robotwin_bim8"
    server = "robotwin_bim8_ctrl_server.py"

    def __init__(self, task: str, python: str, sim_repo: str, robotwin_root: str, norm=None, **kw) -> None:
        assert task in ("hb", "lp"), task
        self.task, self.norm = task, norm
        self.server_argv = (task,)
        self.reset_state = None
        super().__init__(python, sim_repo, robotwin_root, **kw)

    def _raw(self, a) -> np.ndarray:
        a = np.asarray(a, np.float64).reshape(8)
        return a if self.norm is None else np.asarray(self.norm.unnormalize(a), np.float64)

    def _env(self, r) -> np.ndarray:
        r = np.asarray(r, np.float64).reshape(8)
        return r if self.norm is None else np.asarray(self.norm.normalize(r), np.float64)

    def reset(self, state: np.ndarray, meta: dict | None = None) -> None:
        sid = int((meta or {}).get(self.start_key, 0))
        r = self._call("reset", sid, self._raw(state).tolist(), self.settle_mm, self.settle_max)
        self.reset_err_mm, self.settle_steps = float(r["err_mm"]), int(r["steps"])
        self.reset_state = self._env(r["state"])

    def step(self, target: np.ndarray) -> np.ndarray:
        return self._env(self._call("step", self._raw(target).tolist()))

    def diag(self) -> dict:
        """The last step's driver report per arm: {left|right: {ik_ok, guard, track_mm, rot_deg, iters}}."""
        return self._call("diag")


def build(cfg, **ctx) -> LocalController | None:
    """env.specific.local_ctrl -> a controller, or None when it is absent / null / {kind: none}. `ctx` = what the env knows
    (its normaliser ...). cfg: {kind: mujoco_pusht, initial_hdf5, initial_frame, frame_stride} | {kind: real_aloha, gain, servo}
    | {kind: robotwin_sim, python, sim_repo, robotwin_root, gpu} | {kind: robotwin_bim8, task, python, sim_repo, robotwin_root, gpu}."""
    if cfg is None:
        return None
    cfg = dict(cfg)
    kind = str(cfg.pop("kind", "none")).lower()
    if kind in ("none", "", "null"):
        return None
    if kind == MujocoPushTArm.kind:
        return MujocoPushTArm(ctx["norm"], **cfg)
    if kind == RealAlohaLag.kind:
        return RealAlohaLag(ctx["norm"], **cfg)
    if kind == RobotwinSimArm.kind:
        return RobotwinSimArm(**cfg)
    if kind == RobotwinBimArm.kind:          # CHANGED (2026-11-26)
        return RobotwinBimArm(norm=ctx.get("norm"), **cfg)
    raise ValueError(f"local_ctrl kind {kind!r}; known: {MujocoPushTArm.kind}, {RealAlohaLag.kind}, {RobotwinSimArm.kind}, "
                     f"{RobotwinBimArm.kind}")


__all__ = ["LocalController", "MujocoPushTArm", "RealAlohaLag", "RobotwinSimArm", "RobotwinBimArm", "build"]
