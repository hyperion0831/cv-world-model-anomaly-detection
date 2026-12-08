"""One leader/follower YAM pair, driven in its own process.

Each pair owns two i2rt robots (each runs its own CAN control thread), so the two
pairs live in separate processes to keep their control loops off one GIL. The main
process talks to a pair only through shared memory:

    mode    (main -> pair)  what the follower should do, see ``Mode``
    status  (pair -> main)  READY / FAULT / CLOSED, see ``Status``
    state   (pair -> main)  latest leader / follower joint state, see ``STATE_LAYOUT``

Safety behaviour implemented here (the keyboard side lives in the collector):
  * TELEOP is entered through a slow sync: the follower is interpolated from where it
    is to the live leader pose over ``sync_time`` s, never a jump.
  * With ``ee`` set (end-effector teleop) the follower does not copy the leader's joints:
    leader joints -> grasp_site xyz -> clip box -> low-pass + speed limit -> IK at a fixed
    orientation -> follower joints. See ``rig.EEControl``.
  * ``set_grip_lock(True)`` holds the follower gripper closed whatever the handle trigger does.
  * While tracking, the follower command is rate limited (``max_joint_vel``).
  * A follower that cannot follow its command (tracking error above ``track_err_limit``
    for ``track_err_time`` s: collision, jam, cable caught) trips a FAULT.
  * A dead motor chain (motor error, CAN loss) trips a FAULT.
  * On FAULT / ESTOP the follower goes to gravity-compensated idle: compliant, holds
    itself up, drives nothing.
"""

import enum
import logging
import multiprocessing as mp
import time
import traceback
from typing import Any, Dict, Optional

import numpy as np

from interactive_world_sim.real_world.yam.rig import REST_JOINT_POS, ArmConfig, EEControl, RigConfig

N = 7  # 6 arm joints + gripper


class Mode(enum.IntEnum):
    IDLE = 0  # follower gravity-comp idle, not following
    TELEOP = 1  # sync to the leader, then follow it
    ESTOP = 2  # like IDLE, but latched until the main process clears it
    REST = 3  # park the follower at REST_JOINT_POS and hold it there
    GOTO = 4  # move the follower to the target set with goto() (slow, rate limited) and hold it


class Status(enum.IntEnum):
    STARTING = 0
    READY = 1
    FAULT = 2
    CLOSED = 3


# name -> (offset, size) inside the shared state array
_FIELDS = [
    ("timestamp", 1),
    ("leader_pos", N),
    ("follower_pos", N),
    ("follower_vel", N),
    ("follower_eff", N),
    ("follower_cmd", N),
    ("synced", 1),  # 1 once the TELEOP sync ramp is done (data is valid teleop)
    ("ee_target", 3),  # EE teleop: commanded grasp_site xyz, arm base frame (after clip + limit)
    ("ee_leader", 3),  # EE teleop: leader grasp_site xyz (+ ee_offset) before the clip, arm base frame
    ("ee_offset", 3),  # EE teleop: handle -> target offset fixed when teleop was engaged
    ("ee_actual", 3),  # follower grasp_site xyz (FK of the measured joints), arm base frame
    ("ik_err", 1),  # EE teleop: IK position residual of the last solve [m]
    ("grip_locked", 1),
]
STATE_LAYOUT: Dict[str, slice] = {}
_off = 0
for _name, _size in _FIELDS:
    STATE_LAYOUT[_name] = slice(_off, _off + _size)
    _off += _size
STATE_SIZE = _off


class _NoLeader:
    """Stand-in when only the follower is needed (calibration): reports a fixed pose, moves nothing."""

    def get_observations(self) -> Dict[str, np.ndarray]:
        return {"joint_pos": np.zeros(6), "gripper_pos": np.ones(1)}

    def enter_gravity_comp_idle(self) -> None:
        pass

    def command_joint_pos(self, q: np.ndarray) -> None:
        pass

    def close(self) -> None:
        pass


class ArmPair:
    def __init__(
        self,
        arm: ArmConfig,
        rig: RigConfig,
        sim: bool = False,
        rate_hz: float = 200.0,
        sync_time: float = 2.0,
        rest_time: float = 3.0,
        max_joint_vel: float = 4.0,
        track_err_limit: float = 0.5,
        track_err_time: float = 0.5,
        bilateral_kp: float = 0.0,
        goto_vel: float = 0.3,
        follower_only: bool = False,
        ee: Optional[EEControl] = None,
    ) -> None:
        self.side = arm.side
        self._arm = arm
        self._rig = rig
        self._sim = sim
        self._rate_hz = rate_hz
        self._sync_time = sync_time
        self._rest_time = rest_time
        self._max_joint_vel = max_joint_vel
        self._track_err_limit = track_err_limit
        self._track_err_time = track_err_time
        self._bilateral_kp = bilateral_kp
        self._goto_vel = goto_vel
        self._follower_only = follower_only  # leader not connected (TELEOP unavailable)
        self._target = mp.Array("d", N)
        self._ee = ee  # None: joint-copy teleop
        self._grip_lock = mp.Value("i", 0)

        self._state = mp.Array("d", STATE_SIZE)
        self._mode = mp.Value("i", int(Mode.IDLE))
        self._status = mp.Value("i", int(Status.STARTING))
        self._stop_event = mp.Event()
        self._park_on_close = mp.Value("i", 1)
        self._msg_queue: "mp.Queue[str]" = mp.Queue()
        self._proc: Optional[mp.Process] = None

    # ------------------------------------------------------------------ main side
    def start(self) -> None:
        self._proc = mp.Process(target=self._run, name=f"yam_{self.side}", daemon=True)
        self._proc.start()

    def wait_ready(self, timeout: float = 30.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.status in (Status.READY, Status.FAULT, Status.CLOSED):
                return self.status == Status.READY
            time.sleep(0.05)
        return False

    def stop(self, park: bool = True, timeout: float = 15.0) -> None:
        """Stop the pair. ``park`` moves a healthy follower to rest before releasing it."""
        self._park_on_close.value = int(park)
        self._stop_event.set()
        if self._proc is not None:
            self._proc.join(timeout)
            if self._proc.is_alive():
                self._proc.terminate()
            self._proc = None

    def goto(self, target: np.ndarray) -> None:
        """Move the follower to ``target`` (N joints) at <= goto_vel rad/s, then hold it there.
        ``get_state()["synced"]`` turns 1 once the command has reached the target."""
        with self._target.get_lock():
            self._target[:] = np.asarray(target, dtype=np.float64)
        self._mode.value = int(Mode.GOTO)

    def set_grip_lock(self, locked: bool) -> None:
        """Hold the follower gripper closed (True) or let it follow the handle trigger."""
        self._grip_lock.value = int(locked)

    @property
    def grip_locked(self) -> bool:
        return bool(self._grip_lock.value)

    def set_mode(self, mode: Mode) -> None:
        if mode == Mode.TELEOP and self._follower_only:
            raise ValueError("TELEOP needs the leader (ArmPair was started follower_only)")
        self._mode.value = int(mode)

    @property
    def mode(self) -> Mode:
        return Mode(self._mode.value)

    @property
    def status(self) -> Status:
        return Status(self._status.value)

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.is_alive()

    def messages(self) -> list:
        out = []
        while True:
            try:
                out.append(self._msg_queue.get_nowait())
            except Exception:
                return out

    def get_state(self) -> Dict[str, np.ndarray]:
        with self._state.get_lock():
            arr = np.frombuffer(self._state.get_obj(), dtype=np.float64).copy()
        return {k: arr[s] for k, s in STATE_LAYOUT.items()}

    # ------------------------------------------------------------- process side
    def _log(self, msg: str) -> None:
        self._msg_queue.put(f"[{self.side}] {msg}")

    def _run(self) -> None:
        leader = follower = None
        try:
            from i2rt.robots.get_robot import get_yam_robot
            from i2rt.robots.utils import ArmType, GripperType

            leader = _NoLeader() if self._follower_only else get_yam_robot(
                channel=self._arm.leader_channel,
                arm_type=ArmType.from_string_name(self._rig.leader_arm_type),
                gripper_type=GripperType.from_string_name(self._rig.leader_gripper_type),
                zero_gravity_mode=True,
                sim=self._sim,
            )
            follower = get_yam_robot(
                channel=self._arm.follower_channel,
                arm_type=ArmType.from_string_name(self._rig.follower_arm_type),
                gripper_type=GripperType.from_string_name(self._rig.follower_gripper_type),
                zero_gravity_mode=True,
                sim=self._sim,
            )
            assert follower.num_dofs() == N, f"follower has {follower.num_dofs()} dofs, expected {N}"
            ee_ctx = self._make_ee() if self._ee is not None else None  # before READY: takes ~0.5 s
            self._status.value = int(Status.READY)
            self._log("ready")
            self._loop(leader, follower, ee_ctx)
        except Exception as e:  # noqa: BLE001 -- any failure here is a FAULT the operator must see
            self._status.value = int(Status.FAULT)
            self._log(f"FAULT: {e!r}\n{traceback.format_exc()}")
            self._hold_idle(follower)
            # stay alive (follower compliant) until the main process stops us
            while not self._stop_event.is_set():
                time.sleep(0.05)
        finally:
            self._close(leader, follower)

    @staticmethod
    def _chain_running(robot: Any) -> bool:
        chain = getattr(robot, "motor_chain", None)
        return True if chain is None else bool(getattr(chain, "running", True))

    @staticmethod
    def _leader_pos(leader: Any) -> np.ndarray:
        obs = leader.get_observations()
        grip = obs.get("gripper_pos")
        g = float(grip[0]) if grip is not None else 1.0  # sim handle: open
        return np.concatenate([obs["joint_pos"][:6], [g]])

    @staticmethod
    def _follower_obs(follower: Any) -> Dict[str, np.ndarray]:
        obs = follower.get_observations()
        return {
            "pos": np.concatenate([obs["joint_pos"], obs["gripper_pos"]]),
            "vel": np.concatenate([obs["joint_vel"], obs["gripper_vel"]]),
            "eff": np.concatenate([obs["joint_eff"], obs["gripper_eff"]]),
        }

    def _hold_idle(self, follower: Any) -> None:
        if follower is None:
            return
        try:
            follower.enter_gravity_comp_idle()
        except Exception:  # noqa: BLE001
            pass

    def _publish(self, leader_pos, fobs, cmd, synced, ee=None) -> None:  # noqa: ANN001
        with self._state.get_lock():
            arr = np.frombuffer(self._state.get_obj(), dtype=np.float64)
            arr[STATE_LAYOUT["timestamp"]] = time.time()
            arr[STATE_LAYOUT["leader_pos"]] = leader_pos
            arr[STATE_LAYOUT["follower_pos"]] = fobs["pos"]
            arr[STATE_LAYOUT["follower_vel"]] = fobs["vel"]
            arr[STATE_LAYOUT["follower_eff"]] = fobs["eff"]
            arr[STATE_LAYOUT["follower_cmd"]] = cmd
            arr[STATE_LAYOUT["synced"]] = float(synced)
            arr[STATE_LAYOUT["grip_locked"]] = float(self._grip_lock.value)
            if ee is not None:
                for k, v in ee.items():
                    arr[STATE_LAYOUT[k]] = v

    def _make_ee(self) -> Dict[str, Any]:
        from interactive_world_sim.real_world.yam.geometry import ArmIK

        ee = self._ee
        ik = ArmIK(arm_type=self._rig.follower_arm_type, gripper_type=self._rig.follower_gripper_type)
        rot = ee.ee_rotation(self.side)
        box = ee.box_local(self.side)
        # IK seed: the box centre, solved from a few generic elbow-up postures (best one kept)
        seeds = [np.array(s, dtype=float) for s in ([0, 1, 1, 0, 0, 0], [0, 1.5, 1.5, 0, 0, 0],
                                                    [-0.5, 1, 1, 0, 0.5, 0], [0.5, 1, 1, 0, -0.5, 0])]
        sols = [ik.solve(box.mean(0), rot, s, iters=300) for s in seeds]
        q_seed, pos_err, rot_err = min(sols, key=lambda r: r[1] + 0.05 * r[2])
        if pos_err > 1e-3 or rot_err > 0.02:
            raise RuntimeError(f"EE control: box centre not reachable ({pos_err * 1e3:.1f} mm)")
        return {"ik": ik, "rot": rot, "box": box, "q_seed": q_seed}

    def _loop(self, leader: Any, follower: Any, ee_ctx: Optional[Dict[str, Any]] = None) -> None:
        dt = 1.0 / self._rate_hz
        max_step = self._max_joint_vel * dt
        goto_step = self._goto_vel * dt
        prev_mode: Optional[Mode] = None
        ramp_start = 0.0
        ramp_from = np.zeros(N)
        cmd = self._follower_obs(follower)["pos"]
        synced = False
        track_err_since: Optional[float] = None
        leader_kp = getattr(leader, "_kp", None)
        sync_time = self._sync_time
        ee = self._ee
        if ee is not None:
            ik, ee_rot, box, q_seed = ee_ctx["ik"], ee_ctx["rot"], ee_ctx["box"], ee_ctx["q_seed"]
            q_ik = q_seed.copy()
            p_tgt = p_filt = box.mean(0)
            ik_err = 0.0
            ee_off = np.zeros(3)
            alpha = dt / (ee.filter_tau + dt)
            v_step = ee.max_speed * dt
            sync_time = ee.sync_time
        ee_pub = None

        while not self._stop_event.is_set():
            t0 = time.time()
            if not (self._chain_running(leader) and self._chain_running(follower)):
                raise RuntimeError("motor chain stopped (motor error or CAN loss)")

            lpos = self._leader_pos(leader)
            fobs = self._follower_obs(follower)
            mode = Mode(self._mode.value)

            if mode != prev_mode:  # ---- transitions
                if prev_mode == Mode.TELEOP and self._bilateral_kp > 0 and leader_kp is not None:
                    leader.update_kp_kd(np.zeros_like(leader_kp), np.zeros_like(leader_kp))
                    leader.enter_gravity_comp_idle()
                if mode in (Mode.IDLE, Mode.ESTOP):
                    self._hold_idle(follower)
                    cmd = fobs["pos"].copy()
                if mode in (Mode.TELEOP, Mode.REST, Mode.GOTO):
                    ramp_start, ramp_from = t0, fobs["pos"].copy()
                    cmd = ramp_from.copy()
                    if mode == Mode.TELEOP and ee is not None:
                        # start the EE target at the follower's own (clipped) grasp_site, so the
                        # speed limit also governs the approach to the leader's target
                        p_tgt = p_filt = np.clip(ik.base_T_ee(fobs["pos"])[:3, 3], box[0], box[1])
                        # relative handle mapping: where the handle is now becomes the box centre
                        ee_off = (box.mean(0) - ik.base_T_ee(lpos)[:3, 3]) if ee.handle_relative else np.zeros(3)
                        q_ik = q_seed.copy()
                    if mode == Mode.TELEOP and self._bilateral_kp > 0 and leader_kp is not None:
                        leader.update_kp_kd(leader_kp * self._bilateral_kp, np.zeros_like(leader_kp))
                synced = False
                track_err_since = None
                self._log(f"mode {mode.name}")
                prev_mode = mode

            if mode == Mode.TELEOP:
                target = lpos.copy()
                if ee is not None:
                    p_lead = ik.base_T_ee(lpos)[:3, 3] + ee_off
                    p_filt = p_filt + alpha * (np.clip(p_lead, box[0], box[1]) - p_filt)
                    d = p_filt - p_tgt
                    n = float(np.linalg.norm(d))
                    p_tgt = p_tgt + (d * (v_step / n) if n > v_step else d)
                    q_new, ik_err, rot_err = ik.solve(p_tgt, ee_rot, q_ik)
                    if ik_err < 0.005 and rot_err < 0.05:
                        q_ik = q_new  # else: unreachable, hold the last good solution
                    target[:6] = q_ik
                    ee_pub = {"ee_target": p_tgt, "ee_leader": p_lead, "ik_err": ik_err, "ee_offset": ee_off}
                if self._grip_lock.value:
                    target[6] = ee.gripper_closed if ee is not None else 0.0
                a = min(1.0, (t0 - ramp_start) / sync_time)
                if not synced:
                    cmd = (1 - a) * ramp_from + a * target
                    synced = a >= 1.0
                else:
                    cmd = cmd + np.clip(target - cmd, -max_step, max_step)
                follower.command_joint_pos(cmd.copy())
                if self._bilateral_kp > 0:
                    leader.command_joint_pos(fobs["pos"][:6])
                # tracking watchdog (arm joints only; the gripper legitimately stalls on objects)
                err = np.abs(fobs["pos"][:6] - cmd[:6]).max()
                if synced and err > self._track_err_limit:
                    track_err_since = track_err_since or t0
                    if t0 - track_err_since > self._track_err_time:
                        self._mode.value = int(Mode.ESTOP)
                        self._hold_idle(follower)
                        raise RuntimeError(
                            f"follower cannot track its command (max err {err:.2f} rad): collision or jam?"
                        )
                else:
                    track_err_since = None
            elif mode == Mode.GOTO:
                with self._target.get_lock():
                    target = np.array(self._target[:])
                cmd = cmd + np.clip(target - cmd, -goto_step, goto_step)
                follower.command_joint_pos(cmd.copy())
                synced = bool(np.abs(target - cmd).max() < 1e-6)
                err = np.abs(fobs["pos"][:6] - cmd[:6]).max()
                if err > min(self._track_err_limit, 0.25):  # slow moves: a tighter collision check
                    track_err_since = track_err_since or t0
                    if t0 - track_err_since > self._track_err_time:
                        self._mode.value = int(Mode.ESTOP)
                        self._hold_idle(follower)
                        raise RuntimeError(
                            f"follower cannot reach its goto command (max err {err:.2f} rad): collision?"
                        )
                else:
                    track_err_since = None
            elif mode == Mode.REST:
                a = min(1.0, (t0 - ramp_start) / self._rest_time)
                cmd = (1 - a) * ramp_from + a * REST_JOINT_POS
                follower.command_joint_pos(cmd.copy())
                synced = a >= 1.0

            if ee is not None:
                ee_pub = dict(ee_pub or {})
                ee_pub["ee_actual"] = ik.base_T_ee(fobs["pos"])[:3, 3]
            self._publish(lpos, fobs, cmd, synced, ee_pub)
            time.sleep(max(0.0, dt - (time.time() - t0)))

    def _park(self, robots: list) -> None:
        """Move every given robot (follower: 7 dofs, leader: 6) to the rest pose together."""
        starts = [np.asarray(r.get_joint_pos(), dtype=float).copy() for r in robots]
        steps = int(self._rest_time * 100)
        for i in range(1, steps + 1):
            a = i / steps
            for r, s in zip(robots, starts):
                r.command_joint_pos((1 - a) * s + a * REST_JOINT_POS[: len(s)])
            time.sleep(0.01)
        time.sleep(0.3)

    def _close(self, leader: Any, follower: Any) -> None:
        # Releasing the motors drops an arm, so park every arm whose chain still runs first.
        # (A FAULT from the tracking watchdog leaves a healthy chain: still park it.)
        if self._park_on_close.value:
            robots = [r for r in (follower, leader)
                      if r is not None and not isinstance(r, _NoLeader) and self._chain_running(r)]
            if robots:
                try:
                    self._log("parking arms at rest before releasing the motors")
                    self._park(robots)
                except Exception as e:  # noqa: BLE001
                    self._log(f"park failed: {e!r}")
        for robot in (follower, leader):
            if robot is not None:
                try:
                    robot.close()
                except Exception as e:  # noqa: BLE001
                    logging.warning(f"[{self.side}] close failed: {e!r}")
        if self._status.value != int(Status.FAULT):
            self._status.value = int(Status.CLOSED)
        self._log("closed")
