"""Safety layer of the real-ALOHA PushT rollouts (pusht_bc_policy_aloha.py, pusht_rl_policy_aloha.py).

WHY (2026-10-19, user: position boundaries per arm, a joint-current boundary per arm, and the foot pedal's "s" must
stop the arms at once). On 10-19 an RL episode pinned the right gripper against an obstacle: the waist drew 3-4.5 A
for ~5 s until the Dynamixel's own overload protection switched it off (Hardware_Error_Status 32), and the episode
ran on with a dead joint. Nothing in the rollout loop looked at the current.

WHAT IT DOES (the limits live in rollout_safety.json next to this file; --safety <json> to use another)
  box      every command is clipped to a per-arm world-xy box (on top of the world model's [-1, 1] clip);
           while running, a TRUE wrist position (keyboard_control_aloha.wrist_world_xy: the dataset's achieved
           position is clipped to the workspace, so it can never leave a box at that edge) more than
           box_trip_margin_m outside the box is a stop
  current  per arm and joint, |present current| above its limit for current_trip_cycles consecutive cycles, or any
           arm joint above current_hard_ma in one cycle, is a stop
  stop key "s" (the middle foot pedal) -- also "S", in case the pedal sends it shifted -- stops in every mode; the
           control loop's sleep is cut short when it arrives, so it is handled within ~5 ms, not at the next cycle

A STOP = command each gripper to where it actually is (the motors stop pushing towards an unreachable target) --
  every cycle for HOLD_S after the stop, not once: the puppet low-passes each target (0.2 new / 0.8 old per step)
  and stops updating it when the queue runs dry, so a single 0.1 s hold left a blocked waist pushing on the rest of
  the old offset (10-21: two overload trips right after stops at 2.9 A and 2.1 A) --
  end the episode (saved, `ended` = stopped / overcurrent / out_of_bounds, the reason in `safety_stop`), no further
  command until the next h or c. In idle a current trip only warns: nothing is being commanded then, and a hold at
  a position outside the world model's range would itself move the arm.

confirm_stop_key() asks for one pedal press at start-up and prints what arrived if it was not "s", so a pedal that
is unplugged, reprogrammed or sending to another X session is caught before the robot moves. The listener is
pynput on this process's X display: it hears the pedal only while this user's session is the active one on the
physical screen (loginctl; several people are logged in on this workstation).

MOTOR FAULTS (2026-10-21, user: a key that discards the episode, reboots the waist and lets the same start pose be
collected again). On 10-21 the stop fired at 2.9 A but the right waist still latched its overload error; the next
three episodes ran with that joint off (0 mA, the wrist 11-15 cm from every command) and nothing said so.
  motor_errors()   Hardware_Error_Status of every puppet joint through the xs_sdk services (rosservice; the scripts
                   run in a terminal with ROS sourced). The rollout scripts check it at start-up and before every c,
                   and refuse to start an episode on a faulty motor.
  recover_motors() for each faulty joint: reboot it with torque OFF (it does not move), write its Goal_Position =
                   Present_Position, torque it back on -- so it holds where it is instead of jumping to a stale goal.
  discard_episode() deletes a saved episode (hdf5, policy_log npz, videos/N, its episodes.jsonl line).
  The r key in the rollout scripts ("redo") = hold, discard the running episode or the one just saved, recover the
  motors, and go back to that episode's start pose.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

SAFETY_JSON = Path(__file__).resolve().parent / "rollout_safety.json"
ARMS = ("right", "left")                     # robot_sides order: commands [Rx, Ry, Lx, Ly], effort [R 7, L 7]
STRIDE = 7                                   # effort values per arm: 6 arm joints + gripper
HOLD_S = 3.0                                 # after a stop, re-command "stay where you are" every cycle this long
PUPPETS = ("puppet_right", "puppet_left")    # the xs_sdk namespaces, in ARMS order
JOINTS = ("waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate", "gripper")   # xs_sdk group "all"
HW_ERRORS = {0: "input voltage", 2: "overheating", 3: "motor encoder", 4: "electrical shock", 5: "overload"}


def _rosservice(service: str, request: str, timeout: float = 10.0) -> list:
    """rosservice call -> the response's int list (`values`), [] if it has none. Raises RuntimeError on failure."""
    try:
        r = subprocess.run(["rosservice", "call", service, request], capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise RuntimeError(f"rosservice call {service}: {e}") from e
    if r.returncode != 0:
        raise RuntimeError(f"rosservice call {service}: {(r.stderr or r.stdout).strip()}")
    m = re.search(r"values:\s*\[([^\]]*)\]", r.stdout)
    return [int(v) for v in m.group(1).split(",") if v.strip()] if m else []


def _reg(puppet: str, reg: str, joint: str | None = None) -> list:
    kind, name = ("single", joint) if joint else ("group", "all")
    return _rosservice(f"/{puppet}/get_motor_registers", f"{{cmd_type: '{kind}', name: '{name}', reg: '{reg}'}}")


def describe_error(code: int) -> str:
    return "+".join(n for b, n in HW_ERRORS.items() if code >> b & 1) or f"code {code}"


def motor_errors() -> dict | None:
    """{(arm, joint): Hardware_Error_Status} of the faulty puppet joints ({} = all fine); None if ROS can't be asked."""
    out = {}
    try:
        for arm, puppet in zip(ARMS, PUPPETS):
            for joint, code in zip(JOINTS, _reg(puppet, "Hardware_Error_Status")):
                if code:
                    out[(arm, joint)] = code
    except RuntimeError as e:
        print(f"WARNING: cannot read the motors' error status ({e})")
        return None
    return out


def recover_motors() -> bool:
    """Reboot every faulty joint so it holds where it is; True when no motor reports an error afterwards."""
    errs = motor_errors()
    if errs is None:
        return False
    if not errs:
        print("[motors] no motor reports an error")
        return True
    for (arm, joint), code in errs.items():
        puppet = PUPPETS[ARMS.index(arm)]
        print(f"[motors] {arm} {joint}: {describe_error(code)} -- rebooting with torque off, then holding in place")
        try:
            _rosservice(f"/{puppet}/reboot_motors", f"{{cmd_type: 'single', name: '{joint}', enable: false, smart_reboot: false}}")
            time.sleep(1.0)
            pos = _reg(puppet, "Present_Position", joint)[0]
            _rosservice(f"/{puppet}/set_motor_registers", f"{{cmd_type: 'single', name: '{joint}', reg: 'Goal_Position', value: {pos}}}")
            _rosservice(f"/{puppet}/torque_enable", f"{{cmd_type: 'single', name: '{joint}', enable: true}}")
        except (RuntimeError, IndexError) as e:
            print(f"[motors] {arm} {joint}: recovery failed ({e}) -- power-cycle that arm")
    left = motor_errors()
    if left:
        print("[motors] STILL FAULTY: " + ", ".join(f"{a} {j} ({describe_error(c)})" for (a, j), c in left.items())
              + " -- power-cycle that arm's 12 V and restart roslaunch")
        return False
    print("[motors] recovered: no motor reports an error")
    return left == {}


def other_rollouts() -> list:
    """PIDs of OTHER running rollout scripts (pusht_rl/bc_policy_aloha.py). Two at once both obey every key and both
    command the arms; a copy exited with Ctrl+C leaves its puppet process behind (rospy swallows the signal).
    Only python processes running the script count (not a shell, grep or editor whose command line mentions it), and
    neither this process nor its ancestors (e.g. a conda run wrapper)."""
    import os
    skip, pid = set(), os.getpid()
    while pid > 1:                                    # this process and its ancestors
        skip.add(pid)
        try:
            pid = int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[1])
        except (OSError, IndexError, ValueError):
            break
    names = {"pusht_rl_policy_aloha.py", "pusht_bc_policy_aloha.py"}
    out = []
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) in skip:
            continue
        try:
            argv = [x.decode(errors="ignore") for x in (d / "cmdline").read_bytes().split(b"\0") if x]
        except OSError:
            continue
        if argv and "python" in Path(argv[0]).name and any(Path(x).name in names for x in argv[1:]):
            out.append(int(d.name))
    return sorted(out)


def shutdown_env(env, timeout_s: float = 15.0) -> None:
    """CHANGED (ADDED 2026-10-21): stop RealAlohaEnv and everything it started, with time limits, so q really exits.
    10-21: after q the main process hung at exit waiting on the SharedMemoryManager (nobody shuts it down: make_env
    creates it), the terminal was closed, and the manager (74 /dev/shm segments) plus a stale ROS registration of
    the puppet node stayed behind. The caller then leaves with os._exit."""
    import multiprocessing as mp
    import threading
    t = threading.Thread(target=env.stop, daemon=True)
    t.start()
    t.join(timeout_s)
    if t.is_alive():
        print(f"WARNING: env.stop() did not finish in {timeout_s:.0f} s -- killing its processes")
    mgr = getattr(env, "shm_manager_ref", None)
    if mgr is not None:
        t = threading.Thread(target=mgr.shutdown, daemon=True)
        t.start()
        t.join(5.0)
    for child in mp.active_children():                # whatever is left (camera / puppet / manager processes)
        child.kill()


def discard_episode(out: Path, rec: dict) -> None:
    """Delete one saved episode of a rollout output dir: its hdf5, policy_log npz, videos/N and episodes.jsonl line."""
    ep = int(rec["episode"])
    for f in (out / f"episode_{ep}.hdf5", out / "policy_log" / f"episode_{ep}.npz"):
        f.unlink(missing_ok=True)
    shutil.rmtree(out / "videos" / str(ep), ignore_errors=True)
    log = out / "episodes.jsonl"
    if log.exists():
        lines = [l for l in log.read_text().splitlines(keepends=True) if l.strip() and json.loads(l)["episode"] != ep]
        log.write_text("".join(lines))


def is_stop_key(k) -> bool:
    return getattr(k, "char", None) in ("s", "S")


def stop_pending(keys) -> bool:
    """A stop key is waiting in the KeystrokeCounter (looked at, not consumed: the main loop handles it)."""
    with keys.lock:
        return any(is_stop_key(k) for k in keys.key_press_list)


def sleep_until(t_end: float, keys, poll_s: float = 0.005) -> None:
    """time.sleep to the end of the cycle, cut short by a stop key."""
    while True:
        rem = t_end - time.monotonic()
        if rem <= 0 or stop_pending(keys):
            return
        time.sleep(min(rem, poll_s))


def ask_key(keys, question: str, on_tick=None, tick_s: float = 0.1) -> bool:
    """CHANGED (ADDED 2026-10-21): a yes/no question answered with ONE key on the global listener -- y = yes, any other
    key = no, no Enter, whichever window has the focus. Replaces input(): the terminal also receives every key the
    listener sees, so the r / n / h ... pressed before the question sat in its line buffer and input() read "ry"
    (10-21: "redo cancelled" although y was typed). on_tick() runs every tick_s while waiting (to keep a hold fresh)."""
    keys.get_press_events()
    print(f"{question}  [press y = yes, any other key = no]", flush=True)
    while True:
        for k in keys.get_press_events():
            yes = getattr(k, "char", None) in ("y", "Y")
            if is_stop_key(k):                       # the pedal: "no", and handed back so the main loop stops
                with keys.lock:
                    keys.key_press_list.insert(0, k)
                print("  -> no (stop key: stopping)", flush=True)
                return False
            print("  -> yes" if yes else "  -> no", flush=True)
            return yes
        if on_tick is not None:
            on_tick()
        time.sleep(tick_s)


def confirm_stop_key(keys) -> bool:
    """Block until the stop key arrives (True) or q (False); report anything else that arrives."""
    from pynput.keyboard import KeyCode
    keys.get_press_events()
    print("\nSAFETY CHECK: press the STOP foot pedal (middle, sends 's') once.   q = quit   (--skip-stop-check skips this)")
    while True:
        for k in keys.get_press_events():
            if is_stop_key(k):
                print(f"  stop key received ({k!r}) -- the pedal stops the arms.\n")
                return True
            if k == KeyCode(char="q"):
                return False
            print(f"  received {k!r}, which is NOT the stop key 's' -- check the pedal's programming")
        time.sleep(0.02)


class SafetyMonitor:
    def __init__(self, path: str | Path = SAFETY_JSON):
        self.path = Path(path)
        cfg = json.loads(self.path.read_text())
        self.joints = list(cfg["joints"])
        assert len(self.joints) == STRIDE, self.joints
        box = cfg["box_world_m"]
        self.lo = np.array([[box[a]["x"][0], box[a]["y"][0]] for a in ARMS], np.float64).reshape(-1)
        self.hi = np.array([[box[a]["x"][1], box[a]["y"][1]] for a in ARMS], np.float64).reshape(-1)
        if np.any(self.lo >= self.hi):
            raise ValueError(f"{self.path}: every box needs min < max")
        self.margin = float(cfg["box_trip_margin_m"])
        lim = cfg["current_limit_ma"]
        self.limit = np.array([np.nan if v is None else float(v) for a in ARMS for v in lim[a]], np.float64)
        assert self.limit.size == STRIDE * len(ARMS), self.limit
        self.cycles = int(cfg["current_trip_cycles"])
        self.hard = float(cfg["current_hard_ma"])
        self.arm_joint = np.arange(self.limit.size) % STRIDE != STRIDE - 1   # the grippers never hard-trip
        self.reset()

    def reset(self) -> None:
        self._over = np.zeros(self.limit.size, int)
        self.no_effort_warned = False

    def clip(self, cmd_world: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(cmd_world, np.float64), self.lo, self.hi)

    def _name(self, i: int) -> str:
        return f"{ARMS[i // STRIDE]} {self.joints[i % STRIDE]}"

    def check(self, effort: np.ndarray, achieved: np.ndarray, check_box: bool = True) -> str | None:
        """Call once per cycle. Returns the reason for a stop, or None."""
        e = np.abs(np.asarray(effort, np.float64))
        if not np.isfinite(e).any():
            if not self.no_effort_warned:
                print("WARNING: no joint current from the puppets (joint_states.effort) -- the current limit is OFF")
                self.no_effort_warned = True
        else:
            over = np.nan_to_num(e, nan=0.0) > np.nan_to_num(self.limit, nan=np.inf)
            self._over = np.where(over, self._over + 1, 0)
            hard = self.arm_joint & (np.nan_to_num(e, nan=0.0) > self.hard)
            if hard.any():
                i = int(np.argmax(np.where(hard, e, -1)))
                return f"overcurrent: {self._name(i)} {e[i]:.0f} mA > hard limit {self.hard:.0f} mA"
            if (self._over >= self.cycles).any():
                i = int(np.argmax(np.where(self._over >= self.cycles, e, -1)))
                return (f"overcurrent: {self._name(i)} {e[i]:.0f} mA > {self.limit[i]:.0f} mA "
                        f"for {self._over[i]} cycles")
        if check_box:
            a = np.asarray(achieved, np.float64)
            out = (a < self.lo - self.margin) | (a > self.hi + self.margin)
            if out.any():
                arm = int(np.argmax(out)) // 2
                xy = a[2 * arm:2 * arm + 2]
                return (f"out_of_bounds: {ARMS[arm]} gripper at ({xy[0]:.3f}, {xy[1]:.3f}) m, box "
                        f"x {self.lo[2 * arm]:.3f}..{self.hi[2 * arm]:.3f} y {self.lo[2 * arm + 1]:.3f}..{self.hi[2 * arm + 1]:.3f}"
                        f" (+{self.margin * 100:.0f} cm)")
        return None

    def config(self) -> dict:
        return dict(file=str(self.path), box_lo=self.lo.round(4).tolist(), box_hi=self.hi.round(4).tolist(),
                    box_trip_margin_m=self.margin, current_limit_ma=[None if np.isnan(v) else v for v in self.limit],
                    current_trip_cycles=self.cycles, current_hard_ma=self.hard)

    def describe(self) -> str:
        lines = [f"[safety] {self.path}"]
        for k, arm in enumerate(ARMS):
            lim = ", ".join(f"{j} {'-' if np.isnan(v) else f'{v:.0f}'}" for j, v in
                            zip(self.joints, self.limit[STRIDE * k: STRIDE * (k + 1)]))
            lines.append(f"  {arm:5s} box x {self.lo[2 * k]:.3f}..{self.hi[2 * k]:.3f}  y {self.lo[2 * k + 1]:.3f}.."
                         f"{self.hi[2 * k + 1]:.3f} m | current mA: {lim}")
        lines.append(f"  stop: a joint over its limit {self.cycles} cycles running, any arm joint > {self.hard:.0f} mA, a "
                     f"gripper > {self.margin * 100:.0f} cm outside its box, or the s pedal")
        return "\n".join(lines)

    def box_corners(self, arm: int) -> np.ndarray:
        """(4, 2) world xy of one arm's box, for drawing."""
        x0, y0, x1, y1 = self.lo[2 * arm], self.lo[2 * arm + 1], self.hi[2 * arm], self.hi[2 * arm + 1]
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float64)


def draw_boxes(frame_bgr: np.ndarray, safety: SafetyMonitor, cam) -> None:
    """In place: each arm's box on the camera frame (thin, in the arm's dot colour), through the per-arm camera
    calibration (keyboard_control_aloha.ArmCamera). The box is where the WRIST (FK point) may go; the dotted copy
    pad_offset_m further forward is where the finger pads then are."""
    import cv2
    from keyboard_control_aloha import CYAN, MAGENTA
    for arm, col in ((0, CYAN), (1, MAGENTA)):
        corners = safety.box_corners(arm)
        px = np.array([cam.fk_px(arm, p) for p in corners]).round().astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame_bgr, [px], True, col, 1, cv2.LINE_AA)
        pads = np.array([cam.pad_px(arm, p) for p in corners])
        for i in range(4):                                       # dotted outline of the finger-pad region
            p0, p1 = pads[i], pads[(i + 1) % 4]
            for k in np.linspace(0, 1, 24)[::2]:
                q = p0 + (p1 - p0) * k
                cv2.circle(frame_bgr, (int(round(q[0])), int(round(q[1]))), 1, col, -1)


__all__ = ["SafetyMonitor", "SAFETY_JSON", "ask_key", "confirm_stop_key", "describe_error", "discard_episode", "draw_boxes",
           "is_stop_key", "motor_errors", "other_rollouts", "recover_motors", "shutdown_env", "sleep_until",
           "stop_pending"]
