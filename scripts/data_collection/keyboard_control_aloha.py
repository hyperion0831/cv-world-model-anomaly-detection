#!/usr/bin/env python
"""Keyboard control of the real ALOHA in the PushT action space -- a safety test of the BC's command path.

WHAT IT IS
  scripts/data_collection/collect_real_aloha.py with the master arms replaced by the keyboard. The robot side is
  constructed and driven exactly as there: RealAlohaEnv(ctrl_mode="bimanual_push", robot sides ["right", "left"], 10 Hz),
  one env.exec_actions(...) per cycle with the target time "cycle end + 0.1 s". Everything after that call is
  Yixuan's code, untouched: action_primitive_to_joint_pos (gripper at z = 0.10 m with a fixed pitch, workspace clip,
  IK from the last joints), the joint low-pass and the 1 rad/s limit of the puppet loop at 50 Hz.

  Only 4 numbers are commanded: the world xy of each gripper (metres), [right x, right y, left x, left y].

THE COMMAND PATH (CommandPath below) -- shared with the BC script, which imports it from here
  world xy (m) -> normalise with the world model's action affine -> clip to [-1, 1] -> back to metres -> exec_actions
  [-1, 1] is the range the world model was trained on; it is also exactly what the WM environment lets a policy
  command (rl/dice/wm_wrapper.py clips every command to it). So what the keyboard can reach here is what the BC can
  reach on the robot, and this script tests that path before a policy drives it.

KEYS (click the camera window first)
  hold w a s d   move the gripper on the LEFT of the picture   (up / left / down / right on the screen)
  hold i j k l   move the gripper on the RIGHT of the picture
                 5 mm per 10 Hz cycle while held (the training data moved <= ~9 mm per cycle)
  h              both grippers back to HOME (the start pose of the BC task), 5 mm per cycle
  n              show the next of the 20 start poses
  q              quit
  Nothing is recorded.

THE CAMERA WINDOW
  the live camera with the medium task drawn on it (plus, 2026-10-15, the max |present current| of each arm's joints,
  mA, the torque proxy of interactive_world_sim/real_world/joint_effort.py): green = the T's start pose, red = the target,
  dots = the commanded gripper positions; the dashed square is what the world model / BC sees (centre crop).
  The collector's goal panel (multi_cam_vis.set_goal_img) shows the same two T's blended with the camera.

THE CAMERA
  only the top D455 is opened (--camera-serial, default 239222303383, the collector's -cs): it is camera_0, as in the
  PushT recordings. Without a serial every connected RealSense would open, sorted by serial, and camera_0 would be a
  wrist D405.

usage (the iws env, from the repo root):
  python scripts/data_collection/keyboard_control_aloha.py [--bundle rollout/pusht] [--step-mm 5]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "external" / "dice-rl")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from env.pusht_assets import ActionNormalizer, load_goal   # noqa: E402
from rl.dice.convert import t_template                       # noqa: E402
from interactive_world_sim.real_world.joint_effort import effort_text, read_effort   # noqa: E402  (2026-10-15: torque proxy)

# the collector's settings (collect_real_aloha.py) and the scene the PushT data was recorded in
CTRL_MODE = "bimanual_push"            # 4-D action: [right x, right y, left x, left y], world metres
ROBOT_SIDES = ["right", "left"]
FREQUENCY = 10.0                       # Hz, collect_real_aloha.py --frequency
TOP_CAMERA_SERIAL = "239222303383"     # the top D455 (REAL_ALOHA.md: collect_real_aloha.py -cs 239222303383 -> camera_0)
SEND_AHEAD_S = 0.1                     # collect_real_aloha.py: target time = cycle end + 0.1 s
FRAME_W, FRAME_H = 640, 480            # camera resolution
CROP_X0, CROP_SCALE = 80, 3.75         # the WM's 128-px image = centre crop x 80..560 of the frame, / 3.75
DEFAULT_BUNDLE = "rollout/pusht"                       # CHANGED (2026-11-06, rollout branch): the one task bundle
GREEN, RED, CYAN, MAGENTA = (60, 220, 60), (60, 60, 230), (255, 200, 0), (255, 0, 200)   # BGR
# CHANGED (ADDED 2026-11-08, user): the start-pose difficulty of a rollout (--difficulty of the BC / RL scripts). All three are around the
# task's start centre (60, 71) px, -155 deg; easy is the old default. To change a level, edit its row here and put the starts json in the bundle.
DIFFICULTY_STARTS = {"easy": "starts.json",                  # 20 starts, +-5 px / +-15 deg (the default)
                     "medium": "starts_medium.json",         # 20 starts, +-5 px / +-30 deg
                     "hard": "starts_full_test15.json"}      # 15 starts, +-10 px / +-30 deg (the held-out test starts of the BC / RL evaluation)
DIFFICULTY_RANGE = {"easy": "+-5 px / +-15 deg", "medium": "+-5 px / +-30 deg", "hard": "+-10 px / +-30 deg"}


def resolve_starts(bundle_path: str | Path, starts: str | None, difficulty: str | None) -> tuple[Path, str]:
    """CHANGED (ADDED 2026-11-08): the starts json of a rollout and its label. --starts <json> (label "custom") or --difficulty
    (easy | medium | hard -> DIFFICULTY_STARTS in the bundle); neither = easy = <bundle>/starts.json, as before. Both is an error."""
    if starts and difficulty:
        raise SystemExit("give either --starts <json> or --difficulty, not both")
    if starts:
        p, label = Path(starts), "custom"
    else:
        label = difficulty or "easy"
        p = Path(bundle_path) / DIFFICULTY_STARTS[label]
    p = p if p.is_absolute() else REPO / p
    if not p.exists():
        raise SystemExit(f"starts file not found: {p}" + (f" -- the {label} level needs it in the bundle (copy it from the package)" if not starts else ""))
    return p, label


# ---------------------------------------------------------------------------------------------------------------------
# the task bundle: normaliser, goal, start poses, calibration (outputs/diagnostics/bc_tasks_20261006/make_bundle.py)
# ---------------------------------------------------------------------------------------------------------------------
def load_bundle(path: str | Path) -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = REPO / p
    starts = json.loads((p / "starts.json").read_text())
    calib = json.loads((p / "calib.json").read_text())
    return dict(path=p,
                norm=ActionNormalizer.load(p / "action_normalizer.json"),
                goal=load_goal(p / "goal.pt"),
                home_m=np.asarray(starts["home_m"], np.float64),
                start_poses=[d["T_start"] for d in starts["draws"]],
                calib_A=np.asarray(calib["A"], np.float64).reshape(2, 2),
                calib_c=np.asarray(calib["c"], np.float64),
                cam=ArmCamera.load())   # CHANGED (ADDED 2026-10-19): the per-arm camera calibration for drawing


class ArmCamera:
    """CHANGED (ADDED 2026-10-19): world xy of each arm's FK point (vx300s/ee_arm_link, the wrist flange; what the
    commands and rollout_safety.json's boxes are in) -> camera_0 frame pixels, from camera_calib_arms.json (fitted on
    a teleop recording, see its _doc). Replaces the bundle's calib A for DRAWING: that one had the horizontal scale 35%
    too small and one transform for both arms, whose configured base poses disagree with the camera by ~3 deg."""

    PATH = Path(__file__).resolve().parent / "camera_calib_arms.json"

    def __init__(self, cfg: dict):
        self.M = [np.asarray(cfg[a]["M_px_per_m"], np.float64) for a in ("right", "left")]
        self.t = [np.asarray(cfg[a]["t_px"], np.float64) for a in ("right", "left")]
        self.fwd = [np.asarray(cfg[a]["forward_xy"], np.float64) for a in ("right", "left")]
        self.pad = float(cfg["pad_offset_m"])

    @classmethod
    def load(cls, path: str | Path | None = None) -> "ArmCamera":
        return cls(json.loads(Path(path or cls.PATH).read_text()))

    def fk_px(self, arm: int, xy) -> np.ndarray:
        """arm 0 = right, 1 = left: the FK point's pixel (u, v) in the 640x480 frame."""
        return self.M[arm] @ np.asarray(xy, np.float64) + self.t[arm]

    def pad_px(self, arm: int, xy) -> np.ndarray:
        """Where that arm's finger pads appear when its FK point is at xy (pad_offset_m along the arm's forward)."""
        return self.fk_px(arm, np.asarray(xy, np.float64) + self.pad * self.fwd[arm])


# ---------------------------------------------------------------------------------------------------------------------
# what the world model was trained on, repeated (interactive_world_sim/datasets/latent_dynamics/real_aloha_dataset.py)
# ---------------------------------------------------------------------------------------------------------------------
def achieved_world_xy(joint_pos: np.ndarray, base_pose_in_world: np.ndarray, kin_helper) -> np.ndarray:
    """The dataset's action: forward kinematics of the PUPPET joints -> world xy per arm, [right xy, left xy].
    The gripper joint is remapped puppet -> master first, exactly as in real_aloha_dataset.py:108-121."""
    from interactive_world_sim.utils.action_utils import joint_pos_to_action_primitive
    from interactive_world_sim.utils.aloha_conts import (MASTER_GRIPPER_JOINT_UNNORMALIZE_FN,
                                                         PUPPET_GRIPPER_JOINT_NORMALIZE_FN)
    jp = np.asarray(joint_pos, np.float64).copy()
    for arm in range(jp.shape[0] // 7):
        jp[arm * 7 + 6] = MASTER_GRIPPER_JOINT_UNNORMALIZE_FN(PUPPET_GRIPPER_JOINT_NORMALIZE_FN(jp[arm * 7 + 6]))
    return joint_pos_to_action_primitive(joint_pos=jp, ctrl_mode=CTRL_MODE,
                                         base_pose_in_world=np.asarray(base_pose_in_world, np.float64),
                                         kin_helper=kin_helper)[0].astype(np.float64)


def wrist_world_xy(joint_pos: np.ndarray, base_pose_in_world: np.ndarray, kin_helper) -> np.ndarray:
    """CHANGED (ADDED 2026-10-19): the TRUE world xy of each arm's FK point (vx300s/ee_arm_link), [right xy, left xy].
    achieved_world_xy above is the dataset's action, and joint_pos_to_action_primitive clips it to the robot-side
    workspace (0.25..1.0 m forward, +-0.25 m lateral in the arm's base frame): an arm beyond those limits reads as
    sitting on them. The safety checks and the camera calibration need where the wrist really is."""
    jp = np.asarray(joint_pos, np.float64)
    base = np.asarray(base_pose_in_world, np.float64)
    out = np.zeros(4)
    for arm in range(2):
        q = jp[7 * arm:7 * arm + 7]
        rob_t_eef = kin_helper.compute_fk_from_link_idx(np.concatenate([q, q[-1:]]), [kin_helper.sapien_eef_idx])[0]
        out[2 * arm:2 * arm + 2] = (base[arm] @ rob_t_eef)[:2, 3]
    return out


def crop128(frame_rgb: np.ndarray) -> np.ndarray:
    """The WM's image: centre crop to a square, INTER_AREA resize to 128 (real_aloha_dataset.py:134-139)."""
    from yixuan_utilities.draw_utils import center_crop
    return cv2.resize(center_crop(frame_rgb, (128, 128)), (128, 128), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------------------------------------------------
# the command path -- the ONE place a 4-D command becomes a robot command (the BC script imports this class)
# ---------------------------------------------------------------------------------------------------------------------
class CommandPath:
    """world xy (m) -> normalise -> clip to [-1, 1] -> metres -> env.exec_actions, as the collector sends a command."""

    def __init__(self, norm: ActionNormalizer):
        self.norm = norm

    def clip_norm(self, cmd_norm: np.ndarray) -> np.ndarray:
        """The WM's training range in its own units: every command the WM env ever let a policy send lies in here."""
        return np.clip(np.asarray(cmd_norm, np.float64), -1.0, 1.0)

    def clip_world(self, cmd_world: np.ndarray) -> np.ndarray:
        """The same clip, for a command given in metres."""
        return self.norm.unnormalize(self.clip_norm(self.norm.normalize(cmd_world)))

    def send(self, env, cmd_world: np.ndarray, t_cycle_end: float, joints: np.ndarray, base: np.ndarray,
             kin_helper) -> np.ndarray:
        """Clip and send one command, exactly as collect_real_aloha.py's exec_actions call (target = cycle end + 0.1 s).
        joint_actions = the IK the puppet itself will run (aloha_bimanual_puppet.py), only for the env's bookkeeping
        (the collector passes the master's joints there). Returns the command actually sent (metres)."""
        from interactive_world_sim.utils.action_utils import action_primitive_to_joint_pos
        cmd = self.clip_world(cmd_world)
        joint_cmd = action_primitive_to_joint_pos(cmd, CTRL_MODE, base, kin_helper, joints)
        target_time = t_cycle_end - time.monotonic() + time.time() + SEND_AHEAD_S
        if target_time <= time.time():      # RealAlohaEnv.exec_actions silently drops commands whose time has passed
            print("warning: this cycle ran > 0.2 s, its command arrives too late and the robot skips it")
        env.exec_actions(joint_actions=np.asarray(joint_cmd, np.float32)[None],
                         actions=np.asarray(cmd, np.float32)[None],
                         timestamps=np.array([target_time]))
        return cmd


def step_towards(cmd_world: np.ndarray, target_world: np.ndarray, max_step_m: float) -> np.ndarray:
    """Move each gripper's xy towards the target by at most max_step_m (used for HOME)."""
    out = np.asarray(cmd_world, np.float64).copy()
    for arm in range(2):
        d = target_world[2 * arm:2 * arm + 2] - out[2 * arm:2 * arm + 2]
        n = float(np.linalg.norm(d))
        out[2 * arm:2 * arm + 2] += d if n <= max_step_m else d * (max_step_m / n)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# screen <-> world: which key moves which arm in which direction (the calibration of the bundle)
# ---------------------------------------------------------------------------------------------------------------------
# key -> (key group, screen direction (dx, dy)), +x right, +y down. Group 0 = the gripper on the screen LEFT.
KEYMAP = {"w": (0, (0, -1)), "s": (0, (0, 1)), "a": (0, (-1, 0)), "d": (0, (1, 0)),
          "i": (1, (0, -1)), "k": (1, (0, 1)), "j": (1, (-1, 0)), "l": (1, (1, 0))}


def world_to_image128(xy: np.ndarray, A: np.ndarray, c: np.ndarray) -> np.ndarray:
    """One arm's world xy (m) -> pixel in the WM's 128-px image (the bundle's calibration)."""
    return A @ np.asarray(xy, np.float64) + c


def screen_to_world_dirs(A: np.ndarray) -> dict:
    """screen direction -> unit world direction, through the calibration (the camera has world y along screen x)."""
    dirs = {}
    for s in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        v = np.linalg.solve(A, np.asarray(s, np.float64))
        dirs[s] = v / np.linalg.norm(v)
    return dirs


def arm_on_screen_left(cmd_world: np.ndarray, A: np.ndarray, c: np.ndarray) -> int:
    """Index (0 = right robot, 1 = left robot) of the arm whose gripper is further left in the picture."""
    x0 = world_to_image128(cmd_world[0:2], A, c)[0]
    x1 = world_to_image128(cmd_world[2:4], A, c)[0]
    return 0 if x0 < x1 else 1


# ---------------------------------------------------------------------------------------------------------------------
# drawing the task on the camera frame
# ---------------------------------------------------------------------------------------------------------------------
_TPL = t_template(128)          # the T outline in the 128-px image, centred on its centroid (the CV labeler's template)


def image128_to_frame(pts: np.ndarray) -> np.ndarray:
    """128-px WM image -> 640x480 camera pixels (inverse of the centre crop + resize)."""
    pts = np.asarray(pts, np.float64)
    return np.stack([CROP_X0 + (pts[..., 0] + 0.5) * CROP_SCALE - 0.5, (pts[..., 1] + 0.5) * CROP_SCALE - 0.5], -1)


def t_polygon(pose: tuple) -> np.ndarray:
    """(cx, cy, theta_deg) in the 128-px image -> the T outline in camera pixels, int32 for cv2."""
    cx, cy, th = float(pose[0]), float(pose[1]), math.radians(float(pose[2]))
    rot = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    return image128_to_frame(_TPL @ rot.T + [cx, cy]).round().astype(np.int32).reshape(-1, 1, 2)


def goal_pose(goal: dict) -> tuple:
    return goal["cx"], goal["cy"], math.degrees(math.atan2(goal["sin_theta"], goal["cos_theta"]))


def draw_task(frame_bgr: np.ndarray, start_pose, goal: dict, cmd_world=None, A=None, c=None, cam=None) -> np.ndarray:
    """In place: start T (green), target T (red), the WM's crop (white dashes), the commanded grippers (dots).
    With cam (ArmCamera, 2026-10-19) each command is drawn at the commanded wrist (dot) with a ring where its finger
    pads go; without it, through the bundle's calib A, c as before (horizontally 35% too narrow)."""
    for x in range(CROP_X0, CROP_X0 + 480, 16):
        cv2.line(frame_bgr, (x, 0), (x + 8, 0), (255, 255, 255), 1)
        cv2.line(frame_bgr, (x, FRAME_H - 1), (x + 8, FRAME_H - 1), (255, 255, 255), 1)
    for x in (CROP_X0, CROP_X0 + 479):
        for y in range(0, FRAME_H, 16):
            cv2.line(frame_bgr, (x, y), (x, y + 8), (255, 255, 255), 1)
    if start_pose is not None:
        cv2.polylines(frame_bgr, [t_polygon(start_pose)], True, GREEN, 2, cv2.LINE_AA)
    cv2.polylines(frame_bgr, [t_polygon(goal_pose(goal))], True, RED, 2, cv2.LINE_AA)
    if cmd_world is not None and cam is not None:
        for arm, col in ((0, CYAN), (1, MAGENTA)):
            xy = cmd_world[2 * arm:2 * arm + 2]
            u, v = cam.fk_px(arm, xy)
            pu, pv = cam.pad_px(arm, xy)
            cv2.line(frame_bgr, (int(round(u)), int(round(v))), (int(round(pu)), int(round(pv))), col, 1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (int(round(u)), int(round(v))), 6, col, -1, cv2.LINE_AA)
            cv2.circle(frame_bgr, (int(round(pu)), int(round(pv))), 9, col, 2, cv2.LINE_AA)
    elif cmd_world is not None and A is not None:
        for arm, col in ((0, CYAN), (1, MAGENTA)):
            u, v = image128_to_frame(world_to_image128(cmd_world[2 * arm:2 * arm + 2], A, c))
            cv2.circle(frame_bgr, (int(round(u)), int(round(v))), 7, col, -1, cv2.LINE_AA)
    return frame_bgr


def task_panel(start_pose, goal: dict, shape: tuple) -> np.ndarray:
    """The collector's goal panel (DataSampler + multi_cam_vis.set_goal_img): filled T's on black, here the start (green)
    and the target (red); the visualiser blends it 50/50 with the camera image."""
    img = np.zeros((FRAME_H, FRAME_W, 3), np.uint8)
    if start_pose is not None:
        cv2.fillPoly(img, [t_polygon(start_pose)], GREEN)
    cv2.fillPoly(img, [t_polygon(goal_pose(goal))], RED)
    h, w = shape[:2]
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST) if (h, w) != (FRAME_H, FRAME_W) else img


def put_text(img: np.ndarray, lines: list, y0: int = 28) -> None:
    for k, s in enumerate(lines):
        cv2.putText(img, s, (10, y0 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, y0 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------------------------------------------------
# the robot (collect_real_aloha.py's construction) and the keyboard
# ---------------------------------------------------------------------------------------------------------------------
def make_env(output_dir: str, camera_serial: str = TOP_CAMERA_SERIAL):
    """RealAlohaEnv exactly as collect_real_aloha.py builds it (the PushT scene: bimanual_push, right + left), with only
    the top camera open, so it is camera_0."""
    from multiprocessing.managers import SharedMemoryManager
    from interactive_world_sim.real_world.real_aloha_env import RealAlohaEnv
    shm_manager = SharedMemoryManager()
    shm_manager.start()
    env = RealAlohaEnv(
        output_dir=output_dir,
        robot_sides=list(ROBOT_SIDES),
        ctrl_mode=CTRL_MODE,
        camera_serial_numbers=[camera_serial],
        # recording resolution
        obs_image_resolution=(FRAME_W, FRAME_H),
        frequency=FREQUENCY,
        enable_multi_cam_vis=True,
        record_raw_video=True,
        video_capture_fps=30,
        video_capture_resolution=(FRAME_W, FRAME_H),
        # number of threads per camera view for video recording (H.264)
        thread_per_video=3,
        # video recording quality, lower is better (but slower).
        video_crf=21,
        shm_manager=shm_manager,
    )
    env.start()
    env.shm_manager_ref = shm_manager   # CHANGED (ADDED 2026-10-21): so the rollouts can shut it down at exit
    return env


def read_robot(obs: dict, kin_helper) -> tuple:
    """-> (top camera frame RGB 480x640, puppet joints (14,), base poses (2, 4, 4), achieved world xy (4,))."""
    frame = obs["camera_0_color"][-1]
    joints = np.asarray(obs["curr_joint_pos"][-1], np.float64)
    base = np.asarray(obs["robot_base_pose_in_world"][-1], np.float64)
    return frame, joints, base, achieved_world_xy(joints, base, kin_helper)


class HeldKeys:
    """Which character keys are held right now (for the w/a/s/d, i/j/k/l moves), plus one-shot presses (h, n, q).
    The collector's KeystrokeCounter only counts presses; holding needs the releases too."""

    def __init__(self):
        from threading import Lock
        from pynput.keyboard import Listener
        self._held, self._presses, self._lock = set(), [], Lock()
        self._listener = Listener(on_press=self._on_press, on_release=self._on_release)
        self._listener.start()

    @staticmethod
    def _char(key):
        return getattr(key, "char", None)

    def _on_press(self, key):
        ch = self._char(key)
        if ch:
            with self._lock:
                if ch not in self._held:
                    self._presses.append(ch)
                self._held.add(ch)

    def _on_release(self, key):
        ch = self._char(key)
        if ch:
            with self._lock:
                self._held.discard(ch)

    def held(self) -> set:
        with self._lock:
            return set(self._held)

    def presses(self) -> list:
        with self._lock:
            p, self._presses = self._presses, []
            return p

    def stop(self):
        self._listener.stop()


def keyboard_delta(held: set, cmd_world: np.ndarray, bundle: dict, step_m: float) -> np.ndarray:
    """The 4-D displacement (m) the held move keys ask for this cycle: step_m along each pressed screen direction."""
    A, c = bundle["calib_A"], bundle["calib_c"]
    dirs = screen_to_world_dirs(A)
    left_arm = arm_on_screen_left(cmd_world, A, c)
    arm_of_group = {0: left_arm, 1: 1 - left_arm}
    delta = np.zeros(4)
    for key, (group, screen_dir) in KEYMAP.items():
        if key in held:
            arm = arm_of_group[group]
            delta[2 * arm:2 * arm + 2] += step_m * dirs[screen_dir]
    return delta


# ---------------------------------------------------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bundle", default=DEFAULT_BUNDLE, help="the task bundle (normaliser, goal, starts, calibration)")
    ap.add_argument("--step-mm", type=float, default=5.0, help="move per 10 Hz cycle while a key is held")
    ap.add_argument("--camera-serial", default=TOP_CAMERA_SERIAL, help="the top camera's serial (the only one opened)")
    ap.add_argument("--output-dir", default=str(REPO / "data/real_keyboard_tmp"), help="RealAlohaEnv's dir; nothing is written")
    args = ap.parse_args()

    from yixuan_utilities.kinematics_helper import KinHelper
    bundle = load_bundle(args.bundle)
    path = CommandPath(bundle["norm"])
    step_m = args.step_mm / 1000.0
    kin_helper = KinHelper(robot_name="trossen_vx300s")
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    env = make_env(args.output_dir, args.camera_serial)
    keys = HeldKeys()
    cv2.setNumThreads(1)
    time.sleep(1.0)

    draw_i = 0
    if env.multi_cam_vis is not None:
        env.multi_cam_vis.set_goal_img(task_panel(bundle["start_poses"][draw_i], bundle["goal"], env.multi_cam_vis.goal_img.shape))
    _, _, _, achieved = read_robot(env.get_obs_async(), kin_helper)
    cmd = path.clip_world(achieved)           # start from where the grippers are: no jump
    homing = False
    print(f"Ready. HOME = {np.round(bundle['home_m'], 3)} m. Hold w/a/s/d (left in picture) or i/j/k/l (right), "
          f"h = HOME, n = next start pose, q = quit. Click the camera window first.")

    dt = 1.0 / FREQUENCY
    while True:
        t_start = time.monotonic()
        t_cycle_end = t_start + dt
        obs = env.get_obs_async()
        frame, joints, base, achieved = read_robot(obs, kin_helper)
        effort = read_effort(obs)             # CHANGED (ADDED 2026-10-15): the puppet joints' present current (mA)

        # one-shot keys
        presses = keys.presses()
        if "q" in presses:
            break
        if "h" in presses:
            homing = True
        if "n" in presses:
            draw_i = (draw_i + 1) % len(bundle["start_poses"])
            if env.multi_cam_vis is not None:
                env.multi_cam_vis.set_goal_img(task_panel(bundle["start_poses"][draw_i], bundle["goal"], env.multi_cam_vis.goal_img.shape))

        # the command for this cycle: a held move key cancels HOME; otherwise keep the last command (hold position)
        delta = keyboard_delta(keys.held(), cmd, bundle, step_m)
        if delta.any():
            homing = False
            cmd = cmd + delta
        elif homing:
            cmd = step_towards(cmd, bundle["home_m"], step_m)
            homing = float(np.abs(cmd - bundle["home_m"]).max()) > 1e-4
        cmd = path.send(env, cmd, t_cycle_end, joints, base, kin_helper)   # clipped to [-1, 1] inside

        # the camera window
        vis = frame[:, :, ::-1].copy()
        draw_task(vis, bundle["start_poses"][draw_i], bundle["goal"], cmd, bundle["calib_A"], bundle["calib_c"], cam=bundle["cam"])
        clipped = np.abs(path.norm.normalize(cmd)) >= 1.0 - 1e-6
        put_text(vis, [f"start pose {draw_i}   {'HOMING' if homing else ''}",
                       f"cmd  R ({cmd[0]:+.3f}, {cmd[1]:+.3f})  L ({cmd[2]:+.3f}, {cmd[3]:+.3f}) m",
                       f"real R ({achieved[0]:+.3f}, {achieved[1]:+.3f})  L ({achieved[2]:+.3f}, {achieved[3]:+.3f}) m",
                       "at the range edge: " + (", ".join(n for n, k in zip(("R x", "R y", "L x", "L y"), clipped) if k) or "-"),
                       effort_text(effort)])
        cv2.imshow("keyboard control (q quit)", vis)
        cv2.pollKey()

        time.sleep(max(0.0, dt - (time.monotonic() - t_start)))
        if 1.0 / (time.monotonic() - t_start) < FREQUENCY - 1:
            print(f"Warning: control loop below {FREQUENCY - 1:.0f} Hz")

    keys.stop()
    env.stop()
    cv2.destroyAllWindows()
    print("bye")


if __name__ == "__main__":
    main()
