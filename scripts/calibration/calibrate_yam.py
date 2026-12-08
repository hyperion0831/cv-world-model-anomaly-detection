"""Calibrate the bimanual YAM rig against one calibration board fixed on the table.

The board defines the world frame. Put it flat on the table where the scene camera and
both wrist cameras can see it, and DO NOT MOVE IT until every stage is done (the stages
only agree with each other if they all saw the board in the same place).

    # 1. scene camera(s): board pose in each static camera -> world_T_cam
    python scripts/calibration/calibrate_yam.py scene
    # 2. per arm, eye-in-hand: teleop the follower so its wrist camera sees the board from
    #    12+ different poses -> world_T_base[side] and ee_T_cam[side]
    python scripts/calibration/calibrate_yam.py handeye --side right
    python scripts/calibration/calibrate_yam.py handeye --side left
    # 3. check: both grippers' FK projected into the scene camera while you teleop
    python scripts/calibration/calibrate_yam.py verify

The board defaults to the lab's ChArUco board (12 x 9 squares, 30 mm, DICT_5X5_250).
For another board: --board chessboard|charuco --cols/--rows (number of SQUARES, not inner
corners) --square <edge in m> [--marker <edge in m> --aruco_dict ...].

Keys (in the OpenCV window): SPACE capture, u undo last capture, ENTER solve and save,
q / ESC quit without saving. Results merge into
interactive_world_sim/real_world/yam/calib/calibration.json.
"""

import collections
import json
import os
import time
from typing import Dict, List, Tuple

import click
import cv2
import numpy as np

from interactive_world_sim.real_world.yam.arm_pair import ArmPair, Mode, Status
from interactive_world_sim.real_world.yam.geometry import (
    BoardDetector,
    BoardSpec,
    FollowerFK,
    average_T,
    inv_T,
    load_calibration,
    opencv_intrinsics_from_rs,
    rot_angle_deg,
    solve_robot_world_hand_eye,
    update_calibration,
)
from interactive_world_sim.real_world.yam.rig import SIDES, RigConfig

KEY_SPACE, KEY_ESC = 32, 27
STILL_S = 0.5  # arm must be still this long before a capture
STILL_RAD = 0.0035  # ~0.2 deg max joint motion within STILL_S
KEY_ENTER = (10, 13, 141)  # Return differs between highgui backends; 141 = keypad Enter

# The board used on the rig (2026-11-18): ChArUco 12 x 9 squares, DICT_5X5_250 (ids 0-53),
# 30 mm squares (30.1 mm measured with the D435i depth), ~21 mm markers (ratio 0.71 measured).
_LAB_BOARD = BoardSpec(kind="charuco", cols=12, rows=9, square=0.030, marker=0.021, aruco_dict="DICT_5X5_250")


class Camera:
    """One RealSense color stream with its factory intrinsics."""

    def __init__(self, serial: str, w: int = 640, h: int = 480) -> None:
        import pyrealsense2 as rs

        self.serial = serial
        self.pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, 30)
        prof = self.pipe.start(cfg)
        intr = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        # OpenCV forward distortion (the D405 reports the inverse Brown-Conrady model).
        self.K, self.dist, fit_px = opencv_intrinsics_from_rs(intr)
        self.dist_model = str(intr.model)
        if fit_px > 0.05:
            print(f"camera {serial}: {intr.model} converted to OpenCV, max fit error {fit_px:.3f} px")
        for _ in range(15):  # let auto exposure settle
            self.pipe.wait_for_frames()

    def read(self) -> np.ndarray:
        return np.asanyarray(self.pipe.wait_for_frames().get_color_frame().get_data()).copy()

    def close(self) -> None:
        self.pipe.stop()


def _board_options(f):  # noqa: ANN001
    for opt in reversed([
        click.option("--board", type=click.Choice(["chessboard", "charuco"]), default=_LAB_BOARD.kind),
        click.option("--cols", type=int, default=_LAB_BOARD.cols, help="Squares along the long side."),
        click.option("--rows", type=int, default=_LAB_BOARD.rows, help="Squares along the short side."),
        click.option("--square", type=float, default=_LAB_BOARD.square, help="Square edge [m]."),
        click.option("--marker", type=float, default=_LAB_BOARD.marker, help="ChArUco marker edge [m]."),
        click.option("--aruco_dict", default=_LAB_BOARD.aruco_dict),
    ]):
        f = opt(f)
    return f


def _spec(board: str, cols: int, rows: int, square: float, marker: float, aruco_dict: str) -> BoardSpec:
    if board == "charuco" and marker <= 0:
        raise click.UsageError("--marker is required for a ChArUco board")
    return BoardSpec(kind=board, cols=cols, rows=rows, square=square, marker=marker, aruco_dict=aruco_dict)


def _put(img: np.ndarray, lines: List[str], color=(0, 255, 255)) -> None:  # noqa: ANN001
    for i, line in enumerate(lines):
        cv2.putText(img, line, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


@click.group()
def cli() -> None:
    pass


# ---------------------------------------------------------------------------- scene
@cli.command()
@_board_options
@click.option("--n_frames", default=30, help="Detections averaged per camera.")
def scene(board: str, cols: int, rows: int, square: float, marker: float, aruco_dict: str, n_frames: int) -> None:
    """Static camera(s): world_T_cam from the board."""
    rig = RigConfig()
    spec = _spec(board, cols, rows, square, marker, aruco_dict)
    det = BoardDetector(spec)
    results: Dict[str, np.ndarray] = {}
    stats: Dict[str, float] = {}
    for serial in rig.scene_camera_serials:
        cam = Camera(serial)
        try:
            print(f"Scene camera {serial}: make the whole board visible, then SPACE to average {n_frames} frames.")
            while True:
                img = cam.read()
                T, corners, err = det.detect(img, cam.K, cam.dist)
                vis = img.copy()
                det.draw(vis, corners, T, cam.K, cam.dist)
                _put(vis, [f"scene {serial}", "board found" if T is not None else "board NOT found",
                           "SPACE: capture   q: quit"])
                cv2.imshow("calibrate scene", vis)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), KEY_ESC):
                    print("Aborted, nothing saved.")
                    return
                if k == KEY_SPACE and T is not None:
                    break
            Ts, errs = [], []
            while len(Ts) < n_frames:
                T, _, err = det.detect(cam.read(), cam.K, cam.dist)
                if T is not None:
                    Ts.append(T)
                    errs.append(err)
            cam_T_world = average_T(Ts)
            spread_mm = 1000 * max(np.linalg.norm(T[:3, 3] - cam_T_world[:3, 3]) for T in Ts)
            results[serial] = inv_T(cam_T_world)
            stats[f"scene_{serial}_reproj_px"] = float(np.mean(errs))
            print(f"  reprojection {np.mean(errs):.2f} px, frame-to-frame spread {spread_mm:.1f} mm, "
                  f"camera {np.linalg.norm(cam_T_world[:3, 3]):.3f} m from the board origin")
        finally:
            cam.close()
    cv2.destroyAllWindows()
    path = update_calibration(rig.calib_dir, spec, world_T_cam=results, stats=stats)
    print(f"Saved {path}")


MAX_TRANS_MM, MAX_ROT_DEG = 5.0, 1.0  # mean hand-eye residuals accepted into calibration.json


def _solve_and_save(rig: RigConfig, spec: BoardSpec, side: str, samples: list, images: list,
                    n_corners: list) -> bool:
    """Solve the hand-eye problem; update calibration.json only if the residuals are acceptable.
    The samples (with images) are always written next to it for offline checks."""
    world_T_base, ee_T_cam, stats = solve_robot_world_hand_eye(
        [s[0] for s in samples], [s[1] for s in samples]
    )
    print("world_T_base =\n", np.round(world_T_base, 4))
    print("ee_T_cam =\n", np.round(ee_T_cam, 4))
    print("residuals:", {k: round(v, 2) for k, v in stats.items()})
    stamp = time.strftime("%Y%m%d_%H%M%S")
    npz = os.path.join(rig.calib_dir, f"handeye_{side}_samples_{stamp}.npz")
    os.makedirs(rig.calib_dir, exist_ok=True)
    np.savez(npz, cam_T_world=np.stack([s[0] for s in samples]),
             base_T_ee=np.stack([s[1] for s in samples]), q=np.stack([s[2] for s in samples]),
             images=np.stack(images), n_corners=np.array(n_corners))
    print(f"samples saved to {npz}")
    if stats["trans_err_mean_mm"] > MAX_TRANS_MM or stats["rot_err_mean_deg"] > MAX_ROT_DEG:
        print(f"REJECTED: residuals above {MAX_TRANS_MM} mm / {MAX_ROT_DEG} deg, calibration.json not "
              f"updated. Check that the board did not move and the camera mount is rigid.")
        return False
    path = update_calibration(
        rig.calib_dir, spec,
        world_T_base={side: world_T_base}, ee_T_cam={side: ee_T_cam},
        stats={f"handeye_{side}_{k}": v for k, v in stats.items()} | {f"handeye_{side}_n": len(samples)},
    )
    print(f"Saved {path}")
    return True


def _wait_park_confirm(sides: List[str], sim: bool) -> None:
    """Parking moves the arms: wait until the operator holds the followers and presses p."""
    if sim or not sides:
        return
    msg = f"HOLD the {' + '.join(sides)} follower(s), then press p to park (arms move to rest)"
    print(msg)
    img = np.zeros((160, 900, 3), np.uint8)
    img[:] = (0, 0, 140)
    _put(img, [msg, "arms stay compliant (gravity comp) until then"])
    while True:
        cv2.imshow("park arms", img)
        if cv2.waitKey(50) & 0xFF == ord("p"):
            return


# -------------------------------------------------------------------------- handeye
@cli.command()
@_board_options
@click.option("--side", type=click.Choice(SIDES), required=True)
@click.option("--min_samples", default=12)
@click.option("--hand_guide", is_flag=True, help="Move the follower by hand (gravity comp) instead of teleop.")
@click.option("--sim", is_flag=True, help="Simulated arm (pipeline test only).")
@click.option("--resume", is_flag=True, help="Continue from the samples captured in the last run.")
def handeye(board: str, cols: int, rows: int, square: float, marker: float, aruco_dict: str, side: str,
            min_samples: int, hand_guide: bool, sim: bool, resume: bool) -> None:
    """Wrist camera (eye-in-hand): world_T_base[side] and ee_T_cam[side]."""
    rig = RigConfig()
    spec = _spec(board, cols, rows, square, marker, aruco_dict)
    det = BoardDetector(spec)
    arm = rig.arms[side]
    assert arm.wrist_camera_serial is not None
    fk = FollowerFK(rig.follower_arm_type, rig.follower_gripper_type)
    pair = ArmPair(arm, rig, sim=sim, follower_only=hand_guide)  # the leader is not needed by hand
    pair.start()
    if not pair.wait_ready(30.0):
        print("\n".join(pair.messages()))
        pair.stop(park=False)
        raise SystemExit(f"{side} arm pair did not come up")
    pair.set_mode(Mode.IDLE if hand_guide else Mode.TELEOP)
    cam = Camera(arm.wrist_camera_serial)
    samples: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # (cam_T_world, base_T_ee, q)
    partial = os.path.join(rig.calib_dir, f"handeye_{side}_partial.npz")
    if resume and os.path.exists(partial):
        z = np.load(partial)
        samples = list(zip(z["cam_T_world"], z["base_T_ee"], z["q"]))
        images = list(z["images"]) if "images" in z else [np.zeros((1, 1, 3), np.uint8)] * len(samples)
        n_corners = list(z["n_corners"]) if "n_corners" in z else [0] * len(samples)
        print(f"resumed {len(samples)} samples from {partial}")
    else:
        images, n_corners = [], []

    def _autosave() -> None:
        os.makedirs(rig.calib_dir, exist_ok=True)
        if samples:
            np.savez(partial, cam_T_world=np.stack([s[0] for s in samples]),
                     base_T_ee=np.stack([s[1] for s in samples]), q=np.stack([s[2] for s in samples]),
                     images=np.stack(images), n_corners=np.array(n_corners))

    quit_armed = 0.0
    hist: collections.deque = collections.deque()
    print(f"Move the {side} follower ({'by hand' if hand_guide else 'with its leader'}) so the wrist camera "
          f"sees the board; hold still and press SPACE. Vary orientation a lot (tilt 20-40 deg in "
          f"different directions, different distances). {min_samples}+ samples, then ENTER.")
    try:
        while True:
            img = cam.read()
            st = pair.get_state()
            T, corners, err = det.detect(img, cam.K, cam.dist)
            # Still = every joint moved < STILL_RAD over the last STILL_S (velocity readings are too
            # noisy while hand-guiding). The frame must not predate the arm stopping.
            now = time.time()
            hist.append((now, st["follower_pos"][:6].copy()))
            while hist and now - hist[0][0] > STILL_S:
                hist.popleft()
            span = now - hist[0][0] if hist else 0.0
            qs = np.stack([h[1] for h in hist])
            still = span > 0.8 * STILL_S and float((qs.max(0) - qs.min(0)).max()) < STILL_RAD
            vis = img.copy()
            det.draw(vis, corners, T, cam.K, cam.dist)
            diversity = ""
            if T is not None and samples:
                diversity = f"  min angle to captured: {min(rot_angle_deg(T[:3, :3].T @ s[0][:3, :3]) for s in samples):.0f} deg"
            _put(vis, [f"{side} wrist {arm.wrist_camera_serial}   samples {len(samples)}/{min_samples}",
                       ("board found" if T is not None else "board NOT found") + diversity,
                       "arm still" if still else "arm MOVING (hold still 0.5 s)",
                       "SPACE capture  u undo  ENTER solve  q quit"])
            for m in pair.messages():
                print(m)
            cv2.imshow("calibrate hand-eye", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), KEY_ESC):
                if samples and time.time() - quit_armed > 3.0:
                    quit_armed = time.time()
                    print(f"{len(samples)} samples captured (ENTER solves). Press q again within 3 s to quit; "
                          f"they stay in {partial} for --resume.")
                    continue
                print("Aborted, calibration not updated." + (" Samples kept for --resume." if samples else ""))
                return
            if k == KEY_SPACE:
                if T is None:
                    print("board not detected")
                elif not still:
                    print("arm is moving, hold it still")
                elif err > 1.0:
                    print(f"reprojection {err:.2f} px too high (blur / glare?), try again")
                else:
                    # Fresh frame bracketed by two joint readings: reject if the arm moved in between.
                    q0 = pair.get_state()["follower_pos"].copy()
                    for _ in range(3):
                        img = cam.read()
                    q1 = pair.get_state()["follower_pos"].copy()
                    T, corners, err = det.detect(img, cam.K, cam.dist)
                    if T is None or err > 1.0 or np.abs(q1[:6] - q0[:6]).max() > 0.002:
                        print("arm moved or board lost while grabbing the frame, try again")
                        continue
                    q = 0.5 * (q0 + q1)
                    samples.append((T, fk.base_T_ee(q), q))
                    images.append(img)
                    n_corners.append(len(corners))
                    _autosave()
                    print(f"sample {len(samples)}: reproj {err:.2f} px, {len(corners)} corners")
            if k == ord("u") and samples:
                samples.pop()
                images.pop()
                n_corners.pop()
                _autosave()
                print(f"removed, {len(samples)} left")
            if k in KEY_ENTER:
                if len(samples) < min_samples:
                    print(f"need {min_samples} samples, have {len(samples)}")
                    continue
                _solve_and_save(rig, spec, side, samples, images, n_corners)
                return
    finally:
        cam.close()
        pair.set_mode(Mode.IDLE)
        _wait_park_confirm([side], sim)
        cv2.destroyAllWindows()
        pair.stop(park=True)


# --------------------------------------------------------------------- handeye_auto
@cli.command("handeye_auto")
@_board_options
@click.option("--side", type=click.Choice(SIDES), required=True)
@click.option("--poses", "poses_path", default=None,
              help="npz with a 'q' array of joint poses (default: newest hand-eye samples of this side).")
@click.option("--vel", default=0.3, help="Max joint speed [rad/s] between poses.")
@click.option("--settle", default=1.5, help="Seconds to wait at each pose before the capture.")
@click.option("--sim", is_flag=True, help="Simulated arm (pipeline test only).")
def handeye_auto(board: str, cols: int, rows: int, square: float, marker: float, aruco_dict: str, side: str,
                 poses_path: str, vel: float, settle: float, sim: bool) -> None:
    """Replay recorded joint poses (each sees the board) under position control and calibrate.

    The follower moves by itself: stay at the rig, SPACE / q in the window makes it compliant."""
    import glob

    rig = RigConfig()
    spec = _spec(board, cols, rows, square, marker, aruco_dict)
    det = BoardDetector(spec)
    arm = rig.arms[side]
    if poses_path is None:
        cands = sorted(glob.glob(os.path.join(rig.calib_dir, f"*handeye_{side}_samples*.npz")), key=os.path.getmtime)
        if not cands:
            raise SystemExit(f"no recorded poses for {side}; run handeye --hand_guide first or pass --poses")
        poses_path = cands[-1]
    poses = []
    for q in np.load(poses_path)["q"]:  # drop repeated poses
        if all(np.abs(q[:6] - p[:6]).max() > 0.02 for p in poses):
            poses.append(q)
    print(f"{len(poses)} poses from {poses_path}")
    fk = FollowerFK(rig.follower_arm_type, rig.follower_gripper_type)
    pair = ArmPair(arm, rig, sim=sim, goto_vel=vel, follower_only=True)
    pair.start()
    if not pair.wait_ready(30.0):
        print("\n".join(pair.messages()))
        pair.stop(park=False)
        raise SystemExit(f"{side} arm pair did not come up")
    pair.set_mode(Mode.IDLE)
    cam = Camera(arm.wrist_camera_serial)
    samples: list = []
    images: list = []
    n_corners: list = []
    win = "hand-eye auto"

    def _show(img: np.ndarray, lines: List[str]) -> int:
        vis = img.copy()
        _put(vis, lines)
        cv2.imshow(win, vis)
        return cv2.waitKey(1) & 0xFF

    def _stop_key(k: int) -> bool:
        return k in (KEY_SPACE, ord("q"), KEY_ESC)

    aborted = False
    try:
        while True:  # wait for the operator
            k = _show(cam.read(), [f"{side}: {len(poses)} poses at <= {vel} rad/s",
                                   "Stay at the rig. g: start   SPACE/q: stop (arm goes compliant)"])
            if k == ord("g"):
                break
            if _stop_key(k):
                aborted = True
                return
        for i, target in enumerate(poses):
            pair.goto(target)
            t_reached = None
            while True:
                img = cam.read()
                st = pair.get_state()
                for m in pair.messages():
                    print(m)
                if pair.status != Status.READY or pair.mode != Mode.GOTO:
                    aborted = True
                    print("arm stopped (fault or e-stop), aborting")
                    return
                # synced may still refer to the previous target: compare the published command.
                if np.abs(st["follower_cmd"] - target).max() < 1e-6:
                    t_reached = t_reached or time.time()
                    if (time.time() - t_reached > settle
                            and float(np.abs(st["follower_vel"][:6]).max()) < 0.01):
                        break
                k = _show(img, [f"pose {i + 1}/{len(poses)}  " + ("settling" if t_reached else "moving"),
                                f"samples {len(samples)}", "SPACE/q: STOP"])
                if _stop_key(k):
                    aborted = True
                    pair.set_mode(Mode.IDLE)
                    print("stopped by operator")
                    return
            q0 = pair.get_state()["follower_pos"].copy()
            for _ in range(3):
                img = cam.read()
            q1 = pair.get_state()["follower_pos"].copy()
            T, corners, err = det.detect(img, cam.K, cam.dist)
            vis = img.copy()
            det.draw(vis, corners, T, cam.K, cam.dist)
            _show(vis, [f"pose {i + 1}/{len(poses)} captured" if T is not None else "board NOT found"])
            if T is None or err > 1.0 or np.abs(q1[:6] - q0[:6]).max() > 0.002:
                print(f"pose {i + 1}: skipped (board {'lost' if T is None else f'reproj {err:.2f} px'})")
                continue
            q = 0.5 * (q0 + q1)
            samples.append((T, fk.base_T_ee(q), q))
            images.append(img)
            n_corners.append(len(corners))
            print(f"pose {i + 1}: reproj {err:.2f} px, {len(corners)} corners, "
                  f"cmd-vs-measured {np.degrees(np.abs(q[:6] - target[:6]).max()):.2f} deg")
        pair.set_mode(Mode.IDLE)
        if len(samples) < 8:
            print(f"only {len(samples)} usable poses, not solving")
            return
        _solve_and_save(rig, spec, side, samples, images, n_corners)
    finally:
        cam.close()
        pair.set_mode(Mode.IDLE)
        if aborted:
            print("arm is compliant (gravity comp)")
        _wait_park_confirm([side], sim)
        cv2.destroyAllWindows()
        pair.stop(park=True)


# ------------------------------------------------------------------------ hold_test
@cli.command("hold_test")
@_board_options
@click.option("--side", type=click.Choice(SIDES), required=True)
@click.option("--pose_index", default=-1, help="Which recorded hand-eye pose to hold (default: most corners).")
@click.option("--sim", is_flag=True)
def hold_test(board: str, cols: int, rows: int, square: float, marker: float, aruco_dict: str, side: str,
              pose_index: int, sim: bool) -> None:
    """Hold the follower at a recorded pose under position control and log, live, how far the wrist
    camera turns (seen from the board) versus how far the joint readings move while the operator
    pushes on the camera / gripper / links. Finds mechanical play between encoders and camera."""
    import glob

    rig = RigConfig()
    spec = _spec(board, cols, rows, square, marker, aruco_dict)
    det = BoardDetector(spec)
    arm = rig.arms[side]
    cands = sorted(glob.glob(os.path.join(rig.calib_dir, f"*handeye_{side}_samples*.npz")), key=os.path.getmtime)
    z = np.load(cands[-1])
    if pose_index < 0:
        pose_index = int(np.argmax(z["n_corners"])) if "n_corners" in z else 0
    target = z["q"][pose_index]
    print(f"holding pose {pose_index} of {cands[-1]}")
    pair = ArmPair(arm, rig, sim=sim, goto_vel=0.3, follower_only=True)
    pair.start()
    if not pair.wait_ready(30.0):
        print("\n".join(pair.messages()))
        pair.stop(park=False)
        raise SystemExit(f"{side} follower did not come up")
    pair.set_mode(Mode.IDLE)
    cam = Camera(arm.wrist_camera_serial)
    log: List[np.ndarray] = []
    log_path = os.path.join(rig.calib_dir, f"hold_test_{side}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
    ref_T = ref_q = None
    win = "hold test"
    try:
        while True:
            img = cam.read()
            k = _show_lines(win, img, [f"{side}: g = move to pose {pose_index} and hold, q = quit"])
            if k == ord("g"):
                break
            if k in (ord("q"), KEY_ESC):
                return
        pair.goto(target)
        t_last = 0.0
        while True:
            img = cam.read()
            st = pair.get_state()
            for m in pair.messages():
                print(m)
            if pair.status != Status.READY:
                print("arm fault, stopping")
                return
            arrived = np.abs(st["follower_cmd"] - target).max() < 1e-6
            T, corners, err = det.detect(img, cam.K, cam.dist)
            q = st["follower_pos"][:6].copy()
            lines = ["moving to pose ..." if not arrived else "HOLDING: push camera / gripper / links gently",
                     "r: reset reference   q: quit (then hold the arm, p to park)"]
            if arrived and T is not None:
                if ref_T is None:
                    ref_T, ref_q = T.copy(), q.copy()
                D = inv_T(ref_T) @ T
                cam_rot = rot_angle_deg(D[:3, :3])
                cam_mm = 1000 * float(np.linalg.norm(D[:3, 3]))
                dq = np.degrees(q - ref_q)
                lines += [f"camera turned {cam_rot:5.2f} deg, moved {cam_mm:5.1f} mm (vs reference)",
                          "joints moved [deg]: " + " ".join(f"{v:+5.2f}" for v in dq),
                          f"unexplained ~ {max(0.0, cam_rot - float(np.abs(dq).sum())):4.2f} deg"]
                if time.time() - t_last > 0.1:
                    t_last = time.time()
                    log.append(np.r_[t_last, q, T[:3, :3].ravel(), T[:3, 3]])
            elif arrived:
                lines.append("board NOT visible")
            vis = img.copy()
            det.draw(vis, corners, T, cam.K, cam.dist)
            k = _show_lines(win, vis, lines)
            if k == ord("r"):
                ref_T = None
            if k in (ord("q"), KEY_ESC):
                return
    finally:
        cam.close()
        if log:
            np.savez(log_path, log=np.stack(log), target=target)
            print(f"log saved to {log_path} ({len(log)} rows)")
        pair.set_mode(Mode.IDLE)
        _wait_park_confirm([side], sim)
        cv2.destroyAllWindows()
        pair.stop(park=True)


@cli.command("joint_test")
@_board_options
@click.option("--side", type=click.Choice(SIDES), required=True)
@click.option("--delta_deg", default=6.0, help="Per-joint excursion (+/-) from the hold pose.")
@click.option("--settle", default=1.5)
@click.option("--sim", is_flag=True)
def joint_test(board: str, cols: int, rows: int, square: float, marker: float, aruco_dict: str, side: str,
               delta_deg: float, settle: float, sim: bool) -> None:
    """Move one joint at a time by +/-delta from a pose that sees the board and compare the rotation
    the wrist camera sees (from the board) with the encoder reading. Independent of the hand-eye
    result: the camera rotation angle between the + and - captures must equal the joint motion."""
    import glob

    rig = RigConfig()
    spec = _spec(board, cols, rows, square, marker, aruco_dict)
    det = BoardDetector(spec)
    arm = rig.arms[side]
    cands = sorted(glob.glob(os.path.join(rig.calib_dir, f"*handeye_{side}_samples*.npz")), key=os.path.getmtime)
    z = np.load(cands[-1])
    home = z["q"][int(np.argmax(z["n_corners"])) if "n_corners" in z else 0].copy()
    d = np.radians(delta_deg)
    plan = [("home", home.copy())]
    for j in range(6):
        for sgn in (+1, -1):
            t = home.copy()
            t[j] += sgn * d
            plan.append((f"j{j + 1}{'+' if sgn > 0 else '-'}", t))
        plan.append(("home", home.copy()))
    pair = ArmPair(arm, rig, sim=sim, goto_vel=0.2, follower_only=True)
    pair.start()
    if not pair.wait_ready(30.0):
        print("\n".join(pair.messages()))
        pair.stop(park=False)
        raise SystemExit(f"{side} follower did not come up")
    pair.set_mode(Mode.IDLE)
    cam = Camera(arm.wrist_camera_serial)
    rec: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    homes: List[Tuple[np.ndarray, np.ndarray]] = []
    win = "joint test"
    try:
        while True:
            k = _show_lines(win, cam.read(), [f"{side}: each joint +/-{delta_deg:.0f} deg from a board view",
                                              "Stay at the rig. g: start   SPACE/q: stop (arm compliant)"])
            if k == ord("g"):
                break
            if k in (KEY_SPACE, ord("q"), KEY_ESC):
                return
        for name, target in plan:
            pair.goto(target)
            t_reached = None
            while True:
                img = cam.read()
                st = pair.get_state()
                for m in pair.messages():
                    print(m)
                if pair.status != Status.READY or pair.mode != Mode.GOTO:
                    print("arm stopped (fault or e-stop), aborting")
                    return
                if np.abs(st["follower_cmd"] - target).max() < 1e-6:
                    t_reached = t_reached or time.time()
                    if time.time() - t_reached > settle:
                        break
                k = _show_lines(win, img, [f"{name}", "SPACE/q: STOP"])
                if k in (KEY_SPACE, ord("q"), KEY_ESC):
                    print("stopped by operator")
                    return
            q0 = pair.get_state()["follower_pos"].copy()
            for _ in range(3):
                img = cam.read()
            q1 = pair.get_state()["follower_pos"].copy()
            T, corners, err = det.detect(img, cam.K, cam.dist)
            if T is None:
                print(f"{name}: board not visible")
                continue
            entry = (inv_T(T), 0.5 * (q0 + q1))  # world_T_cam, joints
            if name == "home":
                homes.append(entry)
            else:
                rec[name] = entry
        print("\njoint | encoder moved | camera turned | ratio | camera axis (cam frame)")
        out = {}
        for j in range(6):
            a, b = rec.get(f"j{j + 1}+"), rec.get(f"j{j + 1}-")
            if a is None or b is None:
                print(f"  j{j + 1}: missing capture")
                continue
            enc = float(np.degrees(a[1][j] - b[1][j]))
            other = float(np.degrees(np.abs(np.delete(a[1][:6] - b[1][:6], j)).max()))
            D = inv_T(b[0]) @ a[0]
            rv = cv2.Rodrigues(D[:3, :3])[0].ravel()
            cam_deg = float(np.degrees(np.linalg.norm(rv)))
            axis = rv / max(np.linalg.norm(rv), 1e-9)
            out[f"j{j + 1}"] = dict(encoder_deg=enc, camera_deg=cam_deg, axis=axis.tolist(), other_joints_deg=other)
            print(f"  j{j + 1}  | {enc:7.2f} deg   | {cam_deg:7.2f} deg   | {cam_deg / abs(enc):5.3f} | "
                  f"{np.round(axis, 3)}  (other joints moved {other:.2f} deg)")
        if len(homes) > 1:
            drift = max(rot_angle_deg((inv_T(homes[0][0]) @ h[0])[:3, :3]) for h in homes)
            print(f"home repeatability: camera {drift:.2f} deg over {len(homes)} returns")
        path = os.path.join(rig.calib_dir, f"joint_test_{side}_{time.strftime('%Y%m%d_%H%M%S')}.npz")
        np.savez(path, result=json.dumps(out), home=home,
                 rec=json.dumps({k: [v[0].tolist(), v[1].tolist()] for k, v in rec.items()}))
        print(f"saved {path}")
    finally:
        cam.close()
        pair.set_mode(Mode.IDLE)
        _wait_park_confirm([side], sim)
        cv2.destroyAllWindows()
        pair.stop(park=True)


def _show_lines(win: str, img: np.ndarray, lines: List[str]) -> int:
    vis = img.copy()
    _put(vis, lines)
    cv2.imshow(win, vis)
    return cv2.waitKey(1) & 0xFF


# --------------------------------------------------------------------------- verify
@cli.command()
@click.option("--sim", is_flag=True)
def verify(sim: bool) -> None:
    """Teleop both arms and draw each gripper's FK (grasp_site) into the scene camera."""
    rig = RigConfig()
    calib = load_calibration(rig.calib_dir)
    if calib is None:
        raise SystemExit("no calibration file yet")
    fk = FollowerFK(rig.follower_arm_type, rig.follower_gripper_type)
    serial = rig.scene_camera_serials[0]
    if serial not in calib["world_T_cam"]:
        raise SystemExit(f"scene camera {serial} not calibrated")
    cam_T_world = inv_T(calib["world_T_cam"][serial])
    pairs = {}
    for side in SIDES:
        if side in calib["world_T_base"]:
            pairs[side] = ArmPair(rig.arms[side], rig, sim=sim)
            pairs[side].start()
    for side, p in pairs.items():
        if not p.wait_ready(30.0):
            print(f"{side} did not come up:", p.messages())
        p.set_mode(Mode.TELEOP)
    cam = Camera(serial)
    print("Each gripper should carry its dot + axes (red x, green y, blue z of grasp_site). q to quit.")
    try:
        while True:
            img = cam.read()
            for side, p in pairs.items():
                world_T_ee = calib["world_T_base"][side] @ fk.base_T_ee(p.get_state()["follower_pos"])
                c_T_ee = cam_T_world @ world_T_ee
                rvec = cv2.Rodrigues(c_T_ee[:3, :3])[0]
                cv2.drawFrameAxes(img, cam.K, cam.dist, rvec, c_T_ee[:3, 3], 0.05)
                uv, _ = cv2.projectPoints(np.zeros((1, 3)), rvec, c_T_ee[:3, 3], cam.K, cam.dist)
                u, v = uv.ravel().astype(int)
                cv2.circle(img, (u, v), 6, (255, 0, 255), -1)
                cv2.putText(img, side, (u + 8, v), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)
            cv2.imshow("verify calibration", img)
            if cv2.waitKey(1) & 0xFF in (ord("q"), KEY_ESC):
                break
    finally:
        cam.close()
        for p in pairs.values():
            p.set_mode(Mode.IDLE)
        _wait_park_confirm(list(pairs), sim)
        cv2.destroyAllWindows()
        for p in pairs.values():
            p.stop(park=True)


if __name__ == "__main__":
    cli()
