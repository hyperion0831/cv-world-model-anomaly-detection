"""Kinematics, calibration board detection and the calibration file of the YAM rig.

Frame conventions (all 4x4 homogeneous, ``a_T_b`` maps points in frame b to frame a):
  world   the calibration board frame (origin at the board's first inner corner,
          z out of the board), fixed on the table during calibration
  base    a follower's base frame (i2rt / MuJoCo model frame)
  ee      the follower's ``grasp_site`` (i2rt MuJoCo model)
  cam     an OpenCV camera frame (x right, y down, z forward)

Stored in the calibration json:
  world_T_base[side]      follower base in world
  ee_T_cam[side]          wrist camera in the follower's ee frame
  world_T_cam[serial]     static (scene) cameras in world
The recorded episodes store ``camera_*_extrinsics`` as ``cam_T_world`` (world -> camera),
the same convention as the ALOHA collector.
"""

import datetime
import json
import os
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

CALIB_FILENAME = "calibration.json"


# ----------------------------------------------------------------------------- FK
class FollowerFK:
    """Forward kinematics of a follower arm (6 arm joints; the gripper does not move grasp_site)."""

    def __init__(self, arm_type: str = "yam", gripper_type: str = "linear_4310",
                 site: str = "grasp_site") -> None:
        import mujoco
        from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml

        xml = combine_arm_and_gripper_xml(
            ArmType.from_string_name(arm_type), GripperType.from_string_name(gripper_type)
        )
        self._mj = mujoco
        self._model = mujoco.MjModel.from_xml_path(xml)
        self._data = mujoco.MjData(self._model)
        self._site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, site)
        assert self._site_id >= 0, f"site {site} not in model"
        # Finger slide joints after the 6 arm joints (linear_4310: joint7/joint8, 0..0.0475 m).
        self._finger_range = self._model.jnt_range[6:, :].copy()

    def full_joint_pos(self, q: np.ndarray) -> np.ndarray:
        """6 arm joints + finger joint positions (ALOHA's full_joint_pos), from 6 joints + normalized
        gripper (0 = closed, 1 = open), mapped linearly onto each finger joint's range."""
        g = float(np.clip(np.asarray(q)[6], 0.0, 1.0))
        lo, hi = self._finger_range[:, 0], self._finger_range[:, 1]
        return np.concatenate([np.asarray(q)[:6], lo + g * (hi - lo)])

    def base_T_ee(self, q: np.ndarray) -> np.ndarray:
        self._data.qpos[:] = 0.0
        self._data.qpos[:6] = np.asarray(q)[:6]
        self._mj.mj_kinematics(self._model, self._data)
        tf = np.eye(4)
        tf[:3, :3] = self._data.site_xmat[self._site_id].reshape(3, 3)
        tf[:3, 3] = self._data.site_xpos[self._site_id]
        return tf


# ----------------------------------------------------------------------------- IK
def fixed_ee_rotation(pitch_deg: float, yaw_deg: float = 0.0) -> np.ndarray:
    """Fixed grasp_site orientation in the arm's base frame (x forward, y left, z up).

    At yaw 0 the approach axis (site z) is tilted ``pitch_deg`` down from the base's forward axis
    (90 = straight down) and the fingers close along the base y axis. ``yaw_deg`` then turns the
    whole gripper about the base z axis. ALOHA's bimanual_rope uses theta = 5 pi / 12 on the
    ViperX ee_arm_link, i.e. pitch 15 and yaw 0 in this convention."""
    home = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]])  # site at q = 0
    p, y = np.radians(pitch_deg), np.radians(yaw_deg)
    ry = np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0.0], [np.sin(y), np.cos(y), 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ home


class ArmIK(FollowerFK):
    """Damped least-squares IK on grasp_site (position + orientation), warm-started.

    Fast enough for the 200 Hz pair loop (a few MuJoCo Jacobians per call). Joint limits are
    the model's ranges. ``solve`` returns the best joints found plus the residual errors, so
    the caller decides what to do with an unreachable target."""

    def __init__(self, *args, rot_weight: float = 0.3, damping: float = 1e-3, **kwargs) -> None:  # noqa: ANN002, ANN003
        super().__init__(*args, **kwargs)
        self._lo = self._model.jnt_range[:6, 0].copy()
        self._hi = self._model.jnt_range[:6, 1].copy()
        self._w = np.array([1.0, 1.0, 1.0, rot_weight, rot_weight, rot_weight])  # m vs rad
        self._damp2 = damping ** 2
        self._jp = np.zeros((3, self._model.nv))
        self._jr = np.zeros((3, self._model.nv))

    def _site(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        self._data.qpos[:] = 0.0
        self._data.qpos[:6] = q
        self._mj.mj_kinematics(self._model, self._data)
        self._mj.mj_comPos(self._model, self._data)
        return self._data.site_xpos[self._site_id].copy(), self._data.site_xmat[self._site_id].reshape(3, 3).copy()

    def solve(self, pos: np.ndarray, rot: np.ndarray, q0: np.ndarray, iters: int = 30,
              tol_pos: float = 2e-4, tol_rot: float = 2e-3) -> Tuple[np.ndarray, float, float]:
        """Returns (q (6,), position error [m], rotation error [rad])."""
        q = np.clip(np.asarray(q0, dtype=float)[:6].copy(), self._lo, self._hi)
        for _ in range(iters):
            p, R = self._site(q)
            e_p = pos - p
            e_r = 0.5 * (np.cross(R[:, 0], rot[:, 0]) + np.cross(R[:, 1], rot[:, 1]) + np.cross(R[:, 2], rot[:, 2]))
            if np.linalg.norm(e_p) < tol_pos and np.linalg.norm(e_r) < tol_rot:
                break
            self._mj.mj_jacSite(self._model, self._data, self._jp, self._jr, self._site_id)
            J = np.vstack([self._jp[:, :6], self._jr[:, :6]]) * self._w[:, None]
            e = np.concatenate([e_p, e_r]) * self._w
            dq = J.T @ np.linalg.solve(J @ J.T + self._damp2 * np.eye(6), e)
            step = np.abs(dq).max()
            if step > 0.2:  # keep each iteration small: stays on the warm-started branch
                dq *= 0.2 / step
            q = np.clip(q + dq, self._lo, self._hi)
        p, R = self._site(q)
        e_r = 0.5 * (np.cross(R[:, 0], rot[:, 0]) + np.cross(R[:, 1], rot[:, 1]) + np.cross(R[:, 2], rot[:, 2]))
        return q, float(np.linalg.norm(pos - p)), float(np.linalg.norm(e_r))


# --------------------------------------------------------------------------- board
@dataclass
class BoardSpec:
    """A planar calibration target.

    chessboard: ``cols`` x ``rows`` *squares*; detection uses the (cols-1) x (rows-1)
        inner corners. Use one even and one odd count, or its pose is ambiguous by 180 deg.
    charuco: ``cols`` x ``rows`` squares with ArUco markers of ``marker`` m (``aruco_dict``).
    """

    kind: str = "chessboard"
    cols: int = 9
    rows: int = 6
    square: float = 0.03
    marker: float = 0.022
    aruco_dict: str = "DICT_4X4_250"

    def __post_init__(self) -> None:
        assert self.kind in ("chessboard", "charuco"), self.kind
        if self.kind == "chessboard" and (self.cols % 2) == (self.rows % 2):
            print(
                f"WARNING: a {self.cols}x{self.rows}-square chessboard is symmetric, its pose can "
                "flip by 180 deg between views. Prefer one even and one odd square count."
            )


class BoardDetector:
    def __init__(self, spec: BoardSpec) -> None:
        self.spec = spec
        if spec.kind == "chessboard":
            nx, ny = spec.cols - 1, spec.rows - 1
            grid = np.zeros((nx * ny, 3), np.float32)
            grid[:, :2] = np.mgrid[0:nx, 0:ny].T.reshape(-1, 2) * spec.square
            self._obj = grid
            self._pattern = (nx, ny)
        else:
            dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec.aruco_dict))
            self._board = cv2.aruco.CharucoBoard((spec.cols, spec.rows), spec.square, spec.marker, dictionary)
            self._charuco = cv2.aruco.CharucoDetector(self._board)

    def detect(
        self, img_bgr: np.ndarray, K: np.ndarray, dist: np.ndarray
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """Returns (cam_T_board or None, detected 2D corners or None, mean reprojection error px)."""
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        if self.spec.kind == "chessboard":
            ok, corners = cv2.findChessboardCornersSB(
                gray, self._pattern, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY
            )
            if not ok:
                return None, None, np.inf
            img_pts = corners.reshape(-1, 2).astype(np.float64)
            obj_pts = self._obj.astype(np.float64)
        else:
            ch_corners, ch_ids, _, _ = self._charuco.detectBoard(gray)
            if ch_ids is None or len(ch_ids) < 6:
                return None, None, np.inf
            img_pts = ch_corners.reshape(-1, 2).astype(np.float64)
            obj_pts = self._board.getChessboardCorners()[ch_ids.flatten()].astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None, None, np.inf
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        err = float(np.linalg.norm(proj.reshape(-1, 2) - img_pts, axis=1).mean())
        return rt_to_T(cv2.Rodrigues(rvec)[0], tvec.ravel()), img_pts, err

    def draw(self, img: np.ndarray, corners: Optional[np.ndarray], cam_T_board: Optional[np.ndarray],
             K: np.ndarray, dist: np.ndarray) -> None:
        if corners is None:
            return
        for p in corners.astype(int):
            cv2.circle(img, (int(p[0]), int(p[1])), 3, (0, 255, 0), -1)
        if cam_T_board is not None:
            rvec = cv2.Rodrigues(cam_T_board[:3, :3])[0]
            cv2.drawFrameAxes(img, K, dist, rvec, cam_T_board[:3, 3], self.spec.square * 3)


# ------------------------------------------------------------------------ helpers
def opencv_intrinsics_from_rs(intr) -> Tuple[np.ndarray, np.ndarray, float]:  # noqa: ANN001
    """K and OpenCV (forward) distortion [k1, k2, p1, p2, k3] for a pyrealsense2 intrinsics object.

    librealsense reports some streams (e.g. the D405 color) with the *inverse* Brown-Conrady model,
    whose coefficients map distorted -> undistorted pixels. OpenCV expects the forward model, so
    passing those coefficients straight to OpenCV distorts in the wrong direction (several px in
    the image periphery, which PnP absorbs as a tilt of a few degrees). This samples the exact
    librealsense deprojection over the image and least-squares fits the forward coefficients.
    Returns (K, dist, max fit error in px).
    """
    import pyrealsense2 as rs

    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1]], dtype=np.float64)
    coeffs = np.array(intr.coeffs, dtype=np.float64)
    if intr.model == rs.distortion.none or not np.any(coeffs):
        return K, np.zeros(5), 0.0
    if intr.model == rs.distortion.brown_conrady:
        return K, coeffs[:5], 0.0
    us, vs = np.meshgrid(np.linspace(0, intr.width - 1, 33), np.linspace(0, intr.height - 1, 25))
    xd = (us.ravel() - intr.ppx) / intr.fx
    yd = (vs.ravel() - intr.ppy) / intr.fy
    und = np.array([rs.rs2_deproject_pixel_to_point(intr, [float(u), float(v)], 1.0)[:2]
                    for u, v in zip(us.ravel(), vs.ravel())])
    xu, yu = und[:, 0], und[:, 1]
    r2 = xu**2 + yu**2
    # Forward model: xd = xu (1 + k1 r2 + k2 r4 + k3 r6) + 2 p1 xu yu + p2 (r2 + 2 xu^2), same for y.
    A = np.concatenate([
        np.stack([xu * r2, xu * r2**2, 2 * xu * yu, r2 + 2 * xu**2, xu * r2**3], 1),
        np.stack([yu * r2, yu * r2**2, r2 + 2 * yu**2, 2 * xu * yu, yu * r2**3], 1),
    ])
    b = np.concatenate([xd - xu, yd - yu])
    dist, *_ = np.linalg.lstsq(A, b, rcond=None)
    err = np.abs(A @ dist - b).reshape(2, -1)
    max_px = float(np.max(np.hypot(err[0] * intr.fx, err[1] * intr.fy)))
    return K, dist, max_px


def rt_to_T(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t).ravel()
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def average_T(Ts: List[np.ndarray]) -> np.ndarray:
    """Chordal mean of rotations (SVD projection) and mean translation."""
    Rs = np.stack([T[:3, :3] for T in Ts])
    U, _, Vt = np.linalg.svd(Rs.mean(0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return rt_to_T(R, np.mean([T[:3, 3] for T in Ts], axis=0))


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1.0, 1.0))))


def solve_robot_world_hand_eye(
    cam_T_world: List[np.ndarray], base_T_ee: List[np.ndarray]
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Eye-in-hand with a fixed board: solve world_T_base and ee_T_cam.

    Model: cam_T_world @ world_T_base = cam_T_ee @ ee_T_base for every sample.
    Returns (world_T_base, ee_T_cam, residual stats of the board pose predicted through the robot).
    """
    assert len(cam_T_world) == len(base_T_ee) >= 3
    R_w2c = [T[:3, :3] for T in cam_T_world]
    t_w2c = [T[:3, 3].reshape(3, 1) for T in cam_T_world]
    ee_T_base = [inv_T(T) for T in base_T_ee]
    R_b2g = [T[:3, :3] for T in ee_T_base]
    t_b2g = [T[:3, 3].reshape(3, 1) for T in ee_T_base]
    R_b2w, t_b2w, R_g2c, t_g2c = cv2.calibrateRobotWorldHandEye(
        R_w2c, t_w2c, R_b2g, t_b2g, method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH
    )
    # Checked against synthetic data (tests/real_world/test_yam_geometry.py): OpenCV's
    # "base2world" output is world_T_base, its "gripper2cam" output is cam_T_ee.
    world_T_base = rt_to_T(R_b2w, t_b2w)
    ee_T_cam = inv_T(rt_to_T(R_g2c, t_g2c))
    t_err, r_err = [], []
    for cTw, bTe in zip(cam_T_world, base_T_ee):
        pred = inv_T(world_T_base @ bTe @ ee_T_cam)  # predicted cam_T_world
        t_err.append(np.linalg.norm(pred[:3, 3] - cTw[:3, 3]))
        r_err.append(rot_angle_deg(pred[:3, :3].T @ cTw[:3, :3]))
    stats = {
        "trans_err_mean_mm": 1000 * float(np.mean(t_err)),
        "trans_err_max_mm": 1000 * float(np.max(t_err)),
        "rot_err_mean_deg": float(np.mean(r_err)),
        "rot_err_max_deg": float(np.max(r_err)),
    }
    return world_T_base, ee_T_cam, stats


# ------------------------------------------------------------------ calibration io
def calib_path(calib_dir: str) -> str:
    return os.path.join(calib_dir, CALIB_FILENAME)


def load_calibration(calib_dir: str) -> Optional[dict]:
    path = calib_path(calib_dir)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        raw = json.load(f)
    out = dict(raw)
    for key in ("world_T_base", "ee_T_cam", "world_T_cam"):
        out[key] = {k: np.asarray(v) for k, v in raw.get(key, {}).items()}
    return out


def update_calibration(calib_dir: str, board: BoardSpec, **entries: Dict[str, np.ndarray]) -> str:
    """Merge entries (e.g. world_T_base={"right": T}) into the calibration file and save it.

    Each update records the board and time; entries from different board placements must not be
    mixed, so the file keeps the board spec and refuses a different one.
    """
    os.makedirs(calib_dir, exist_ok=True)
    path = calib_path(calib_dir)
    data: dict = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        if data.get("board") not in (None, asdict(board)):
            raise ValueError(f"{path} was made with board {data['board']}, not {asdict(board)}")
    data["board"] = asdict(board)
    for key, d in entries.items():
        if key == "stats":
            data.setdefault("stats", {}).update(d)
            continue
        data.setdefault(key, {})
        for name, T in d.items():
            data[key][name] = np.asarray(T).tolist()
    data.setdefault("history", []).append(
        {"time": datetime.datetime.now().isoformat(timespec="seconds"), "updated": sorted(entries)}
    )
    with open(path, "w") as f:
        json.dump(data, f, indent=1)
    return path
