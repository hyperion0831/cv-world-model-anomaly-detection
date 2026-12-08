"""Synthetic checks of the YAM calibration math (no hardware needed)."""

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as Rot

from interactive_world_sim.real_world.yam.geometry import (
    BoardDetector,
    BoardSpec,
    inv_T,
    rt_to_T,
    solve_robot_world_hand_eye,
)


def _rand_T(rng: np.random.Generator, scale: float) -> np.ndarray:
    return rt_to_T(Rot.random(random_state=int(rng.integers(1e9))).as_matrix(), rng.normal(size=3) * scale)


def test_robot_world_hand_eye_recovers_both_transforms() -> None:
    rng = np.random.default_rng(0)
    world_T_base = _rand_T(rng, 0.5)
    ee_T_cam = rt_to_T(Rot.from_euler("xyz", [5, -10, 90], degrees=True).as_matrix(), [0.05, 0.0, 0.03])
    cam_T_world, base_T_ee = [], []
    for _ in range(15):
        bTe = _rand_T(rng, 0.3)
        noise = rt_to_T(Rot.from_rotvec(rng.normal(size=3) * 0.002).as_matrix(), rng.normal(size=3) * 5e-4)
        base_T_ee.append(bTe)
        cam_T_world.append(inv_T(world_T_base @ bTe @ ee_T_cam) @ noise)
    W, E, stats = solve_robot_world_hand_eye(cam_T_world, base_T_ee)
    assert np.abs(W - world_T_base).max() < 5e-3
    assert np.abs(E - ee_T_cam).max() < 5e-3
    assert stats["trans_err_mean_mm"] < 3.0


def _render_view(spec: BoardSpec, cam_T_board: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Render a flat chessboard seen from cam_T_board (board frame at the first inner corner)."""
    px = 40  # pixels per square in the board texture
    tex = np.full(((spec.rows + 2) * px, (spec.cols + 2) * px), 255, np.uint8)
    for r in range(spec.rows):
        for c in range(spec.cols):
            if (r + c) % 2 == 0:
                tex[(r + 1) * px:(r + 2) * px, (c + 1) * px:(c + 2) * px] = 0
    s = spec.square / px
    tex_from_board = np.array([[1 / s, 0, 2 * px], [0, 1 / s, 2 * px], [0, 0, 1]])
    H = K @ np.column_stack([cam_T_board[:3, 0], cam_T_board[:3, 1], cam_T_board[:3, 3]])
    view = cv2.warpPerspective(tex, H @ np.linalg.inv(tex_from_board), (640, 480), borderValue=200)
    return cv2.cvtColor(view, cv2.COLOR_GRAY2BGR)


def test_chessboard_frame_is_consistent_across_views() -> None:
    # Which corner the detector calls the origin is its own convention; what calibration needs
    # is that it picks the same one in every view, i.e. relative camera motion is recovered.
    spec = BoardSpec(kind="chessboard", cols=9, rows=6, square=0.03)
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    dist = np.zeros(5)
    det = BoardDetector(spec)
    poses = [
        rt_to_T(Rot.from_euler("xyz", e, degrees=True).as_matrix(), t)
        for e, t in [([170, 10, 5], [-0.1, -0.06, 0.5]), ([190, -15, -20], [-0.12, 0.0, 0.55]),
                     ([180, 20, 60], [0.0, -0.1, 0.55])]
    ]
    found = []
    for cTb in poses:
        T, _, err = det.detect(_render_view(spec, cTb, K), K, dist)
        assert T is not None and err < 1.0
        found.append(T)
    for i in range(1, len(poses)):
        rel_true = poses[0] @ inv_T(poses[i])
        rel_found = found[0] @ inv_T(found[i])
        assert np.abs(rel_true - rel_found).max() < 0.01
