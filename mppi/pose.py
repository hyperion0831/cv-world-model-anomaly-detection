"""Pink T-block pose from a 128x128 RGB frame: HSV mask -> largest contour -> trimmed ICP against the T outline.

The pipeline (constants, _rotate_points ... _estimate_current_pose, normalize_angle_deg) is vendored from the
ALOHA world-model evaluation code, aloha/world_model/eval/analyze.py (ALOHA Contributors, Yixuan Wang et al.,
MIT licence), unchanged except where marked "# CHANGED". Below it: label / reward / draw_T, thin wrappers.
numpy, cv2 and scipy only (no torch): pool workers are spawned and re-import this module, so it stays small.

    python mppi/pose.py EPISODE.hdf5 FRAME [OUT.png]     # print the pose of one real frame; OUT.png = overlay
"""

from __future__ import annotations

import multiprocessing
from typing import NamedTuple

import cv2
import numpy as np
from scipy.spatial import cKDTree

RES = 128
DIAG = float(np.sqrt(RES ** 2 + RES ** 2))      # image diagonal in px (181.02): normalises the position error
FAIL_REWARD = -10.0                              # reward where no T is found

# -----------------------------------------------------------------------------
# Vendored constants and CV routines
# -----------------------------------------------------------------------------

# T-block shape for pose estimation (8 points, symmetric T with 90-degree
# corners). Defined at 512-px canvas scale.
T_BLOCK_SHAPE = np.array(
    [
        (0, 0),      # bar top-left
        (128, 0),    # bar top-right
        (128, 34),   # bar bottom-right
        (81, 34),    # junction right
        (81, 128),   # stem bottom-right
        (47, 128),   # stem bottom-left
        (47, 34),    # junction left
        (0, 34),     # bar bottom-left
    ],
    dtype=np.float32,
)

# HSV range of the pink T under the top-down ALOHA lighting (the "REAL" preset).
HSV_LO = np.array([160, 50, 100], dtype=np.uint8)
HSV_HI = np.array([179, 200, 244], dtype=np.uint8)


def _rotate_points(points: np.ndarray, angle_deg: float) -> np.ndarray:
    angle_rad = np.radians(angle_deg)
    R = np.array(
        [[np.cos(angle_rad), -np.sin(angle_rad)], [np.sin(angle_rad), np.cos(angle_rad)]]
    )
    return (R @ points.T).T


def _sample_contour(contour: np.ndarray, num_points: int) -> np.ndarray:
    indices = np.linspace(0, len(contour) - 1, num_points, dtype=int)
    return contour[indices]


def _get_template_contour(template_shape: np.ndarray, scale: float) -> np.ndarray:
    """Template contour centred at origin at the requested scale."""
    template_mask = np.zeros((600, 600), dtype=np.uint8)
    pts = template_shape.copy() * scale + [200, 200]
    cv2.fillPoly(template_mask, [pts.astype(np.int32)], (255,))
    tmpl_cont, _ = cv2.findContours(template_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not tmpl_cont:
        return np.array([])
    template_contour = tmpl_cont[0].reshape(-1, 2).astype(np.float32)
    template_contour = _sample_contour(template_contour, 200)
    return template_contour - template_contour.mean(axis=0)


def _trimmed_icp(
    source: np.ndarray,
    target: np.ndarray,
    target_tree: cKDTree,
    trim_ratio: float = 0.5,
    max_iterations: int = 100,
    tolerance: float = 1e-6,
) -> tuple[np.ndarray, float, np.ndarray]:
    src = source.copy()
    T_total = np.eye(3)
    n_keep = int(len(src) * trim_ratio)
    prev_error = float("inf")

    for _ in range(max_iterations):
        min_distances, indices = target_tree.query(src)
        keep_idx = np.argsort(min_distances)[:n_keep]
        src_trimmed = src[keep_idx]
        matched_target = target[indices[keep_idx]]

        src_c = src_trimmed.mean(axis=0)
        tgt_c = matched_target.mean(axis=0)

        H = (src_trimmed - src_c).T @ (matched_target - tgt_c)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T

        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T

        t = tgt_c - R @ src_c
        src = (R @ src.T).T + t

        T = np.eye(3)
        T[:2, :2] = R
        T[:2, 2] = t
        T_total = T @ T_total

        error = min_distances[keep_idx].mean()
        if abs(prev_error - error) < tolerance:
            break
        prev_error = error

    return T_total, error, src


def _estimate_current_pose(
    frame_bgr: np.ndarray,
    template_contour: np.ndarray,
    hsv_lower: np.ndarray,
    hsv_upper: np.ndarray,
    # CHANGED: the raw_mask_out / post_morph_out debug hooks are dropped.
) -> tuple[np.ndarray | None, float | None, float | None, int, float]:
    """Returns (center_xy, angle_deg, icp_residual, contour_count, largest_area)."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    raw_mask = cv2.inRange(hsv, hsv_lower, hsv_upper)

    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_CLOSE, kernel)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, kernel)

    if len(template_contour) == 0:
        return None, None, None, 0, 0.0

    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour_count = len(contours)
    if not contours:
        return None, None, None, 0, 0.0

    largest = max(contours, key=cv2.contourArea)
    largest_area = float(cv2.contourArea(largest))
    if largest_area < 100:
        return None, None, None, contour_count, largest_area

    mask_contour = largest.reshape(-1, 2).astype(np.float32)
    mask_contour = _sample_contour(mask_contour, 200)
    mask_centroid = mask_contour.mean(axis=0)
    mask_tree = cKDTree(mask_contour)

    best_error = float("inf")
    best_final_contour: np.ndarray | None = None
    best_angle = 0.0

    for init_angle in range(0, 360, 30):
        rotated_tmpl = _rotate_points(template_contour, init_angle)
        init_tmpl = rotated_tmpl + mask_centroid
        T, error, final_contour = _trimmed_icp(
            init_tmpl, mask_contour, mask_tree, trim_ratio=0.5
        )
        if error < best_error:
            best_error = error
            best_final_contour = final_contour
            R = T[:2, :2]
            best_angle = init_angle + np.degrees(np.arctan2(R[1, 0], R[0, 0]))

    if best_final_contour is None:
        return None, None, None, contour_count, largest_area

    aligned_center = best_final_contour.mean(axis=0)
    return aligned_center, best_angle, best_error, contour_count, largest_area


def normalize_angle_deg(theta_deg: float) -> float:
    """Normalise a raw ICP angle output into (-180, 180]."""
    wrapped = (theta_deg + 180.0) % 360.0 - 180.0
    # `(-180 % 360) - 180 == -180`, but we want the half-open (-180, 180].
    return wrapped if wrapped > -180.0 else 180.0


# -----------------------------------------------------------------------------
# Wrappers
# -----------------------------------------------------------------------------

class Pose(NamedTuple):
    ok: bool
    cx: float       # px in the 128-px image
    cy: float
    theta: float    # degrees, (-180, 180]
    sin: float
    cos: float


_TEMPLATE = None


def _template() -> np.ndarray:
    global _TEMPLATE
    if _TEMPLATE is None:
        _TEMPLATE = _get_template_contour(T_BLOCK_SHAPE, RES / 512.0)
    return _TEMPLATE


def crop_resize(raw: np.ndarray) -> np.ndarray:
    """Raw camera frame (H, W, 3) uint8 -> centre square crop resized to 128x128 (the training preprocessing)."""
    h, w = raw.shape[:2]
    s = min(h, w)
    cropped = raw[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
    return cv2.resize(cropped, (RES, RES), interpolation=cv2.INTER_AREA)


def label(rgb: np.ndarray) -> Pose:
    """(128, 128, 3) uint8 RGB frame -> Pose; ok=False and NaNs when no T is found."""
    if rgb.shape != (RES, RES, 3) or rgb.dtype != np.uint8:
        raise ValueError(f"expected a ({RES}, {RES}, 3) uint8 RGB frame, got {rgb.shape} {rgb.dtype}")
    center, angle, *_ = _estimate_current_pose(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), _template(), HSV_LO, HSV_HI)
    if center is None:
        return Pose(False, *[float("nan")] * 5)
    theta = normalize_angle_deg(float(angle))
    rad = np.deg2rad(theta)
    return Pose(True, float(center[0]), float(center[1]), theta, float(np.sin(rad)), float(np.cos(rad)))


def make_pool(n: int):
    """Spawn pool for label_batch (spawn, not fork: the parent holds CUDA state). ~5-10x faster than sequential."""
    return multiprocessing.get_context("spawn").Pool(n)


def label_batch(frames, pool=None) -> list[Pose]:
    frames = list(frames)
    return pool.map(label, frames) if pool is not None else [label(f) for f in frames]


def reward(poses, goal) -> np.ndarray:
    """-|pos - goal| / image diagonal - (1 - cos(dtheta)) per pose; FAIL_REWARD where the T was not found.
    goal = (cx, cy, theta_deg). Same objective as PushTWMEnv.compute_reward (box criterion: 4 px and 6 deg)."""
    gx, gy, gt = goal
    gs, gc = float(np.sin(np.deg2rad(gt))), float(np.cos(np.deg2rad(gt)))
    ok = np.array([p.ok for p in poses])
    cx, cy, sn, cs = (np.nan_to_num(np.array([getattr(p, k) for p in poses], dtype=np.float32), nan=g)
                      for k, g in (("cx", gx), ("cy", gy), ("sin", gs), ("cos", gc)))
    pos = -np.sqrt((cx - gx) ** 2 + (cy - gy) ** 2) / DIAG
    ang = -(1.0 - np.clip(sn * gs + cs * gc, -1.0, 1.0))
    return np.where(ok, pos + ang, FAIL_REWARD).astype(np.float32)


def draw_T(img: np.ndarray, cx: float, cy: float, theta: float, color, scale: int = 1) -> None:
    """Draw the T outline at a pose on an RGB image in place; scale maps 128-px coordinates onto a larger image."""
    pts = (_rotate_points(_template(), theta) + [cx, cy]) * scale
    cv2.polylines(img, [pts.astype(np.int32).reshape(-1, 1, 2)], True, color, max(1, scale // 2))


if __name__ == "__main__":
    import sys

    import h5py

    with h5py.File(sys.argv[1], "r") as f:
        frame = crop_resize(f["obs/images/camera_1_color"][int(sys.argv[2])])
    p = label(frame)
    print(f"cx={p.cx:.1f} cy={p.cy:.1f} theta={p.theta:.1f}" if p.ok else "T not found")
    if len(sys.argv) > 3 and p.ok:
        big = cv2.resize(frame, (4 * RES, 4 * RES), interpolation=cv2.INTER_NEAREST)
        draw_T(big, p.cx, p.cy, p.theta, (0, 255, 0), scale=4)
        cv2.imwrite(sys.argv[3], cv2.cvtColor(big, cv2.COLOR_RGB2BGR))
