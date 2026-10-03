"""Experimental pinhole rectification under an explicit world-XY plane hypothesis.

Stored E maps world coordinates to camera coordinates. The table/T top being
parallel to the calibration-board plane is an assumption, not dataset GT.
Lens distortion coefficients are absent, so no distortion correction is made.
"""
from __future__ import annotations

import cv2
import numpy as np


def project(matrix, points):
    points = np.asarray(points, dtype=float)
    homogeneous = np.column_stack([points, np.ones(len(points))]) @ np.asarray(matrix).T
    if not np.isfinite(homogeneous).all() or np.any(np.abs(homogeneous[:, 2]) < 1e-10):
        raise ValueError("Projection is nonfinite or lies on a projective horizon")
    return homogeneous[:, :2] / homogeneous[:, 2, None]


def validate_camera(intrinsics, extrinsics):
    k, e = np.asarray(intrinsics, dtype=float), np.asarray(extrinsics, dtype=float)
    if k.shape != (3, 3) or e.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(e).all():
        raise ValueError("Expected finite 3x3 intrinsics and 4x4 extrinsics")
    if k[0, 0] <= 0 or k[1, 1] <= 0 or abs(np.linalg.det(k)) < 1e-8:
        raise ValueError("Invalid camera intrinsics")
    if not np.allclose(k[2], [0, 0, 1], atol=1e-8) or not np.allclose(e[3], [0, 0, 0, 1], atol=1e-8):
        raise ValueError("Invalid homogeneous camera rows")
    r = e[:3, :3]
    if not np.allclose(r @ r.T, np.eye(3), atol=2e-5) or not np.isclose(np.linalg.det(r), 1, atol=2e-5):
        raise ValueError("Extrinsic rotation is not proper orthonormal")
    return k, e


def native_intrinsics(k, raw_shape=(480, 640), native_size=128):
    height, width = raw_shape
    side = min(height, width)
    left, top = (width - side) // 2, (height - side) // 2
    scale = native_size / side
    # Pixel-center convention for OpenCV resize:
    # x_native + .5 = scale * (x_raw - crop_left + .5).
    crop_resize = np.array([[scale, 0, scale * (.5 - left) - .5],
                            [0, scale, scale * (.5 - top) - .5], [0, 0, 1.]])
    return crop_resize @ k, crop_resize


def plane_projection(k_native, e_world_to_camera, height=0.0):
    e = np.asarray(e_world_to_camera, dtype=float)
    matrix = k_native @ np.column_stack([e[:3, 0], e[:3, 1], e[:3, 3] + height * e[:3, 2]])
    if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3 or np.linalg.cond(matrix) > 1e10:
        raise ValueError("Plane homography is singular or ill-conditioned")
    return matrix


def jacobian(matrix, point):
    x, y = point
    p = matrix @ np.array([x, y, 1.])
    if abs(p[2]) < 1e-10:
        raise ValueError("Jacobian requested on projective horizon")
    return (matrix[:2, :2] * p[2] - p[:2, None] * matrix[2, :2]) / p[2] ** 2


def build_rectification(k_raw, extrinsics, raw_shape=(480, 640), native_size=128, plane_height=0.0):
    k_raw, e = validate_camera(k_raw, extrinsics)
    kn, crop_resize = native_intrinsics(k_raw, raw_shape, native_size)
    camera_center = np.linalg.inv(e)[:3, 3]
    if abs(camera_center[2] - plane_height) < 1e-6:
        raise ValueError("Assumed plane passes through the camera")
    h_plane = plane_projection(kn, e, plane_height)
    center_pixel = np.array([(native_size - 1) / 2] * 2)
    center_world_xy = project(np.linalg.inv(h_plane), [center_pixel])[0]
    local_j = jacobian(h_plane, center_world_xy)
    u, singular_values, vt = np.linalg.svd(local_j)
    orthogonal = u @ vt  # A reflection is allowed: preserve the input viewing orientation.
    density = float(np.sqrt(abs(np.linalg.det(local_j))))
    linear = density * orthogonal
    plane_to_rectified = np.eye(3)
    plane_to_rectified[:2, :2] = linear
    plane_to_rectified[:2, 2] = center_pixel - linear @ center_world_xy
    forward = plane_to_rectified @ np.linalg.inv(h_plane)
    forward /= forward[2, 2]
    inverse = np.linalg.inv(forward)
    inverse /= inverse[2, 2]
    corners = np.array([[0, 0], [native_size-1, 0], [native_size-1, native_size-1], [0, native_size-1]], dtype=float)
    world_corners = project(np.linalg.inv(h_plane), corners)
    world_xyz = np.column_stack([world_corners, np.full(4, plane_height)])
    depth = (world_xyz @ e[:3, :3].T + e[:3, 3])[:, 2]
    if np.any(depth <= 1e-6):
        raise ValueError("Image-corner rays intersect the assumed plane behind the camera")
    tilt = float(np.degrees(np.arccos(np.clip(-e[2, 2], -1, 1))))
    return {"K_raw": k_raw, "E_world_to_camera": e, "K_native": kn,
            "crop_resize_pixel_center_transform": crop_resize, "world_plane_to_native": h_plane,
            "world_plane_to_rectified": plane_to_rectified, "native_to_rectified": forward,
            "rectified_to_native": inverse, "camera_center_world": camera_center,
            "assumed_plane_height": float(plane_height), "center_world_xy": center_world_xy,
            "native_equivalent_pixels_per_assumed_meter": density,
            "center_jacobian_singular_values": singular_values, "plane_depth_at_native_corners": depth,
            "camera_tilt_from_negative_world_z_degrees": tilt,
            "homography_condition_number": float(np.linalg.cond(h_plane)), "native_size": int(native_size)}


def rectify(rgb, specification):
    n = specification["native_size"]
    result = cv2.warpPerspective(rgb, specification["native_to_rectified"], (n, n),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    valid = cv2.warpPerspective(np.ones(rgb.shape[:2], dtype=np.uint8), specification["native_to_rectified"],
                               (n, n), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT) > 0
    return result, valid


def json_safe(specification):
    return {key: value.tolist() if isinstance(value, np.ndarray) else value for key, value in specification.items()}
