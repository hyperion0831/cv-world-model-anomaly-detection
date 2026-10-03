"""Observed contour-corner baseline, independent of the fitted T template.

Douglas-Peucker polygon simplification uses a fixed fraction of the observed
contour perimeter. It may produce any number of vertices: no eight-point shape,
missing corner, or semantic point correspondence is imposed. Eight vertices and
two concave turns are only a polygon-count pattern, not a T recognition result
or proof that the object is undistorted or fully visible.
"""
from __future__ import annotations

import cv2
import numpy as np


def detect_contour_corners(mask, epsilon_fraction=0.01) -> dict:
    """Simplify the largest external contour and report actual image corners.

    Returned ``vertices`` are contour pixel-center xy coordinates, in contour
    order, shape (N,2). They differ from continuous template boundary vertices.
    Concavity uses the signed turn relative to polygon winding. A fixed epsilon
    of 0.01 means one percent of this observed contour's perimeter, not a learned
    or calibrated accuracy threshold. Smaller disconnected contours and holes
    are reported; neither is filled to manufacture a complete T.
    """
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size or not np.isfinite(mask).all():
        raise ValueError("Expected a finite, nonempty H-by-W mask")
    epsilon_fraction = float(epsilon_fraction)
    if not np.isfinite(epsilon_fraction) or not 0 < epsilon_fraction < 1:
        raise ValueError("epsilon_fraction must lie strictly between zero and one")
    mask = mask.astype(bool).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    flags = []
    if not contours:
        return {"vertices": np.empty((0, 2), dtype=float), "corner_count": 0,
                "convex_count": 0, "concave_count": 0, "collinear_count": 0,
                "has_8_vertices_2_concave": False, "epsilon_fraction": epsilon_fraction,
                "epsilon_px": 0., "contour_perimeter_px": 0., "polygon_area_px2": 0.,
                "external_contour_count": 0, "hole_count": 0,
                "turning_angles_deg": [], "right_angle_deviation_mean_deg": None,
                "review_flags": ["empty_observed_mask"]}
    hierarchy = hierarchy[0]
    external = [index for index in range(len(contours)) if hierarchy[index, 3] == -1]
    best = max(external, key=lambda index: abs(cv2.contourArea(contours[index])))
    contour = contours[best]
    hole_count = int(sum(parent == best for parent in hierarchy[:, 3]))
    perimeter = float(cv2.arcLength(contour, True))
    epsilon = epsilon_fraction * perimeter
    vertices = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2).astype(float)
    n = len(vertices)
    area = .5 * np.sum(vertices[:, 0] * np.roll(vertices[:, 1], -1)
                       - vertices[:, 1] * np.roll(vertices[:, 0], -1))
    incoming, outgoing = vertices - np.roll(vertices, 1, axis=0), np.roll(vertices, -1, axis=0) - vertices
    cross = incoming[:, 0] * outgoing[:, 1] - incoming[:, 1] * outgoing[:, 0]
    dot = np.sum(incoming * outgoing, axis=1)
    turns = np.rad2deg(np.arctan2(cross, dot))
    winding = np.sign(area)
    signed = cross * winding
    convex, concave = int(np.count_nonzero(signed > 1e-9)), int(np.count_nonzero(signed < -1e-9))
    collinear = int(n - convex - concave)
    if len(external) > 1:
        flags.append("multiple_external_contours")
    if hole_count:
        flags.append("interior_holes_present")
    if n < 3 or abs(area) < 1e-9:
        flags.append("degenerate_contour")
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        flags.append("mask_touches_image_border")
    return {"vertices": vertices, "corner_count": int(n), "convex_count": convex,
            "concave_count": concave, "collinear_count": collinear,
            "has_8_vertices_2_concave": bool(n == 8 and concave == 2 and convex == 6),
            "epsilon_fraction": epsilon_fraction, "epsilon_px": float(epsilon),
            "contour_perimeter_px": perimeter, "polygon_area_px2": float(abs(area)),
            "external_contour_count": len(external), "hole_count": hole_count,
            "turning_angles_deg": turns.tolist(),
            "right_angle_deviation_mean_deg": float(np.mean(np.abs(np.abs(turns) - 90))) if n >= 3 else None,
            "review_flags": flags}
