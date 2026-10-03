"""Fixed-size T template calibration and 2-D rigid fitting.

Coordinates are image pixels: x right, y down, pixel centers at integer x/y.
At angle zero the T is upright, with its horizontal bar at the top. ``cx, cy``
locate the center of the template's *unrotated bounding box*, not its area
centroid. Positive angles rotate clockwise in the image. Widths/heights refer
to continuous boundary coordinates; masks sample these shapes at pixel centers.

``calibrate_template`` estimates size once from a clean, complete reference
mask. ``fit_pose`` never changes these dimensions: it fits translation and
rotation only. Its IoU measures image-mask agreement, not physical validity.
Occlusion, segmentation errors, and perspective changes can lower this score.
"""
from dataclasses import dataclass
from typing import Mapping

import cv2
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


@dataclass(frozen=True)
class TTemplate:
    width: float
    height: float
    bar_height: float
    stem_width: float

    def __post_init__(self):
        values = np.asarray([self.width, self.height, self.bar_height, self.stem_width])
        if not np.isfinite(values).all() or np.any(values <= 0):
            raise ValueError("Template dimensions must be finite and positive")
        if self.bar_height >= self.height or self.stem_width >= self.width:
            raise ValueError("T requires bar_height < height and stem_width < width")

    @property
    def area(self):
        return float(self.width * self.bar_height + self.stem_width * (self.height - self.bar_height))

    @property
    def centroid_y_offset(self):
        bar_area = self.width * self.bar_height
        stem_area = self.stem_width * (self.height - self.bar_height)
        return float((bar_area * (-self.height / 2 + self.bar_height / 2)
                      + stem_area * self.bar_height / 2) / self.area)


def _pose(cx, cy, angle):
    return {"cx": float(cx), "cy": float(cy), "angle_deg": float((angle + 180) % 360 - 180)}


def _values(pose):
    values = np.asarray([pose["cx"], pose["cy"], pose["angle_deg"]], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Pose values must be finite")
    return values


def _mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not mask.size:
        raise ValueError("Expected a nonempty H-by-W mask")
    mask = mask.astype(bool)
    if np.count_nonzero(mask) < 8:
        raise ValueError("At least eight foreground pixels are required")
    return mask


def polygon_vertices(template: TTemplate, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """Return eight boundary vertices in perimeter order, shape (8, 2), xy.

    Indices 3 and 6 are the two concave corners. All other corners are convex.
    Vertices are floating-point boundary coordinates, not detected image points.
    """
    w, h, b, s = template.width, template.height, template.bar_height, template.stem_width
    points = np.array([[-w / 2, -h / 2], [w / 2, -h / 2],
                       [w / 2, -h / 2 + b], [s / 2, -h / 2 + b],
                       [s / 2, h / 2], [-s / 2, h / 2],
                       [-s / 2, -h / 2 + b], [-w / 2, -h / 2 + b]])
    angle = np.deg2rad(angle_deg)
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    return points @ rotation.T + np.array([cx, cy])


def _local_grid(pose, grid):
    cx, cy, angle = _values(pose)
    xx, yy = grid
    cosine, sine = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
    dx, dy = xx - cx, yy - cy
    return cosine * dx + sine * dy, -sine * dx + cosine * dy


def _raster(template, pose, grid):
    x, y = _local_grid(pose, grid)
    w, h, b, s = template.width, template.height, template.bar_height, template.stem_width
    top = (x >= -w / 2) & (x < w / 2) & (y >= -h / 2) & (y < -h / 2 + b)
    stem = (x >= -s / 2) & (x < s / 2) & (y >= -h / 2 + b) & (y < h / 2)
    return top | stem


def rasterize(template: TTemplate, pose: Mapping, shape) -> np.ndarray:
    """Sample the rigid template into an H-by-W boolean mask, clipping at edges."""
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("shape must contain positive height and width")
    yy, xx = np.indices(shape, dtype=float)
    return _raster(template, pose, (xx, yy))


def _soft_raster(template, pose, grid):
    x, y = _local_grid(pose, grid)
    w, h, b, s = template.width, template.height, template.bar_height, template.stem_width
    top_distance = np.maximum(np.abs(x) - w / 2, np.abs(y + h / 2 - b / 2) - b / 2)
    stem_distance = np.maximum(np.abs(x) - s / 2, np.abs(y - b / 2) - (h - b) / 2)
    return expit(-np.minimum(top_distance, stem_distance) / 0.35)


def _iou(observed, predicted):
    union = np.count_nonzero(observed | predicted)
    return float(np.count_nonzero(observed & predicted) / union) if union else 0.0


def _loss(observed, soft):
    intersection = np.sum(soft[observed])
    return float(1 - intersection / (observed.sum() + soft.sum() - intersection + 1e-12))


def _result(mask, template, pose, grid):
    pose = _pose(*_values(pose))
    fitted = _raster(template, pose, grid)
    return {**pose, "iou": _iou(mask, fitted), "mask": fitted,
            "vertices": polygon_vertices(template, pose["cx"], pose["cy"], pose["angle_deg"])}


def _refine_pose(mask, template, initial_pose, grid):
    initial = _values(initial_pose)
    radius = max(4., min(template.width, template.height) * .3)
    bounds = [(initial[0] - radius, initial[0] + radius),
              (initial[1] - radius, initial[1] + radius),
              (initial[2] - 14., initial[2] + 14.)]
    optimum = minimize(lambda values: _loss(mask, _soft_raster(template, _pose(*values), grid)),
                       initial, method="Powell", bounds=bounds,
                       options={"maxiter": 35, "xtol": .025, "ftol": 1e-6})
    best = _result(mask, template, initial_pose, grid)
    candidate = _result(mask, template, _pose(*optimum.x), grid)
    if candidate["iou"] > best["iou"]:
        best = candidate
    # The smooth objective initializes this small discrete coordinate search.
    # It scores actual pixel masks, avoiding subpixel optimizer plateau issues.
    for translation_step, angle_step in ((.4, 1.), (.15, .3)):
        for _ in range(3):
            improved = False
            for axis, step in (("cx", translation_step), ("cy", translation_step), ("angle_deg", angle_step)):
                for sign in (-1, 1):
                    pose = {key: best[key] for key in ("cx", "cy", "angle_deg")}
                    pose[axis] += sign * step
                    candidate = _result(mask, template, pose, grid)
                    if candidate["iou"] > best["iou"] + 1e-12:
                        best, improved = candidate, True
            if not improved:
                break
    return best


def fit_pose(mask, template: TTemplate, initial_pose=None) -> dict:
    """Fit only cx, cy, angle_deg for an already calibrated template.

    Searches all angles at 5-degree spacing using the analytical template area
    centroid to initialize translations; refines the best separated candidates.
    ``initial_pose`` adds a temporal candidate without restricting global search.
    Returned scalar fields are JSON compatible; ``mask`` and ``vertices`` are
    NumPy arrays. No dimensions or scale are fitted here.
    """
    mask = _mask(mask)
    yy, xx = np.indices(mask.shape, dtype=float)
    grid = (xx, yy)
    centroid = np.array([xx[mask].mean(), yy[mask].mean()])
    candidates = []
    for angle in np.arange(-180., 180., 5.):
        radians = np.deg2rad(angle)
        offset = template.centroid_y_offset * np.array([-np.sin(radians), np.cos(radians)])
        pose = _pose(*(centroid - offset), angle)
        candidates.append(_result(mask, template, pose, grid))
    candidates.sort(key=lambda item: item["iou"], reverse=True)
    starts = []
    for candidate in candidates:
        if all(abs((candidate["angle_deg"] - p["angle_deg"] + 180) % 360 - 180) >= 20 for p in starts):
            starts.append(candidate)
        if len(starts) == 3:
            break
    if initial_pose is not None:
        _values(initial_pose)
        starts.append(initial_pose)
    results = [_refine_pose(mask, template, pose, grid) for pose in starts]
    return max(results, key=lambda item: item["iou"])


def _calibration_candidates(mask, grid):
    xx, yy = grid
    points = np.column_stack([xx[mask], yy[mask]])
    centroid = points.mean(axis=0)
    candidates = []
    for angle in np.arange(-180., 180., 5.):
        radians = np.deg2rad(angle)
        rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
        local = (points - centroid) @ rotation
        # Projected pixel squares extend beyond their centers.
        padding = .5 * (abs(np.cos(radians)) + abs(np.sin(radians)))
        low, high = local.min(axis=0) - padding, local.max(axis=0) + padding
        width, height = high - low
        if width < 4 or height < 4:
            continue
        nrows = max(4, int(round(height)))
        counts, edges = np.histogram(local[:, 1], bins=nrows, range=(low[1], high[1]))
        row_height = height / nrows
        profile = counts / row_height
        smooth = cv2.GaussianBlur(profile.astype(np.float64).reshape(-1, 1), (1, 3), 0).ravel()
        splits = []
        for split in range(max(1, int(.1 * nrows)), max(2, int(.7 * nrows))):
            stem_width = float(np.median(smooth[split:]))
            stem_width = float(np.clip(stem_width, width * .08, width * .92))
            error = np.sum((smooth[:split] - width) ** 2) + np.sum((smooth[split:] - stem_width) ** 2)
            splits.append((error, split * row_height, stem_width))
        _, bar_height, stem_width = min(splits)
        template = TTemplate(float(width), float(height), float(bar_height), float(stem_width))
        center = centroid + rotation @ ((low + high) / 2)
        pose = _pose(*center, angle)
        candidates.append((_iou(mask, _raster(template, pose, grid)), template, pose))
    return sorted(candidates, key=lambda item: item[0], reverse=True)


def calibrate_template(mask):
    """Estimate one template and its pose from a clean, fully visible T mask.

    Returns ``(TTemplate, pose_dict)``. Only this calibration function estimates
    dimensions. Freeze its template for the entire sequence so changes of shape
    remain measurable. Poor or occluded references require manual review.
    """
    mask = _mask(mask)
    yy, xx = np.indices(mask.shape, dtype=float)
    grid = (xx, yy)
    candidates = _calibration_candidates(mask, grid)
    if not candidates:
        raise ValueError("Reference mask is too small to calibrate")
    best = None
    for _, template, pose in candidates[:4]:
        initial = np.array([pose["cx"], pose["cy"], pose["angle_deg"], template.width,
                            template.height, template.bar_height / template.height,
                            template.stem_width / template.width])
        bounds = [(initial[0] - 5, initial[0] + 5), (initial[1] - 5, initial[1] + 5),
                  (initial[2] - 12, initial[2] + 12),
                  (max(3., initial[3] * .75), initial[3] * 1.25),
                  (max(3., initial[4] * .75), initial[4] * 1.25), (.07, .8), (.07, .93)]

        def unpack(values):
            cx, cy, angle, width, height, bar_fraction, stem_fraction = values
            return TTemplate(float(width), float(height), float(height * bar_fraction),
                             float(width * stem_fraction)), _pose(cx, cy, angle)

        def objective(values):
            candidate_template, candidate_pose = unpack(values)
            return _loss(mask, _soft_raster(candidate_template, candidate_pose, grid))

        optimum = minimize(objective, initial, method="Powell", bounds=bounds,
                           options={"maxiter": 45, "xtol": .015, "ftol": 1e-6})
        for values in (initial, optimum.x):
            candidate_template, candidate_pose = unpack(values)
            result = _refine_pose(mask, candidate_template, candidate_pose, grid)
            if best is None or result["iou"] > best[1]["iou"]:
                best = candidate_template, result
    return best
