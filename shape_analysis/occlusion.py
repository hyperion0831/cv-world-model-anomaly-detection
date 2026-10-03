"""Color/connection evidence for review of possible image occlusion.

This heuristic adds a dark-region cue to the existing orange-gripper cue. It
does not infer depth or object identity. Shadows and dark background regions
can satisfy it; bright or color-matched occluders can evade it. Negative flags
mean visibility is unverified, never that the complete T was observed. No mask,
shape score, or corner location is changed by this module.
"""
from dataclasses import asdict, dataclass

import cv2
import numpy as np

from .segmentation import contact_flags


@dataclass(frozen=True)
class OcclusionConfig:
    dark_value_max: int = 85
    dark_saturation_max: int = 150
    minimum_component_area: int = 12
    minimum_unexplained_overlap: int = 3
    minimum_nearby_outside_pixels: int = 8
    outside_band_radius: int = 4


def occlusion_evidence(rgb, observed_mask, fitted_mask, config=OcclusionConfig(), *, include_masks=False):
    """Return descriptive support for orange and dark possible occluders.

    A dark connected component qualifies only if it overlaps unexplained fitted
    T pixels (fitted & ~observed) and also extends outside the fitted T within a
    nearby band. The extension check suppresses isolated dark marks wholly
    inside the T, but cannot distinguish an overlapping robot from a shadow or
    background. Thresholds are development heuristics, not probabilities.
    """
    rgb = np.asarray(rgb)
    observed, fitted = np.asarray(observed_mask), np.asarray(fitted_mask)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB uint8 image")
    if observed.shape != rgb.shape[:2] or fitted.shape != observed.shape:
        raise ValueError("Image and masks must have matching spatial dimensions")
    if not 0 <= config.dark_value_max <= 255 or not 0 <= config.dark_saturation_max <= 255:
        raise ValueError("HSV limits must lie in [0, 255]")
    if min(config.minimum_component_area, config.minimum_unexplained_overlap,
           config.minimum_nearby_outside_pixels, config.outside_band_radius) < 1:
        raise ValueError("Component/band support parameters must be positive")
    observed, fitted = observed.astype(bool), fitted.astype(bool)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    dark = (hsv[:, :, 2] <= config.dark_value_max) & (hsv[:, :, 1] <= config.dark_saturation_max) & ~observed
    unexplained = fitted & ~observed
    radius = config.outside_band_radius
    near = cv2.dilate(fitted.astype(np.uint8), np.ones((radius * 2 + 1, radius * 2 + 1), np.uint8)).astype(bool)
    outside_near = near & ~fitted
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
    support = np.zeros(observed.shape, bool)
    components = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < config.minimum_component_area:
            continue
        component = labels == label
        overlap = int((component & unexplained).sum())
        outside = int((component & outside_near).sum())
        if overlap < config.minimum_unexplained_overlap or outside < config.minimum_nearby_outside_pixels:
            continue
        support |= component & near
        components.append({"area_px": area, "unexplained_overlap_px": overlap,
            "nearby_outside_px": outside,
            "bbox_xywh": stats[label, :4].astype(int).tolist(),
            "median_value": float(np.median(hsv[:, :, 2][component & near])),
            "median_saturation": float(np.median(hsv[:, :, 1][component & near])),
            "touches_image_border": bool(component[0].any() or component[-1].any() or component[:, 0].any() or component[:, -1].any())})
    orange = contact_flags(rgb, fitted)
    possible_dark = bool(components)
    possible_orange = bool(orange["possible_occlusion"])
    possible = possible_dark or possible_orange
    flags = []
    if not observed.any():
        flags.append("empty_observed_mask")
    if not fitted.any():
        flags.append("empty_fitted_mask")
    if fitted[0].any() or fitted[-1].any() or fitted[:, 0].any() or fitted[:, -1].any():
        flags.append("fitted_mask_touches_image_border")
    if possible_orange:
        flags.append("possible_orange_occlusion")
    if possible_dark:
        flags.append("possible_dark_occlusion")
    if any(component["touches_image_border"] for component in components):
        flags.append("supporting_dark_component_touches_image_border")
    result = {"possible_orange_occlusion": possible_orange, "possible_dark_occlusion": possible_dark,
        "possible_occlusion": possible, "visibility_status": "possible_occlusion" if possible else "not_verified",
        "orange_overlap_pixels": int(orange["orange_overlap_pixels"]), "gripper_nearby": bool(orange["gripper_nearby"]),
        "unexplained_template_pixels": int(unexplained.sum()),
        "dark_unexplained_overlap_pixels": int((dark & unexplained).sum()),
        "qualifying_dark_unexplained_overlap_pixels": int((support & unexplained).sum()),
        "qualifying_dark_component_count": len(components), "dark_components": components,
        "review_flags": flags, "config": asdict(config)}
    if include_masks:
        result.update({"dark_candidate_mask": dark, "dark_support_mask": support})
    return result
