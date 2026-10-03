"""Color baseline for this fixed-camera pink PushT scene, not a learned detector."""
from dataclasses import dataclass, asdict

import cv2
import numpy as np


@dataclass(frozen=True)
class ColorConfig:
    hue_min: int = 140
    hue_max: int = 179
    saturation_min: int = 45
    value_min: int = 45
    minimum_area: int = 40


def segment_t(rgb: np.ndarray, config: ColorConfig = ColorConfig()) -> dict:
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an RGB uint8 image")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    candidate = cv2.inRange(hsv, (config.hue_min, config.saturation_min, config.value_min), (config.hue_max, 255, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    if count <= 1:
        return {"mask": np.zeros(rgb.shape[:2], dtype=bool), "candidate_mask": candidate > 0, "area": 0, "candidate_area_px": 0, "discarded_area_px": 0, "component_count": 0, "component_fraction": 0.0, "valid": False, "flags": ["no_pink_component"]}
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = labels == best
    area = int(mask.sum())
    fraction = area / max(1, int((candidate > 0).sum()))
    flags = []
    if area < config.minimum_area:
        flags.append("too_few_pink_pixels")
    if fraction < 0.9:
        flags.append("multiple_pink_components")
    if mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any():
        flags.append("touches_image_border")
    # Deliberately no closing/filling: those operations can hide the deformations
    # or missing regions being measured. Discarded components remain a warning.
    candidate_area = int((candidate > 0).sum())
    return {"mask": mask, "candidate_mask": candidate > 0, "area": area, "candidate_area_px": candidate_area, "discarded_area_px": candidate_area - area, "component_count": count - 1, "component_fraction": fraction, "valid": area >= config.minimum_area, "flags": flags}


def contact_flags(rgb: np.ndarray, template_mask: np.ndarray) -> dict:
    """Flag orange gripper evidence; absence does not prove no occlusion."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    orange = (hsv[:, :, 0] <= 35) & (hsv[:, :, 1] >= 100) & (hsv[:, :, 2] >= 65)
    near = cv2.dilate(template_mask.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)).astype(bool)
    overlap = int((orange & template_mask).sum())
    near_pixels = int((orange & near).sum())
    return {"orange_overlap_pixels": overlap, "gripper_nearby": near_pixels >= 3, "possible_occlusion": overlap >= 2}


def config_dict():
    return asdict(ColorConfig())
