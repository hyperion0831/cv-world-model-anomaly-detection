"""Shape feedback against one frozen, arbitrary reference silhouette.

Only rotation and translation are fitted. Rotation uses nearest-neighbour
rasterization; translation searches all integer pixel offsets by correlation.
The residual is a mask discrepancy, while explicit visibility/segmentation
checks decide whether it may contribute a planning reward.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np

from shape_analysis.occlusion import occlusion_evidence


@dataclass(frozen=True)
class ShapeFeedbackConfig:
    minimum_area: int = 40
    confidence_min: float = 0.5
    area_ratio_min: float = 0.45
    area_ratio_max: float = 1.8
    component_fraction_min: float = 0.9
    reward_cap: float = 0.6
    fail_reward: float = -10.0
    coarse_angle_step: float = 5.0
    appearance_chroma_radius_min: float = 12.0
    appearance_chroma_quantile: float = 0.95
    appearance_chroma_margin: float = 3.0
    appearance_lightness_quantile_low: float = 0.05
    appearance_lightness_quantile_high: float = 0.95
    appearance_lightness_margin: float = 35.0
    appearance_minimum_overlap_pixels: int = 8
    appearance_max_uncovered_fraction: float = 0.25

    def __post_init__(self):
        values = np.asarray(list(asdict(self).values()), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError("Configuration values must be finite")
        if self.minimum_area < 1 or not 0 <= self.confidence_min <= 1:
            raise ValueError("Invalid minimum area or confidence")
        if not 0 < self.area_ratio_min <= 1 <= self.area_ratio_max:
            raise ValueError("Area ratio bounds must surround one")
        if not 0 < self.component_fraction_min <= 1 or not 0 < self.reward_cap <= 1:
            raise ValueError("Invalid component fraction or reward cap")
        if self.fail_reward >= 0 or not 0 < self.coarse_angle_step <= 10:
            raise ValueError("Failure reward must be negative and angle step in (0,10]")
        if self.appearance_chroma_radius_min <= 0 or self.appearance_chroma_margin < 0 or self.appearance_lightness_margin < 0:
            raise ValueError("Appearance radii/margins must be nonnegative, with positive minimum radius")
        if not 0 < self.appearance_chroma_quantile <= 1 or not 0 <= self.appearance_lightness_quantile_low <= self.appearance_lightness_quantile_high <= 1:
            raise ValueError("Invalid appearance quantiles")
        if self.appearance_minimum_overlap_pixels < 1 or not 0 <= self.appearance_max_uncovered_fraction < 1:
            raise ValueError("Invalid appearance overlap or uncovered fraction")


def _mask(value):
    value = np.asarray(value)
    if value.ndim != 2 or min(value.shape) < 2 or not np.isfinite(value).all():
        raise ValueError("Expected a finite two-dimensional mask")
    return value.astype(bool, copy=True)


def _border(mask):
    return bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())


def _component_fraction(mask):
    area = int(mask.sum())
    if not area:
        return 0.0
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    return float(stats[1:, cv2.CC_STAT_AREA].max() / area)


class ShapeFeedback:
    """Freeze a reference mask and score observed masks without changing scale.

    ``measure(rgb, mask, score, cross_tile=False)`` returns ``(metrics, fitted)``.
    Metrics contain only JSON-safe values; fitted is a boolean image matching
    the input dimensions. Invalid observations retain measurable residuals but
    receive fail_reward. Missing masks have residual/gain None, never one.
    """

    def __init__(self, reference_mask, baseline_residual=0.0, config=None, reference_rgb=None):
        self.reference = _mask(reference_mask)
        if not self.reference.any():
            raise ValueError("Reference mask must be nonempty")
        self.config = (ShapeFeedbackConfig(**config) if isinstance(config, dict)
                       else config or ShapeFeedbackConfig())
        if not isinstance(self.config, ShapeFeedbackConfig):
            raise TypeError("config must be a dict or ShapeFeedbackConfig")
        self.baseline_residual = float(baseline_residual)
        if not np.isfinite(self.baseline_residual) or not 0 <= self.baseline_residual <= 1:
            raise ValueError("baseline_residual must lie in [0,1]")
        self.reference_area = int(self.reference.sum())
        self.reference_touches_border = _border(self.reference)
        self.reference_component_fraction = _component_fraction(self.reference)
        y, x = np.nonzero(self.reference)
        self._crop = self.reference[y.min():y.max() + 1, x.min():x.max() + 1].astype(np.uint8)
        self._reference_center = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2])
        self._rotations = {}
        self.appearance_model = {"enabled": False, "reason": "reference_rgb_not_supplied"}
        if reference_rgb is not None:
            rgb = np.asarray(reference_rgb)
            if rgb.shape != (*self.reference.shape, 3) or rgb.dtype != np.uint8:
                raise ValueError("reference_rgb must be RGB uint8 matching the reference mask")
            colors = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[self.reference].astype(float)
            center = np.median(colors[:, 1:], axis=0)
            distances = np.linalg.norm(colors[:, 1:] - center, axis=1)
            config = self.config
            chroma_quantile = float(np.quantile(distances, config.appearance_chroma_quantile))
            radius = max(config.appearance_chroma_radius_min, chroma_quantile + config.appearance_chroma_margin)
            low, high = np.quantile(colors[:, 0], [config.appearance_lightness_quantile_low,
                                                  config.appearance_lightness_quantile_high])
            self.appearance_model = dict(enabled=True, color_space="OpenCV uint8 Lab",
                median_chroma_ab=center.tolist(), chroma_distance_quantile=chroma_quantile,
                chroma_radius=float(radius), reference_lightness_quantiles=[float(low), float(high)],
                lightness_min=float(max(0, low - config.appearance_lightness_margin)),
                lightness_max=float(min(255, high + config.appearance_lightness_margin)),
                reference_color_pixels=int(len(colors)))

    def _appearance(self, rgb, observed):
        """Check SAM coverage of adjacent, reference-colored pixel support.

        This is an independent diagnostic: it never changes the SAM mask or
        fills a missing region. Colors are learned once from the reference;
        no named object class, hue range or reference contour is used here.
        """
        model, config = self.appearance_model, self.config
        result = dict(enabled=bool(model["enabled"]), status="disabled_no_reference_rgb",
                      similar_pixels=None, supported_component_count=None, support_pixels=None,
                      overlap_pixels=None, uncovered_pixels=None, uncovered_fraction=None,
                      coverage_fraction=None, possible_undersegmentation=False,
                      minimum_overlap_pixels=int(config.appearance_minimum_overlap_pixels),
                      max_uncovered_fraction=float(config.appearance_max_uncovered_fraction))
        if not model["enabled"]:
            return result
        lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(float)
        distance = np.linalg.norm(lab[:, :, 1:] - np.asarray(model["median_chroma_ab"]), axis=2)
        similar = ((distance <= model["chroma_radius"]) & (lab[:, :, 0] >= model["lightness_min"])
                   & (lab[:, :, 0] <= model["lightness_max"]))
        count, labels, _, _ = cv2.connectedComponentsWithStats(similar.astype(np.uint8), connectivity=8)
        support = np.zeros(observed.shape, bool)
        components = 0
        for label in range(1, count):
            component = labels == label
            if int((component & observed).sum()) >= config.appearance_minimum_overlap_pixels:
                support |= component
                components += 1
        area, overlap = int(support.sum()), int((support & observed).sum())
        uncovered = area - overlap
        fraction = float(uncovered / area) if area else None
        result.update(status="measured" if area else "no_overlapping_color_component",
                      similar_pixels=int(similar.sum()), supported_component_count=components,
                      support_pixels=area, overlap_pixels=overlap, uncovered_pixels=uncovered,
                      uncovered_fraction=fraction, coverage_fraction=float(overlap / area) if area else None,
                      possible_undersegmentation=bool(area and fraction > config.appearance_max_uncovered_fraction))
        return result

    def _rotated(self, angle):
        angle = float((angle + 180) % 360 - 180)
        key = round(angle, 6)
        if key not in self._rotations:
            h, w = self._crop.shape
            side = int(np.ceil(np.hypot(h, w))) + 4
            center = np.array([(w - 1) / 2, (h - 1) / 2])
            # Retain the reference pixel-center phase. An even-width object
            # has a half-integer center; forcing it to an integer canvas center
            # creates a half-pixel shift before every rotation.
            canvas_center = np.floor((side - 1) / 2) + center % 1.0
            matrix = cv2.getRotationMatrix2D(tuple(center), -angle, 1.0)
            matrix[:, 2] += canvas_center - center
            canvas = cv2.warpAffine(self._crop, matrix, (side, side), flags=cv2.INTER_NEAREST)
            y, x = np.nonzero(canvas)
            cropped = canvas[y.min():y.max() + 1, x.min():x.max() + 1].astype(np.float32)
            offset = np.array([x.min(), y.min()], dtype=float) - canvas_center
            self._rotations[key] = cropped, offset
        return key, self._rotations[key]

    def _at_angle(self, observed, angle):
        angle, (template, offset) = self._rotated(angle)
        h, w = template.shape
        # Full padding keeps partial-out-of-frame fits observable. IoU uses the
        # full rotated support area, so clipping never improves the denominator.
        padded = np.pad(observed.astype(np.float32), ((h - 1, h - 1), (w - 1, w - 1)))
        overlaps = cv2.matchTemplate(padded, template, cv2.TM_CCORR)
        y, x = np.unravel_index(int(np.argmax(overlaps)), overlaps.shape)
        intersection = int(round(float(overlaps[y, x])))
        observed_area, support_area = int(observed.sum()), int(template.sum())
        intersection = min(intersection, observed_area, support_area)
        iou = intersection / (observed_area + support_area - intersection)
        place = np.array([int(x) - w + 1, int(y) - h + 1])
        return dict(iou=float(iou), angle=angle, template=template, place=place,
                    offset=offset, support_area=support_area)

    def _align(self, observed):
        coarse = [self._at_angle(observed, a)
                  for a in np.arange(-180, 180, self.config.coarse_angle_step)]
        ordered = sorted(coarse, key=lambda item: item["iou"], reverse=True)
        # Refine two separated coarse solutions; this also handles rotational
        # symmetries and small rasterization ties without a temporal pose prior.
        seeds = [ordered[0]]
        for candidate in ordered[1:]:
            delta = abs((candidate["angle"] - seeds[0]["angle"] + 180) % 360 - 180)
            if delta >= 15:
                seeds.append(candidate)
                break
        best = ordered[0]
        for seed in seeds:
            for angle in np.arange(seed["angle"] - self.config.coarse_angle_step,
                                   seed["angle"] + self.config.coarse_angle_step + 0.01, 1.0):
                candidate = self._at_angle(observed, angle)
                if candidate["iou"] > best["iou"]:
                    best = candidate
        for angle in np.arange(best["angle"] - 1, best["angle"] + 1.01, 0.25):
            candidate = self._at_angle(observed, angle)
            if candidate["iou"] > best["iou"]:
                best = candidate
        fit = np.zeros(observed.shape, bool)
        x, y = map(int, best["place"])
        h, w = best["template"].shape
        height, width = fit.shape
        x0, y0, x1, y1 = max(0, x), max(0, y), min(width, x + w), min(height, y + h)
        if x1 > x0 and y1 > y0:
            fit[y0:y1, x0:x1] = best["template"][y0 - y:y1 - y, x0 - x:x1 - x].astype(bool)
        center = best["place"] - best["offset"]
        return best, fit, center - self._reference_center

    def measure(self, rgb, mask, score, cross_tile=False):
        observed = _mask(mask)
        rgb = np.asarray(rgb)
        if observed.shape != self.reference.shape or rgb.shape != (*observed.shape, 3) or rgb.dtype != np.uint8:
            raise ValueError("RGB uint8 image and masks must share the reference dimensions")
        config = self.config
        area = int(observed.sum())
        confidence = float(score) if score is not None else float("nan")
        reasons = []
        if not np.isfinite(confidence) or not 0 <= confidence <= 1:
            reasons.append("invalid_confidence")
        elif confidence < config.confidence_min:
            reasons.append("low_confidence")
        if area < config.minimum_area:
            reasons.append("empty_mask" if area == 0 else "too_few_pixels")
        area_ratio = float(area / self.reference_area)
        if not config.area_ratio_min <= area_ratio <= config.area_ratio_max:
            reasons.append("area_ratio_out_of_range")
        fraction = _component_fraction(observed)
        if area and fraction < config.component_fraction_min:
            reasons.append("fragmented_mask")
        if self.reference_area < config.minimum_area:
            reasons.append("reference_too_small")
        if self.reference_component_fraction < config.component_fraction_min:
            reasons.append("fragmented_reference")
        if self.reference_touches_border:
            reasons.append("reference_touches_boundary")
        if _border(observed):
            reasons.append("observed_touches_boundary")
        if cross_tile:
            reasons.append("selected_cross_tile")
        appearance = self._appearance(rgb, observed)
        if appearance["possible_undersegmentation"]:
            reasons.append("possible_undersegmentation")
        fitted = np.zeros(observed.shape, bool)
        residual = gain = angle = translation = support_area = None
        fitted_boundary = False
        occlusion = {"possible_occlusion": False, "visibility_status": "not_measured"}
        if area:
            best, fitted, shift = self._align(observed)
            residual = float(np.clip(1 - best["iou"], 0, 1))
            gain = float(max(0.0, residual - self.baseline_residual))
            angle, translation, support_area = best["angle"], shift.tolist(), best["support_area"]
            fitted_boundary = _border(fitted) or int(fitted.sum()) < support_area
            if fitted_boundary:
                reasons.append("fitted_touches_or_crosses_boundary")
            occlusion = occlusion_evidence(rgb, observed, fitted)
            if occlusion["possible_occlusion"]:
                reasons.append("possible_occlusion")
        valid = not reasons
        reward = min(gain, config.reward_cap) if valid else config.fail_reward
        result = dict(residual=residual, gain=gain, reward=float(reward), valid=valid,
                      reasons=reasons, area_ratio=area_ratio,
                      confidence=confidence if np.isfinite(confidence) else None,
                      occlusion=occlusion, appearance=appearance, appearance_model=self.appearance_model,
                      angle_deg=angle, translation_xy=translation,
                      observed_area_px=area, reference_area_px=self.reference_area,
                      rotated_reference_area_px=support_area,
                      dominant_component_fraction=fraction, fitted_boundary=bool(fitted_boundary),
                      baseline_residual=self.baseline_residual, cross_tile=bool(cross_tile))
        return result, fitted
