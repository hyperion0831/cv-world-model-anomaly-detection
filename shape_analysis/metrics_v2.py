"""Descriptive mask discrepancies at native image resolution.

These are measurements, not anomaly probabilities or calibrated decisions.
The tolerant discrepancy discounts unmatched pixels within ``tolerance_px``
Euclidean distance of the other foreground mask. A one-pixel tolerance is a
geometric convention: it also hides genuine differences confined to that band.
No occlusion pixels are removed or imputed. ``possible_occlusion=False`` means
visibility has not been verified, rather than certifying full visibility.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def _boundary(mask):
    """Foreground pixels adjacent to background in the eight-neighbor grid."""
    return mask & ~binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)


def measure_shape(observed_mask, fitted_mask, *, tolerance_px=1.0,
                  normalization_length_px=None, reference_area_px=None,
                  possible_occlusion=False, segmentation_flags=()) -> dict:
    """Return JSON-safe scalar measurements and explicit review flags.

    Both masks must be same-shape H-by-W arrays. ``fitted_mask`` should come from
    a fixed-dimension template with only rigid pose fitted for this frame.

    Boundary distances pool both directed nearest-boundary distances, one
    sample per boundary pixel (therefore weighted by each contour's length).
    Normalization defaults to sqrt(fitted foreground area); callers may instead
    provide a fixed object width/height, which is preferable across a sequence.

    ``tolerant_shape_error`` = (observed foreground farther than tolerance from
    fitted foreground + fitted foreground farther than tolerance from observed
    foreground) / foreground union area. At zero tolerance it equals 1-IoU.

    Signed area changes compare visible segmented area to the rasterized fitted
    mask, and optionally to a fixed reference area. Neither is an occlusion-
    corrected physical area estimate. Missing contours yield None distances.
    """
    observed, fitted = np.asarray(observed_mask), np.asarray(fitted_mask)
    if observed.ndim != 2 or fitted.shape != observed.shape or not observed.size:
        raise ValueError("Expected same-shape, nonempty H-by-W masks")
    if not np.isfinite(observed).all() or not np.isfinite(fitted).all():
        raise ValueError("Mask values must be finite")
    observed, fitted = observed.astype(bool), fitted.astype(bool)
    tolerance_px = float(tolerance_px)
    if not np.isfinite(tolerance_px) or tolerance_px < 0:
        raise ValueError("tolerance_px must be finite and nonnegative")
    if reference_area_px is not None:
        reference_area_px = float(reference_area_px)
        if not np.isfinite(reference_area_px) or reference_area_px <= 0:
            raise ValueError("reference_area_px must be finite and positive")
    n_observed, n_fitted = int(observed.sum()), int(fitted.sum())
    if normalization_length_px is None:
        normalization_length_px = float(np.sqrt(n_fitted)) if n_fitted else None
    elif not np.isfinite(normalization_length_px) or normalization_length_px <= 0:
        raise ValueError("normalization_length_px must be finite and positive")
    else:
        normalization_length_px = float(normalization_length_px)
    intersection = int((observed & fitted).sum())
    union = int((observed | fitted).sum())
    iou = float(intersection / union) if union else None
    flags = list(dict.fromkeys(str(flag) for flag in segmentation_flags))
    if not n_observed:
        flags.append("empty_observed_mask")
    if not n_fitted:
        flags.append("empty_fitted_mask")
    if any(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
           for mask in (observed, fitted)):
        flags.append("mask_touches_image_border")
    if possible_occlusion:
        flags.append("possible_occlusion")
    visibility = "possible_occlusion" if possible_occlusion else "not_verified"

    distance_to_fitted = distance_transform_edt(~fitted) if n_fitted else np.full(fitted.shape, np.inf)
    distance_to_observed = distance_transform_edt(~observed) if n_observed else np.full(observed.shape, np.inf)
    excess = int((observed & (distance_to_fitted > tolerance_px + 1e-9)).sum())
    missing = int((fitted & (distance_to_observed > tolerance_px + 1e-9)).sum())
    result = {
        "measurement_status": "available" if n_observed and n_fitted else "missing_mask",
        "visibility_status": visibility,
        "observed_area_px": n_observed,
        "fitted_area_px": n_fitted,
        "intersection_area_px": intersection,
        "union_area_px": union,
        "iou": iou,
        "shape_error": float(1 - iou) if iou is not None else None,
        "tolerance_px": tolerance_px,
        "tolerant_shape_error": float((excess + missing) / union) if union else None,
        "excess_beyond_tolerance_px": excess,
        "missing_beyond_tolerance_px": missing,
        "signed_area_change_pct_vs_template": float(100 * (n_observed / n_fitted - 1)) if n_fitted else None,
        "signed_area_change_pct_vs_reference": float(100 * (n_observed / reference_area_px - 1)) if reference_area_px is not None else None,
        "normalization_length_px": normalization_length_px,
        "tolerance_fraction_of_normalization": float(tolerance_px / normalization_length_px) if normalization_length_px else None,
        "boundary_mean_px": None,
        "boundary_p95_px": None,
        "boundary_max_px": None,
        "boundary_mean_normalized": None,
        "boundary_p95_normalized": None,
        "boundary_max_normalized": None,
        "observed_to_fitted_boundary_p95_px": None,
        "fitted_to_observed_boundary_p95_px": None,
        "review_flags": list(dict.fromkeys(flags)),
    }
    if n_observed and n_fitted:
        observed_boundary, fitted_boundary = _boundary(observed), _boundary(fitted)
        observed_to_fitted = distance_transform_edt(~fitted_boundary)[observed_boundary]
        fitted_to_observed = distance_transform_edt(~observed_boundary)[fitted_boundary]
        distances = np.concatenate([observed_to_fitted, fitted_to_observed])
        for name, value in (("mean", np.mean(distances)), ("p95", np.percentile(distances, 95)), ("max", np.max(distances))):
            result[f"boundary_{name}_px"] = float(value)
            result[f"boundary_{name}_normalized"] = float(value / normalization_length_px)
        result["observed_to_fitted_boundary_p95_px"] = float(np.percentile(observed_to_fitted, 95))
        result["fitted_to_observed_boundary_p95_px"] = float(np.percentile(fitted_to_observed, 95))
    return result
