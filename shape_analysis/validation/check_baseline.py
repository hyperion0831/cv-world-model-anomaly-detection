"""CPU validation using independently drawn shapes and one collected trajectory.

The synthetic observations are built with OpenCV rectangles and image warping,
not with the implementation's polygon/raster helpers. This checks an image-space
baseline; passing it does not validate physical deformation ground truth.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shape_analysis.geometry import (
    TTemplate, calibrate_template, fit_pose, polygon_vertices, rasterize,
)
from shape_analysis.segmentation import contact_flags, segment_t


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def observed_t(
    *, width=72, height=92, bar_height=18, stem_width=20,
    cx=128, cy=128, angle_deg=0, remove_lower=0,
) -> np.ndarray:
    """Union of two independently drawn rectangles, rotated as an image."""
    image = np.zeros((256, 256), dtype=np.uint8)
    left, top = 128 - width // 2, 128 - height // 2
    cv2.rectangle(image, (left, top), (left + width - 1, top + bar_height - 1), 1, -1)
    stem_left = 128 - stem_width // 2
    cv2.rectangle(
        image, (stem_left, top + bar_height),
        (stem_left + stem_width - 1, top + height - 1 - remove_lower), 1, -1,
    )
    transform = cv2.getRotationMatrix2D((128, 128), -angle_deg, 1.0)
    transform[:, 2] += [cx - 128, cy - 128]
    return cv2.warpAffine(image, transform, (256, 256), flags=cv2.INTER_NEAREST).astype(bool)


def checked_fit(mask: np.ndarray, template: TTemplate, initial_pose=None) -> dict:
    dimensions_before = asdict(template)
    result = fit_pose(mask, template, initial_pose=initial_pose)
    require(asdict(template) == dimensions_before, "fit_pose changed template dimensions")
    require(all(np.isfinite(result[key]) for key in ("cx", "cy", "angle_deg", "iou")), "Nonfinite fit")
    require(0 <= result["iou"] <= 1, "IoU outside [0, 1]")
    require(result["mask"].shape == mask.shape and result["mask"].dtype == bool, "Invalid fitted mask")
    require(np.asarray(result["vertices"]).shape == (8, 2), "Expected eight template vertices")
    require(np.isfinite(result["vertices"]).all(), "Nonfinite template vertices")
    require(np.array_equal(result["mask"], rasterize(template, result, mask.shape)), "Fitted mask changed size independently of template")
    measured_iou = np.count_nonzero(mask & result["mask"]) / np.count_nonzero(mask | result["mask"])
    require(abs(measured_iou - result["iou"]) < 1e-12, "Reported IoU does not match observed/fitted masks")
    return result


def run(trajectory: Path) -> dict:
    report = {
        "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "CPU image-space baseline, not validated physical deformation classification",
        "synthetic_method": "OpenCV rectangle union plus nearest-neighbor image rotation; independent of implementation rasterizer",
    }
    started = time.perf_counter()
    template = TTemplate(width=72, height=92, bar_height=18, stem_width=20)
    report["fixed_template"] = asdict(template)

    rigid = []
    for pose in (
        {"cx": 128, "cy": 128, "angle_deg": 0},
        {"cx": 143, "cy": 115, "angle_deg": 17},
        {"cx": 104, "cy": 146, "angle_deg": -37},
        {"cx": 126, "cy": 122, "angle_deg": 89},
        {"cx": 134, "cy": 139, "angle_deg": 156},
    ):
        result = checked_fit(observed_t(**pose), template)
        rigid.append({"input_pose": pose, "iou": result["iou"], "error": 1 - result["iou"],
                      "fitted_pose": {key: result[key] for key in ("cx", "cy", "angle_deg")}})
        require(result["iou"] >= 0.93, f"Rigid rotation/translation lost agreement: {rigid[-1]}")
    report["rigid_cases"] = rigid
    maximum_rigid_error = max(item["error"] for item in rigid)

    deformations = []
    for name, parameters in (
        ("bar_width_plus_50_percent", {"width": 108}),
        ("stem_width_plus_80_percent", {"stem_width": 36}),
        ("lower_stem_30_pixels_missing", {"remove_lower": 30}),
    ):
        result = checked_fit(observed_t(**parameters), template)
        error = 1 - result["iou"]
        deformations.append({"name": name, "iou": result["iou"], "error": error,
                             "margin_over_maximum_rigid_error": error - maximum_rigid_error})
        require(error > maximum_rigid_error + 0.05, f"Deformation was absorbed by pose fitting: {deformations[-1]}")
    report["deformation_cases"] = deformations

    calibrated, calibration_pose = calibrate_template(observed_t())
    require(calibration_pose["iou"] >= 0.95, "Clean independent reference calibration failed")
    for field, expected in asdict(template).items():
        require(abs(getattr(calibrated, field) - expected) <= 3.0, f"Calibration dimension {field} differs by more than 3 pixels")
    report["calibration"] = {"dimensions": asdict(calibrated), "iou": calibration_pose["iou"]}
    try:
        calibrate_template(np.zeros((128, 128), dtype=bool))
    except ValueError:
        report["blank_reference_rejected"] = True
    else:
        raise AssertionError("Blank reference was accepted")

    rgb = np.full((256, 256, 3), 120, dtype=np.uint8)
    blank = segment_t(rgb)
    require(not blank["valid"] and not blank["mask"].any(), "Blank RGB segmentation must be invalid")
    pink_mask = observed_t()
    rgb[pink_mask] = [200, 70, 150]
    segmented = segment_t(rgb)
    require(segmented["valid"] and np.array_equal(segmented["mask"], pink_mask), "Pink synthetic mask was altered")
    # A hole must remain visible instead of being filled before shape scoring.
    rgb[85:93, 115:123] = 120
    with_hole = segment_t(rgb)
    require(not with_hole["mask"][85:93, 115:123].any(), "Segmentation filled a missing piece")
    clean_contact = contact_flags(rgb, pink_mask)
    require(not clean_contact["possible_occlusion"], "Clean scene falsely reported orange overlap")
    rgb[85:89, 130:134] = [230, 115, 30]
    orange_contact = contact_flags(rgb, pink_mask)
    require(orange_contact["orange_overlap_pixels"] == 16 and orange_contact["possible_occlusion"], "Orange overlap not flagged")
    report["segmentation"] = {
        "blank_invalid": True, "independent_pink_mask_exact": True,
        "missing_pixels_retained": True, "orange_contact": orange_contact,
    }

    with h5py.File(trajectory, "r") as data:
        images = np.asarray(data["observations/images"])
        action_count = len(data["actions"])
    require(len(images) == 23 and action_count == 22, "Expected the user's 23-frame/22-action trajectory")
    masks = [segment_t(image) for image in images]
    require(all(item["valid"] for item in masks), "Actual trajectory contains invalid segmentation")
    actual_template, initial_pose = calibrate_template(masks[0]["mask"])
    actual_rows = []
    for index, (image, segmented) in enumerate(zip(images, masks)):
        fitted = checked_fit(segmented["mask"], actual_template, initial_pose)
        initial_pose = fitted
        actual_rows.append({
            "frame": index, "segmented_area": segmented["area"],
            "iou": fitted["iou"], "error": 1 - fitted["iou"],
            **{key: fitted[key] for key in ("cx", "cy", "angle_deg")},
            **contact_flags(image, fitted["mask"]),
        })
    report["actual_trajectory"] = {
        "path": str(trajectory.relative_to(ROOT)),
        "sha256": hashlib.sha256(trajectory.read_bytes()).hexdigest(),
        "frames": len(images), "actions": action_count,
        "template": asdict(actual_template), "frame_results": actual_rows,
        "all_finite": True,
    }
    vertices = polygon_vertices(template, 128, 128, 0)
    require(np.asarray(vertices).shape == (8, 2), "Unexpected polygon vertex shape")
    report["status"] = "passed"
    report["elapsed_seconds"] = time.perf_counter() - started
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, default=ROOT / "recordings/20260918T175116_5d9808/trajectory.hdf5")
    args = parser.parse_args()
    output = Path(__file__).with_name("baseline_validation.json")
    try:
        report = run(args.trajectory.resolve())
    except Exception as error:
        output.write_text(json.dumps({"status": "failed", "error": str(error)}, indent=2), encoding="utf-8")
        raise
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": report["status"], "report": str(output),
                      "elapsed_seconds": report["elapsed_seconds"],
                      "rigid_iou": [item["iou"] for item in report["rigid_cases"]],
                      "deformation_error": [item["error"] for item in report["deformation_cases"]],
                      "actual_frames": report["actual_trajectory"]["frames"]}, indent=2))


if __name__ == "__main__":
    main()
