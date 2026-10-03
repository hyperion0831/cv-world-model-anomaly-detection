"""Native-128px synthetic confound benchmark; no learned model or GPU required.

Run from the project root:
  .venv\\Scripts\\python.exe -m experiments.native_shape_benchmark.run_benchmark
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy

from shape_analysis.geometry import calibrate_template, fit_pose
from shape_analysis.metrics_v2 import measure_shape
from shape_analysis.segmentation import ColorConfig, contact_flags, segment_t


ROOT = Path(__file__).resolve().parents[2]
SIZE, SUPERSAMPLE = 128, 8
TRUE_TEMPLATE = {"width": 33., "height": 33., "bar_height": 8., "stem_width": 8.}
GROUPS = ("rigid_pose", "rigid_color_brightness", "rigid_blur",
          "deform_stem_15pct", "deform_bar_30pct", "deform_bend_4px",
          "occlusion_orange", "occlusion_gray")
LABELS = {"rigid_pose": "Rigid pose / antialiasing", "rigid_color_brightness": "Rigid color + brightness",
          "rigid_blur": "Rigid blur (sigma 1 px)", "deform_stem_15pct": "Stem width +15%",
          "deform_bar_30pct": "Bar width +30%", "deform_bend_4px": "Stem tip bent 4 px",
          "occlusion_orange": "Rigid + orange occluder", "occlusion_gray": "Rigid + gray occluder"}


def save_rgb(path, rgb):
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    encoded.tofile(str(path))


def render_case(spec):
    """Independent continuous rectangle renderer; does not call geometry.py.

    Eight-by-eight subpixel sample integration precedes Gaussian blur. Ground
    truth coverage records the pre-blur shape; binary truth uses coverage >= .5.
    The bent stem shifts continuously from its junction to its lower tip.
    """
    axis = (np.arange(SIZE * SUPERSAMPLE, dtype=np.float32) + .5) / SUPERSAMPLE - .5
    yy, xx = np.meshgrid(axis, axis, indexing="ij")
    radians = np.deg2rad(spec["angle_deg"])
    dx, dy = xx - spec["cx"], yy - spec["cy"]
    u = np.cos(radians) * dx + np.sin(radians) * dy
    v = -np.sin(radians) * dx + np.cos(radians) * dy
    width, height, bar, stem = (TRUE_TEMPLATE[key] for key in ("width", "height", "bar_height", "stem_width"))
    group = spec["group"]
    if group == "deform_stem_15pct":
        stem *= 1.15
    if group == "deform_bar_30pct":
        width *= 1.30
    bend = 4.0 if group == "deform_bend_4px" else 0.
    stem_shift = bend * np.clip((v + height / 2 - bar) / (height - bar), 0, 1)
    top = (np.abs(u) < width / 2) & (v >= -height / 2) & (v < -height / 2 + bar)
    leg = (np.abs(u - stem_shift) < stem / 2) & (v >= -height / 2 + bar) & (v < height / 2)
    shape = top | leg
    occluder = np.zeros(shape.shape, dtype=bool)
    if group.startswith("occlusion"):
        # A rigid finger overlaps part of the stem but extends outside the T.
        occluder = (u >= -.5) & (u < 13.) & (v >= 0.) & (v < 7.)
        occluder &= (u > 1.) | (np.abs(v - 3.5) < 2.7)
    reduce = lambda a: cv2.resize(a.astype(np.float32), (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    full_coverage, visible_coverage, occlusion_coverage = reduce(shape), reduce(shape & ~occluder), reduce(occluder)
    native_y, native_x = np.indices((SIZE, SIZE), dtype=float)
    background = np.array([169., 157., 132.])[None, None, :] + ((native_x - 64) * .025 + (native_y - 64) * .02)[..., None]
    color = np.array([166., 90., 108.])
    brightness = 1.
    sigma = .25
    if group == "rigid_color_brightness":
        hsv = cv2.cvtColor(color.astype(np.uint8).reshape(1, 1, 3), cv2.COLOR_RGB2HSV).astype(float)
        hsv[0, 0, 0] += spec["hue_shift"]
        hsv[0, 0, 1] *= spec["saturation_scale"]
        color = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)[0, 0].astype(float)
        brightness = spec["brightness"]
    elif group == "rigid_blur":
        sigma = 1.
    gripper_color = np.array([222., 108., 24.]) if group == "occlusion_orange" else np.array([73., 78., 80.])
    rgb = background * (1 - visible_coverage - occlusion_coverage)[..., None]
    rgb += color * visible_coverage[..., None] + gripper_color * occlusion_coverage[..., None]
    rgb = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), sigmaX=sigma, sigmaY=sigma)
    rng = np.random.default_rng(spec["noise_seed"])
    rgb = rgb * brightness + rng.normal(0, .7, rgb.shape)
    rgb = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    return rgb, full_coverage >= .5, visible_coverage >= .5, occlusion_coverage >= .5


def build_specs(development_count, heldout_count):
    """Predeclared independent pose seeds; neither split tunes a threshold."""
    specs = []
    for split, seed, count in (("development", 2026092201, development_count), ("heldout", 2026092202, heldout_count)):
        rng = np.random.default_rng(seed)
        for index in range(count):
            shared = {"split": split, "pose_index": index, "cx": float(rng.uniform(54., 74.)),
                      "cy": float(rng.uniform(55., 74.)), "angle_deg": float(rng.uniform(-180., 180.)),
                      "hue_shift": int(rng.integers(-3, 4)), "saturation_scale": float(rng.uniform(.65, 1.15)),
                      "brightness": float(rng.uniform(.75, 1.2)), "noise_seed": int(rng.integers(0, 2**31))}
            for group in GROUPS:
                specs.append({**shared, "group": group, "id": f"{split}_{index:02d}_{group}"})
    return specs


def metric_unit_checks():
    a = np.zeros((12, 12), bool)
    a[3:7, 3:7] = True
    b = np.roll(a, 1, axis=1)
    result = measure_shape(a, b)
    assert np.isclose(result["shape_error"], .4)
    assert result["tolerant_shape_error"] == 0
    assert result["boundary_p95_px"] == 1
    rng = np.random.default_rng(7308)
    for _ in range(10):
        a, b = rng.random((2, 14, 17)) > .8
        result = measure_shape(a, b, tolerance_px=0)
        assert np.isclose(result["shape_error"], result["tolerant_shape_error"])
        assert measure_shape(a, b, tolerance_px=1)["tolerant_shape_error"] <= result["shape_error"]
    blank = np.zeros((12, 12), bool)
    result = measure_shape(blank, np.eye(12, dtype=bool), possible_occlusion=True)
    assert result["shape_error"] == result["tolerant_shape_error"] == 1
    assert result["boundary_p95_px"] is None
    assert result["visibility_status"] == "possible_occlusion"
    assert "empty_observed_mask" in result["review_flags"]
    assert measure_shape(blank, blank)["shape_error"] is None
    json.dumps(result, allow_nan=False)
    return {"status": "passed", "tests": ["known one-pixel shift", "zero tolerance equals 1-IoU",
            "tolerant residual never exceeds raw", "empty masks explicit", "JSON finite/null values"]}


def summarize(rows):
    summaries = []
    keys = ("shape_error", "tolerant_shape_error", "boundary_p95_px", "boundary_mean_px",
            "signed_area_change_pct_vs_template", "segmentation_iou_visible_truth")
    for split in ("development", "heldout"):
        for group in GROUPS:
            selected = [r for r in rows if r["split"] == split and r["group"] == group]
            summary = {"split": split, "group": group, "count": len(selected),
                       "segmentation_valid_count": sum(r["segmentation_valid"] for r in selected),
                       "orange_possible_occlusion_count": sum(r["orange_possible_occlusion"] for r in selected)}
            for key in keys:
                values = np.array([r[key] for r in selected if r.get(key) is not None], dtype=float)
                summary[key] = ({"min": float(values.min()), "median": float(np.median(values)),
                                 "p95": float(np.percentile(values, 95)), "max": float(values.max())} if len(values) else None)
            baseline = {r["pose_index"]: r for r in rows if r["split"] == split and r["group"] == "rigid_pose"}
            summary["paired_delta_vs_rigid_pose"] = {}
            for key in ("shape_error", "tolerant_shape_error", "boundary_p95_px"):
                deltas = np.array([r[key] - baseline[r["pose_index"]][key] for r in selected if r.get(key) is not None and baseline[r["pose_index"]].get(key) is not None])
                summary["paired_delta_vs_rigid_pose"][key] = ({"median": float(np.median(deltas)),
                        "min": float(deltas.min()), "max": float(deltas.max())} if len(deltas) else None)
            summaries.append(summary)
    return summaries


def plot_results(rows, examples, output):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)
    colors = ["#2b7a91"] * 3 + ["#945caf"] * 3 + ["#ca7936"] * 2
    for ax, key, ylabel in ((axes[0, 0], "shape_error", "1 - IoU"),
                            (axes[0, 1], "tolerant_shape_error", "1-pixel-tolerant discrepancy / union"),
                            (axes[1, 0], "boundary_p95_px", "Symmetric boundary distance, p95 (px)"),
                            (axes[1, 1], "signed_area_change_pct_vs_template", "Visible area minus fitted area (%)")):
        groups = [[r[key] for r in rows if r["split"] == "heldout" and r["group"] == g and r.get(key) is not None] for g in GROUPS]
        boxes = ax.boxplot(groups, patch_artist=True, widths=.55, showfliers=True)
        for patch, color in zip(boxes["boxes"], colors):
            patch.set_facecolor(color)
            patch.set_alpha(.6)
        ax.set_xticks(range(1, len(GROUPS) + 1), [LABELS[g].replace(" / ", "\n").replace(" + ", "\n+") for g in GROUPS], rotation=35, ha="right", fontsize=8)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=.25)
        if "area" not in key:
            ax.set_ylim(bottom=0)
    fig.suptitle("Held-out synthetic 128px images; fixed ~33px T; no classification threshold\nPose is refitted, template dimensions are fixed from one separate clean reference", fontsize=12)
    fig.savefig(output / "heldout_metrics.png", dpi=170)
    plt.close(fig)

    # A shared crop contains every illustrated foreground and fitted boundary,
    # including the expanded bar. It never crops a deformation out of view.
    gallery_support = np.logical_or.reduce([item[1] | item[2] for item in examples.values()])
    support_y, support_x = np.nonzero(gallery_support)
    left, right = max(0, support_x.min() - 6), min(SIZE - 1, support_x.max() + 6)
    top, bottom = max(0, support_y.min() - 6), min(SIZE - 1, support_y.max() + 6)
    fig, axes = plt.subplots(3, len(GROUPS), figsize=(20, 8.2), constrained_layout=True)
    for column, group in enumerate(GROUPS):
        rgb, mask, fitted, row = examples[group]
        axes[0, column].imshow(rgb)
        axes[1, column].imshow(rgb)
        axes[1, column].contour(mask, levels=[.5], colors=["#23d783"], linewidths=1)
        axes[1, column].contour(fitted, levels=[.5], colors=["#ffe24d"], linewidths=1)
        difference = np.zeros((*mask.shape, 3), dtype=np.uint8)
        difference[mask & fitted] = (100, 100, 100)
        difference[mask & ~fitted] = (40, 195, 255)
        difference[fitted & ~mask] = (255, 85, 85)
        axes[2, column].imshow(difference)
        axes[0, column].set_title(LABELS[group].replace(" / ", "\n").replace(" + ", "\n+"), fontsize=10)
        axes[2, column].set_xlabel(f"raw {row['shape_error']:.3f}\ntol {row['tolerant_shape_error']:.3f}\np95 {row['boundary_p95_px']:.2f}px", fontsize=9)
        for ax in axes[:, column]:
            ax.set_xlim(left, right)
            ax.set_ylim(bottom, top)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel("Original RGB")
    axes[1, 0].set_ylabel("Green segmentation\nYellow fixed fit")
    axes[2, 0].set_ylabel("Blue: excess\nRed: missing")
    fig.suptitle("Same predeclared held-out pose index 0 across conditions (not selected by score)\nRigid occlusion can resemble a shape change; 1px tolerance also suppresses real subtle changes", fontsize=12)
    fig.savefig(output / "paired_gallery.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    parser.add_argument("--development-count", type=int, default=8)
    parser.add_argument("--heldout-count", type=int, default=16)
    args = parser.parse_args()
    if args.development_count < 1 or args.heldout_count < 1:
        raise ValueError("Both splits need at least one pose")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "examples").mkdir()
    (output / "source_snapshot").mkdir()
    started = time.perf_counter()
    source_paths = [Path(__file__).resolve(), ROOT / "shape_analysis/geometry.py",
                    ROOT / "shape_analysis/segmentation.py", ROOT / "shape_analysis/metrics_v2.py"]
    for source in source_paths:
        (output / "source_snapshot" / source.name).write_bytes(source.read_bytes())
    checks = metric_unit_checks()
    reference_spec = {"id": "separate_reference", "group": "rigid_pose", "cx": 63.35, "cy": 66.2,
                      "angle_deg": 0., "noise_seed": 106604}
    reference_rgb, _, _, _ = render_case(reference_spec)
    reference_segment = segment_t(reference_rgb)
    template, reference_pose = calibrate_template(reference_segment["mask"])
    save_rgb(output / "reference.png", reference_rgb)
    specs = build_specs(args.development_count, args.heldout_count)
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "image_shape": [SIZE, SIZE],
        "supersample": SUPERSAMPLE, "true_dimensions": TRUE_TEMPLATE, "calibrated_dimensions": asdict(template),
        "reference": reference_spec, "reference_iou": reference_pose["iou"],
        "segmentation_config": asdict(ColorConfig()), "metric_tolerance_px": 1., "normalization_length_px": 33.,
        "split_seeds": {"development": 2026092201, "heldout": 2026092202},
        "threshold_tuning": "none; splits and rendering variants fixed before running",
        "scope": "Synthetic image-space confound experiment only; no labeled world-model evaluation",
        "palette": {"T_RGB": [166, 90, 108], "table_RGB": [169, 157, 132],
                    "note": "Illustrative palette chosen from the prior model initial image; no measured camera/renderer calibration"},
        "noise_std_rgb": .7, "clean_blur_sigma_px": .25, "blur_variant_sigma_px": 1.,
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths},
        "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "scipy": scipy.__version__},
        "cases": specs, "metric_checks": checks}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    rows, examples, rgbs, segment_masks, fitted_masks, truth_masks, visible_truth_masks, occluder_masks = [], {}, [], [], [], [], [], []
    for index, spec in enumerate(specs):
        rgb, true_full, true_visible, true_occluder = render_case(spec)
        segmentation = segment_t(rgb)
        fitted = fit_pose(segmentation["mask"], template) if segmentation["valid"] else None
        fitted_mask = fitted["mask"] if fitted else np.zeros((SIZE, SIZE), bool)
        contact = contact_flags(rgb, fitted_mask)
        metrics = measure_shape(segmentation["mask"], fitted_mask, tolerance_px=1.,
                    normalization_length_px=33., reference_area_px=reference_segment["area"],
                    possible_occlusion=contact["possible_occlusion"], segmentation_flags=segmentation["flags"])
        truth_union = int((true_visible | segmentation["mask"]).sum())
        row = {**spec, **metrics, "segmentation_valid": bool(segmentation["valid"]),
               "component_fraction": segmentation["component_fraction"],
               "orange_possible_occlusion": contact["possible_occlusion"],
               "orange_overlap_pixels": contact["orange_overlap_pixels"],
               "true_full_area_px": int(true_full.sum()), "true_visible_area_px": int(true_visible.sum()),
               "true_occluded_T_fraction": float((true_full & true_occluder).sum() / true_full.sum()),
               "segmentation_iou_visible_truth": float((true_visible & segmentation["mask"]).sum() / truth_union),
               "fit_cx": fitted["cx"] if fitted else None, "fit_cy": fitted["cy"] if fitted else None,
               "fit_angle_deg": fitted["angle_deg"] if fitted else None}
        rows.append(row)
        rgbs.append(rgb)
        segment_masks.append(segmentation["mask"])
        fitted_masks.append(fitted_mask)
        truth_masks.append(true_full)
        visible_truth_masks.append(true_visible)
        occluder_masks.append(true_occluder)
        if spec["split"] == "heldout" and spec["pose_index"] == 0:
            examples[spec["group"]] = (rgb, segmentation["mask"], fitted_mask, row)
            save_rgb(output / "examples" / (spec["group"] + ".png"), rgb)
        if (index + 1) % 8 == 0:
            print(f"{index + 1}/{len(specs)} cases; {time.perf_counter() - started:.1f}s", flush=True)
    summaries = summarize(rows)
    report = {"scope": manifest["scope"], "summaries": summaries, "case_count": len(rows),
              "calibrated_template": asdict(template), "metric_checks": checks,
              "elapsed_seconds": time.perf_counter() - started,
              "source_unchanged_during_run": all(hashlib.sha256(p.read_bytes()).hexdigest() == manifest["source_sha256"][str(p.relative_to(ROOT))] for p in source_paths)}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "metrics.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "review_flags": ";".join(row["review_flags"])})
    np.savez_compressed(output / "cases.npz", rgb=np.stack(rgbs), segmented=np.stack(segment_masks),
                        fitted=np.stack(fitted_masks), true_full=np.stack(truth_masks),
                        true_visible=np.stack(visible_truth_masks), true_occluder=np.stack(occluder_masks),
                        ids=np.asarray([r["id"] for r in rows]))
    plot_results(rows, examples, output)
    print(json.dumps({"output": str(output), "case_count": len(rows), "elapsed_seconds": report["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
