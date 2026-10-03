"""Observed-contour corners: exploratory reuse plus an untouched fresh pose seed."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from shape_analysis.corners import detect_contour_corners
from shape_analysis.segmentation import segment_t
from .run_benchmark import GROUPS, LABELS, ROOT, TRUE_TEMPLATE, render_case, save_rgb


def true_vertices(spec):
    """Independent continuous shape boundary; never used by the detector."""
    w, h, b, s = (TRUE_TEMPLATE[k] for k in ("width", "height", "bar_height", "stem_width"))
    if spec["group"] == "deform_bar_30pct":
        w *= 1.3
    if spec["group"] == "deform_stem_15pct":
        s *= 1.15
    bend = 4 if spec["group"] == "deform_bend_4px" else 0
    points = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, -h/2+b], [s/2, -h/2+b],
                       [s/2+bend, h/2], [-s/2+bend, h/2], [-s/2, -h/2+b], [-w/2, -h/2+b]])
    theta = np.deg2rad(spec["angle_deg"])
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    return points @ rotation.T + [spec["cx"], spec["cy"]]


def reserved_specs(count=8):
    rng = np.random.default_rng(2026092203)
    specs = []
    for index in range(count):
        shared = {"split": "fresh_confirmation", "pose_index": index,
                  "cx": float(rng.uniform(54, 74)), "cy": float(rng.uniform(55, 74)),
                  "angle_deg": float(rng.uniform(-180, 180)), "hue_shift": int(rng.integers(-3, 4)),
                  "saturation_scale": float(rng.uniform(.65, 1.15)), "brightness": float(rng.uniform(.75, 1.2)),
                  "noise_seed": int(rng.integers(0, 2**31))}
        for group in GROUPS:
            specs.append({**shared, "group": group, "id": f"fresh_confirmation_{index:02d}_{group}"})
    return specs


def unit_checks():
    # Separate rectangle construction; no fitting/rasterization library involved.
    t = np.zeros((100, 100), np.uint8)
    t[20:30, 20:80] = 1
    t[30:85, 44:56] = 1
    result = detect_contour_corners(t)
    assert result["corner_count"] == 8 and result["concave_count"] == 2
    rectangle = np.zeros((60, 60), bool)
    rectangle[12:45, 10:50] = True
    result = detect_contour_corners(rectangle)
    assert result["corner_count"] == 4 and result["concave_count"] == 0
    assert not result["has_8_vertices_2_concave"]
    assert detect_contour_corners(np.zeros((16, 16), bool))["corner_count"] == 0
    holed = rectangle.copy()
    holed[22:26, 22:26] = False
    assert detect_contour_corners(holed)["hole_count"] == 1
    return {"status": "passed", "cases": ["upright T8/2", "rectangle4/0", "empty", "hole reported"]}


def evaluate(rgb, mask, spec):
    result = detect_contour_corners(mask, epsilon_fraction=.01)
    detected = result["vertices"]
    ground_truth = true_vertices(spec)
    row = {**spec, **{k: v for k, v in result.items() if k != "vertices"},
           "matched_8_corner_mean_px": None, "matched_8_corner_max_px": None,
           "corner_set_chamfer_px": None}
    if len(detected):
        distances = cdist(detected, ground_truth)
        row["corner_set_chamfer_px"] = float((distances.min(axis=1).mean() + distances.min(axis=0).mean()) / 2)
        if len(detected) == 8:
            r, c = linear_sum_assignment(distances)
            row["matched_8_corner_mean_px"] = float(distances[r, c].mean())
            row["matched_8_corner_max_px"] = float(distances[r, c].max())
    row["vertices"] = detected.tolist()
    return row, detected, ground_truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "results_verified")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "corner_results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fresh = reserved_specs()
    sources = [Path(__file__).resolve(), ROOT / "shape_analysis/corners.py", ROOT / "shape_analysis/segmentation.py",
               ROOT / "experiments/native_shape_benchmark/run_benchmark.py"]
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "epsilon_fraction": .01,
                "scope": "Independent observed contour simplification, no template corners/no forced vertex count",
                "existing_cases_status": "exploratory reuse of already inspected development/heldout renderer cases",
                "fresh_cases_status": "seed2026092203 reserved before evaluating corner detector,8 new poses x8conditions",
                "parameter_selection": "fixed epsilon .01 perimeter specified before corner outcomes; no tuning",
                "fresh_specs": fresh, "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
                "checks": unit_checks()}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (output / "source_snapshot").mkdir()
    for source in sources:
        (output / "source_snapshot" / source.name).write_bytes(source.read_bytes())
    cases = np.load(args.source / "cases.npz")
    prior_rows = json.loads((args.source / "metrics.json").read_text(encoding="utf-8"))
    rows, examples = [], {}
    for index, prior in enumerate(prior_rows):
        spec = {key: prior[key] for key in ("id", "group", "split", "pose_index", "cx", "cy", "angle_deg", "hue_shift", "saturation_scale", "brightness", "noise_seed")}
        row, _, _ = evaluate(cases["rgb"][index], cases["segmented"][index], spec)
        rows.append(row)
    fresh_rgb, fresh_masks = [], []
    for spec in fresh:
        rgb, _, _, _ = render_case(spec)
        mask = segment_t(rgb)["mask"]
        row, detected, truth = evaluate(rgb, mask, spec)
        rows.append(row)
        fresh_rgb.append(rgb)
        fresh_masks.append(mask)
        if spec["pose_index"] == 0:
            examples[spec["group"]] = (rgb, mask, detected, truth, row)
    summaries = []
    for split in ("development", "heldout", "fresh_confirmation"):
        for group in GROUPS:
            selected = [r for r in rows if r["split"] == split and r["group"] == group]
            matched = [r["matched_8_corner_mean_px"] for r in selected if r["matched_8_corner_mean_px"] is not None]
            summaries.append({"split": split, "group": group, "count": len(selected),
                "eight_vertices_two_concave_count": sum(r["has_8_vertices_2_concave"] for r in selected),
                "corner_count_histogram": dict(Counter(r["corner_count"] for r in selected)),
                "concave_count_histogram": dict(Counter(r["concave_count"] for r in selected)),
                "median_matched_8_corner_mean_px": float(np.median(matched)) if matched else None,
                "median_right_angle_deviation_deg": float(np.median([r["right_angle_deviation_mean_deg"] for r in selected]))})
    summary = {"summaries": summaries, "checks": manifest["checks"], "total_images": len(rows),
               "fresh_confirmation_pose_groups": 8, "existing_analysis_exploratory": True,
               "source_unchanged": all(hashlib.sha256(p.read_bytes()).hexdigest() == manifest["source_sha256"][str(p.relative_to(ROOT))] for p in sources)}
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    (output / "corners.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "corners.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, list) else value for key, value in row.items()})
    np.savez_compressed(output / "fresh_cases.npz", rgb=np.stack(fresh_rgb), segmented=np.stack(fresh_masks),
                        ids=np.array([r["id"] for r in fresh]))
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), constrained_layout=True)
    for ax, group in zip(axes.ravel(), GROUPS):
        rgb, mask, detected, truth, row = examples[group]
        ax.imshow(rgb)
        ax.contour(mask, levels=[.5], colors=["#19d985"], linewidths=1)
        if len(detected):
            ax.plot(*np.vstack([detected, detected[0]]).T, "o-", color="#63e7ff", markersize=4, linewidth=1)
            for index, point in enumerate(detected):
                ax.text(*point, str(index + 1), fontsize=8, color="white")
        ax.scatter(truth[:, 0], truth[:, 1], marker="x", color="#ffda50", s=35)
        ax.set_xlim(34, 95)
        ax.set_ylim(100, 36)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{LABELS[group]}\n{row['corner_count']} observed vertices, {row['concave_count']} concave", fontsize=9)
    fig.suptitle("New reserved pose0: cyan = observed simplified contour; yellow x = known full-shape corners\nNo vertex count or missing corner is forced; occluded full-shape corners need not be observable", fontsize=11)
    fig.savefig(output / "observed_corners_gallery.png", dpi=170)
    plt.close(fig)
    for s in summaries:
        if s["split"] == "fresh_confirmation":
            print(s, flush=True)
    print("Saved " + str(output), flush=True)


if __name__ == "__main__":
    main()
