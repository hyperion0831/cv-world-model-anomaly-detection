"""Exploratory HSV sensitivity; fixed geometry/pose first, limited pose refits.

No threshold is selected, tuned, or installed into the main analyzer by this
experiment. It reuses previously inspected synthetic RGB cases explicitly.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shape_analysis.geometry import TTemplate, fit_pose
from shape_analysis.metrics_v2 import measure_shape
from shape_analysis.segmentation import ColorConfig, segment_t
from .run_benchmark import GROUPS, LABELS, ROOT

S_LEVELS, V_LEVELS = (30, 45, 60, 75, 90), (35, 45)
REFIT_POSES = {("development", 0), ("development", 3), ("heldout", 2), ("heldout", 7)}
REFIT_GROUPS = {"rigid_pose", "rigid_color_brightness", "rigid_blur", "deform_stem_15pct"}
REFIT_S_LEVELS = {30, 45, 75, 90}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent / "results_verified")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "threshold_results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "source_snapshot").mkdir()
    sources = [Path(__file__).resolve(), ROOT / "shape_analysis/geometry.py", ROOT / "shape_analysis/segmentation.py", ROOT / "shape_analysis/metrics_v2.py"]
    source_manifest = json.loads((args.source / "manifest.json").read_text(encoding="utf-8"))
    template = TTemplate(**source_manifest["calibrated_dimensions"])
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Exploratory sensitivity on previously inspected synthetic RGB; no threshold selected or changed",
        "source_dataset": str(args.source.resolve()), "source_manifest_sha256": hashlib.sha256((args.source / "manifest.json").read_bytes()).hexdigest(),
        "Smin": S_LEVELS, "Vmin": V_LEVELS, "Hrange": [140, 179], "template_fixed": asdict(template),
        "fixed_pose_method": "reuse original default-S45/V45 best rigid pose/template raster for each case",
        "refit_subset": {"poses": sorted(REFIT_POSES), "groups": sorted(REFIT_GROUPS), "Smin": sorted(REFIT_S_LEVELS), "Vmin": 45},
        "refit_method": "same fixed dimensions, fit_pose(initial_pose=original pose)",
        "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in sources:
        (output / "source_snapshot" / path.name).write_bytes(path.read_bytes())
    data = np.load(args.source / "cases.npz")
    base_rows = json.loads((args.source / "metrics.json").read_text(encoding="utf-8"))
    rows = []
    for index, base in enumerate(base_rows):
        rgb, fitted_mask = data["rgb"][index], data["fitted"][index]
        for s_min in S_LEVELS:
            for v_min in V_LEVELS:
                segmentation = segment_t(rgb, ColorConfig(saturation_min=s_min, value_min=v_min))
                measured = measure_shape(segmentation["mask"], fitted_mask, normalization_length_px=33.)
                selected = ((base["split"], base["pose_index"]) in REFIT_POSES
                    and base["group"] in REFIT_GROUPS and s_min in REFIT_S_LEVELS and v_min == 45)
                refitted_error = None
                if selected and segmentation["valid"]:
                    initial = {"cx": base["fit_cx"], "cy": base["fit_cy"], "angle_deg": base["fit_angle_deg"]}
                    fitted = fit_pose(segmentation["mask"], template, initial)
                    refitted_error = float(1 - fitted["iou"])
                    assert refitted_error <= measured["shape_error"] + 1e-9
                row = {"id": base["id"], "split": base["split"], "pose_index": base["pose_index"], "group": base["group"],
                       "s_min": s_min, "v_min": v_min, "segmentation_valid": bool(segmentation["valid"]),
                       "area_px": segmentation["area"], "area_delta_px_vs_default": segmentation["area"] - base["observed_area_px"],
                       "area_delta_pct_vs_default": float(100 * (segmentation["area"] / base["observed_area_px"] - 1)),
                       "raw_error_fixed_pose": measured["shape_error"], "tolerant_error_fixed_pose": measured["tolerant_shape_error"],
                       "raw_error_change_vs_default": measured["shape_error"] - base["shape_error"],
                       "refit_selected": selected, "raw_error_refitted": refitted_error,
                       "review_flags": segmentation["flags"]}
                if s_min == 45 and v_min == 45:
                    assert row["area_delta_px_vs_default"] == 0
                    assert abs(row["raw_error_change_vs_default"]) < 1e-12
                rows.append(row)
        if (index + 1) % 32 == 0:
            print(f"{index + 1}/{len(base_rows)} source cases", flush=True)
    summaries = []
    for group in GROUPS:
        for s_min in S_LEVELS:
            for v_min in V_LEVELS:
                selected = [r for r in rows if r["group"] == group and r["s_min"] == s_min and r["v_min"] == v_min]
                valid = [r for r in selected if r["segmentation_valid"]]
                refitted = [r for r in selected if r["raw_error_refitted"] is not None]
                summaries.append({"group": group, "s_min": s_min, "v_min": v_min, "count": len(selected),
                    "valid_count": len(valid), "missing_or_invalid_count": len(selected) - len(valid),
                    "median_area_delta_pct_vs_default": float(np.median([r["area_delta_pct_vs_default"] for r in selected])),
                    "median_raw_error_fixed_pose_all": float(np.median([r["raw_error_fixed_pose"] for r in selected])),
                    "median_raw_error_fixed_pose_valid_only": float(np.median([r["raw_error_fixed_pose"] for r in valid])) if valid else None,
                    "max_abs_raw_error_change_vs_default": float(np.max(np.abs([r["raw_error_change_vs_default"] for r in selected]))),
                    "refit_valid_count": len(refitted),
                    "median_refit_error_reduction": float(np.median([r["raw_error_fixed_pose"] - r["raw_error_refitted"] for r in refitted])) if refitted else None})
    v_matches = []
    for index in range(0, len(rows), 2):
        a, b = rows[index:index + 2]
        v_matches.append(a["area_px"] == b["area_px"] and a["raw_error_fixed_pose"] == b["raw_error_fixed_pose"])
    report = {"scope": manifest["scope"], "summaries": summaries, "measurement_count": len(rows),
              "source_images": len(base_rows), "pose_groups": 24,
              "V35_and_V45_identical_all_cases": all(v_matches), "selected_refit_count": sum(r["refit_selected"] for r in rows),
              "valid_refit_count": sum(r["raw_error_refitted"] is not None for r in rows),
              "source_unchanged": all(hashlib.sha256(p.read_bytes()).hexdigest() == manifest["source_sha256"][str(p.relative_to(ROOT))] for p in sources)}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    (output / "measurements.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "review_flags": ";".join(row["review_flags"])})
    fig, axes = plt.subplots(1, 3, figsize=(16, 6), constrained_layout=True)
    for group in GROUPS:
        values = [next(s for s in summaries if s["group"] == group and s["s_min"] == level and s["v_min"] == 45) for level in S_LEVELS]
        for ax, key in zip(axes, ("median_raw_error_fixed_pose_all", "median_area_delta_pct_vs_default", "valid_count")):
            ax.plot(S_LEVELS, [v[key] for v in values], "o-", label=LABELS[group], alpha=.85, ms=4)
    for ax in axes:
        ax.set_xlabel("HSV saturation lower bound (Smin); Vmin=45")
        ax.set_xticks(S_LEVELS)
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Median 1-IoU at original fixed rigid pose")
    axes[1].set_ylabel("Median segmented-area change vs default (%)")
    axes[2].set_ylabel("Valid segmented masks / 24 pose groups")
    axes[2].set_ylim(0, 25)
    axes[2].legend(fontsize=8, loc="lower left")
    fig.suptitle("Exploratory reuse of 192 previously inspected images; thresholds varied, none selected\nSame template dimensions/pose isolate segmentation sensitivity; selected 64 comparisons also refit pose", fontsize=11)
    fig.savefig(output / "threshold_sensitivity.png", dpi=170)
    plt.close(fig)
    print(json.dumps({key: report[key] for key in ("measurement_count", "V35_and_V45_identical_all_cases", "selected_refit_count", "valid_refit_count", "source_unchanged")}, indent=2), flush=True)


if __name__ == "__main__":
    main()
