"""Predeclared 32-image development-only calibration ablation; CPU, no training."""
from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shape_analysis.geometry import calibrate_template
from shape_analysis.metrics_v2 import measure_shape

OUTPUT = Path(__file__).parent / "results"
INPUT = ROOT / "experiments/native_shape_benchmark/results_verified"
POSES = (0, 1, 2, 3)
GROUPS = ("rigid_pose", "rigid_color_brightness", "rigid_blur", "deform_stem_15pct",
          "deform_bar_30pct", "deform_bend_4px", "occlusion_orange", "occlusion_gray")
DIMENSIONS = ("width", "height", "bar_height", "stem_width")


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def save_rgb(path, image):
    success, encoded = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert success
    encoded.tofile(str(path))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "source_snapshot").mkdir()
    (OUTPUT / "raw_images").mkdir()
    manifest = json.loads((INPUT / "manifest.json").read_text(encoding="utf-8"))
    specs = [case for case in manifest["cases"] if case["split"] == "development" and case["pose_index"] in POSES]
    assert len(specs) == 32
    assert all({case["group"] for case in specs if case["pose_index"] == pose} == set(GROUPS) for pose in POSES)
    source_paths = [Path(__file__), ROOT / "shape_analysis/geometry.py", ROOT / "shape_analysis/metrics_v2.py"]
    sources = {str(path.relative_to(ROOT)): digest(path) for path in source_paths}
    for path in source_paths:
        (OUTPUT / "source_snapshot" / path.name).write_bytes(path.read_bytes())
    input_hashes = {name: digest(INPUT / name) for name in ("manifest.json", "metrics.json", "cases.npz")}
    declaration = {
        "created_utc_before_fitting": datetime.now(timezone.utc).isoformat(),
        "selection": "Exactly development pose_index 0,1,2,3 and all eight conditions; selected before fitting results.",
        "case_count": 32, "case_ids": [case["id"] for case in specs], "case_specs": specs,
        "input_directory": str(INPUT.relative_to(ROOT)), "input_sha256": input_hashes,
        "source_sha256": sources, "fixed_dimensions": manifest["calibrated_dimensions"],
        "procedure": "Use existing segmented masks unchanged. Compare archived fixed-size rigid-fit residual with a fresh seven-parameter calibrate_template fit per image. No truth-mask or shape-label initialization.",
        "optimization_limit": "The existing calibration optimizer is local and is not guaranteed to outperform the archived fixed-size fit. Raw calibration outcomes are retained, including worse fits.",
        "scope": "Small synthetic development ablation only; no heldout evaluation, learned model, physical deformation labels, or classifier performance.",
    }
    dump(OUTPUT / "predeclared_selection.json", declaration)
    data = np.load(INPUT / "cases.npz")
    indices = {str(value): index for index, value in enumerate(data["ids"])}
    archived = {row["id"]: row for row in json.loads((INPUT / "metrics.json").read_text(encoding="utf-8"))}
    rows, flex_masks, flexible_vertices = [], [], []
    started = time.perf_counter()
    for case in specs:
        case_id = case["id"]
        index = indices[case_id]
        observed = data["segmented"][index]
        fixed_mask = data["fitted"][index]
        original = archived[case_id]
        fixed_error = 1. - (observed & fixed_mask).sum() / (observed | fixed_mask).sum()
        assert abs(fixed_error - original["shape_error"]) < 1e-12
        before = time.perf_counter()
        template, pose = calibrate_template(observed)
        metrics = measure_shape(observed, pose["mask"], normalization_length_px=33.)
        row = {"id": case_id, "pose_index": case["pose_index"], "group": case["group"],
               "fixed_shape_error": original["shape_error"], "flexible_shape_error": metrics["shape_error"],
               "fixed_tolerant_shape_error": original["tolerant_shape_error"],
               "flexible_tolerant_shape_error": metrics["tolerant_shape_error"],
               "fixed_boundary_p95_px": original["boundary_p95_px"],
               "flexible_boundary_p95_px": metrics["boundary_p95_px"],
               "residual_reduction": original["shape_error"] - metrics["shape_error"],
               "reduction_fraction": (original["shape_error"] - metrics["shape_error"]) / original["shape_error"] if original["shape_error"] else None,
               "calibration_seconds": time.perf_counter() - before,
               "fit_cx": pose["cx"], "fit_cy": pose["cy"], "fit_angle_deg": pose["angle_deg"],
               "true_occluded_T_fraction": original["true_occluded_T_fraction"],
               "dimension_family_can_represent_true_shape": case["group"] != "deform_bend_4px"}
        truth = dict(manifest["true_dimensions"])
        if case["group"] == "deform_stem_15pct":
            truth["stem_width"] *= 1.15
        elif case["group"] == "deform_bar_30pct":
            truth["width"] *= 1.30
        for name, value in asdict(template).items():
            row["estimated_" + name] = value
            row[name + "_pct_vs_reference"] = 100. * (value / manifest["calibrated_dimensions"][name] - 1.)
            row[name + "_error_pct_vs_render_parameter"] = 100. * (value / truth[name] - 1.) if row["dimension_family_can_represent_true_shape"] else None
        rows.append(row)
        flex_masks.append(pose["mask"])
        flexible_vertices.append(pose["vertices"])
        save_rgb(OUTPUT / "raw_images" / (case_id + ".png"), data["rgb"][index])
        print(f"{len(rows)}/32 {case_id}: fixed={row['fixed_shape_error']:.4f}, flexible={row['flexible_shape_error']:.4f}", flush=True)
    baseline = {row["pose_index"]: row for row in rows if row["group"] == "rigid_pose"}
    for row in rows:
        rigid = baseline[row["pose_index"]]
        row["fixed_paired_delta_vs_rigid"] = row["fixed_shape_error"] - rigid["fixed_shape_error"]
        row["flexible_paired_delta_vs_rigid"] = row["flexible_shape_error"] - rigid["flexible_shape_error"]
        for name in DIMENSIONS:
            row[name + "_paired_pct_vs_rigid_estimate"] = 100. * (row["estimated_" + name] / rigid["estimated_" + name] - 1.)
    dump(OUTPUT / "measurements.json", rows)
    with (OUTPUT / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUTPUT / "flexible_fits.npz", ids=np.array([row["id"] for row in rows]),
                        fitted_masks=np.stack(flex_masks), vertices=np.stack(flexible_vertices))
    summaries = []
    keys = ("fixed_shape_error", "flexible_shape_error", "residual_reduction", "reduction_fraction",
            "fixed_paired_delta_vs_rigid", "flexible_paired_delta_vs_rigid",
            *(name + "_pct_vs_reference" for name in DIMENSIONS),
            *(name + "_paired_pct_vs_rigid_estimate" for name in DIMENSIONS))
    for group in GROUPS:
        selected = [row for row in rows if row["group"] == group]
        result = {"group": group, "n": len(selected)}
        for key in keys:
            values = np.asarray([row[key] for row in selected if row[key] is not None])
            result[key] = {"min": float(values.min()), "median": float(np.median(values)), "max": float(values.max())}
        summaries.append(result)
    summary = {"case_count": len(rows), "independent_pose_count": len(POSES), "groups": summaries,
               "elapsed_seconds": time.perf_counter() - started,
               "flexible_fit_worse_count": sum(row["residual_reduction"] < -1e-12 for row in rows),
               "inputs_unchanged": all(digest(INPUT / name) == expected for name, expected in input_hashes.items()),
               "code_unchanged_during_run": all(digest(ROOT / name) == expected for name, expected in sources.items()),
               "scope": declaration["scope"], "optimization_limit": declaration["optimization_limit"]}
    dump(OUTPUT / "summary.json", summary)
    plot(rows, data, indices, flex_masks)
    write_note(summary)
    print(json.dumps({"output": str(OUTPUT), "seconds": summary["elapsed_seconds"], "case_count": len(rows)}), flush=True)


def plot(rows, data, indices, flex_masks):
    labels = ["Rigid", "Color / light", "Blur", "Stem +15%", "Bar +30%", "Bent stem", "Orange cover", "Gray cover"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    for index, group in enumerate(GROUPS):
        selected = [row for row in rows if row["group"] == group]
        for row in selected:
            axes[0].plot([index - .14, index + .14], [row["fixed_shape_error"], row["flexible_shape_error"]], color="#a8b0b5", linewidth=.7)
        axes[0].scatter(np.full(4, index - .14), [row["fixed_shape_error"] for row in selected], color="#237e9a", label="Fixed dimensions" if index == 0 else None)
        axes[0].scatter(np.full(4, index + .14), [row["flexible_shape_error"] for row in selected], color="#ba6d27", label="Refit dimensions per image" if index == 0 else None)
    for dimension, color, offset in (("width", "#297e97", -.16), ("stem_width", "#a25b97", .16)):
        medians = [np.median([row[dimension + "_paired_pct_vs_rigid_estimate"] for row in rows if row["group"] == group]) for group in GROUPS]
        axes[1].bar(np.arange(8) + offset, medians, width=.30, label=dimension, color=color)
    axes[0].set_ylabel("1 - IoU (lower residual is not proof of stable shape)")
    axes[0].set_ylim(bottom=0)
    axes[1].set_ylabel("Median estimated dimension change\nvs same-pose rigid control (%)")
    axes[1].axhline(0, color="#777", linewidth=.7)
    for axis in axes:
        axis.set_xticks(range(8), labels, rotation=38, ha="right")
        axis.legend(fontsize=8)
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Predeclared synthetic development subset: 4 poses × 8 conditions\nNo held-out evaluation; all raw optimizer outcomes retained", fontsize=11)
    fig.savefig(OUTPUT / "fixed_vs_flexible.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 8, figsize=(16, 4.8), constrained_layout=True)
    for column, group in enumerate(GROUPS):
        row_index = next(i for i, row in enumerate(rows) if row["pose_index"] == 0 and row["group"] == group)
        row = rows[row_index]
        source_index = indices[row["id"]]
        rgb = data["rgb"][source_index]
        for axis, mask, method in ((axes[0, column], data["fitted"][source_index], "Fixed"),
                                    (axes[1, column], flex_masks[row_index], "Flexible")):
            axis.imshow(rgb)
            axis.contour(mask.astype(float), [.5], colors=["#f6e355"], linewidths=.8)
            axis.set_xlim(27, 89)
            axis.set_ylim(99, 35)
            axis.set_xticks([])
            axis.set_yticks([])
            key = "fixed_shape_error" if method == "Fixed" else "flexible_shape_error"
            axis.set_title(f"{method}: {row[key]:.3f}", fontsize=9)
        axes[0, column].set_xlabel(labels[column], fontsize=9)
    fig.suptitle("Same predeclared pose (index 0): yellow fitted contour; original images unchanged", fontsize=12)
    fig.savefig(OUTPUT / "same_pose_gallery.png", dpi=160)
    plt.close(fig)


def write_note(summary):
    lines = ["# 每帧重新估计模板尺寸的消融", "", "固定选择 development 的 pose_index 0–3，覆盖全部八种条件，共 32 张图、4 个独立姿态；拟合前已写入 predeclared_selection.json。分割和原图全部沿用已存档结果。", "", "| 条件 | 固定尺寸残差中位数 | 每帧调尺寸残差中位数 | 宽度变化中位数¹ | 茎宽变化中位数¹ |", "|---|---:|---:|---:|---:|"]
    for group in summary["groups"]:
        lines.append(f"| {group['group']} | {group['fixed_shape_error']['median']:.4f} | {group['flexible_shape_error']['median']:.4f} | {group['width_paired_pct_vs_rigid_estimate']['median']:+.1f}% | {group['stem_width_paired_pct_vs_rigid_estimate']['median']:+.1f}% |")
    lines += ["", "¹ 相对于同姿态 rigid_pose 控制图的尺寸估计，不是物理尺寸标定。", "", "改变 T 的横条宽度或茎宽仍然属于可调尺寸 T 模型族。每帧重新估计尺寸可以把这类真实合成形变吸收到模板参数里，因此较低的拟合残差不能单独作为形状保持稳定的证据。尺寸参数可以作为第二组测量，但必须同时检查颜色分割、模糊和遮挡引入的偏差。", "", f"保留全部优化结果：其中 {summary['flexible_fit_worse_count']} / 32 张的重新校准残差反而更高。这是现有局部优化器的结果，不声称求得全局最优；没有事后删掉这些样本。", "", "本实验只说明选定合成条件下的测量行为。样本选择后未看 heldout，不提供分类准确率或推广性能，不把拟合尺寸当作被遮挡部分的真值。弯曲的茎不属于标准刚性 T 参数族，其尺寸误差没有按正确模型估计解释。", "", "输入与代码 SHA、原图 PNG、逐例 JSON/CSV、拟合掩码和代码快照均保留在 results/。"]
    (OUTPUT / "NOTE_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
