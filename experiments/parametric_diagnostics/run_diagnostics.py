"""Fresh paired synthetic test of predeclared template-parameter diagnostics."""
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
import scipy

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.native_shape_benchmark.run_benchmark import render_case
from shape_analysis.geometry import TTemplate, calibrate_template, fit_pose
from shape_analysis.segmentation import segment_t

OUTPUT = Path(__file__).parent / "results"
SEED, N_POSES = 2026092206, 8
GROUPS = ("rigid_pose", "rigid_color_brightness", "rigid_blur", "deform_stem_15pct",
          "deform_bar_30pct", "deform_bend_4px", "occlusion_orange", "occlusion_gray")
LABELS = ("Rigid", "Color / light", "Blur", "Stem +15%", "Bar +30%", "Bent stem", "Orange cover", "Gray cover")
DIMENSIONS = ("width", "height", "bar_height", "stem_width")
REFERENCE = {"width": 33., "height": 33., "bar_height": 8., "stem_width": 8.}
SCORES = ("dimension_l2_over_33", "rigid_model_gain", "fixed_shape_error", "flexible_shape_error", "paired_dimension_l2_over_33")


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_rgb(path, rgb):
    success, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert success
    encoded.tofile(str(path))


def specs():
    rng = np.random.default_rng(SEED)
    result = []
    for pose in range(N_POSES):
        shared = {"split": "fresh_parametric_confirmation", "pose_index": pose,
                  "cx": float(rng.uniform(54., 74.)), "cy": float(rng.uniform(55., 74.)),
                  "angle_deg": float(rng.uniform(-180., 180.)), "hue_shift": int(rng.integers(-3, 4)),
                  "saturation_scale": float(rng.uniform(.65, 1.15)), "brightness": float(rng.uniform(.75, 1.2)),
                  "noise_seed": int(rng.integers(0, 2**31))}
        result.extend({**shared, "group": group, "id": f"fresh_{pose:02d}_{group}"} for group in GROUPS)
    return result


def parameter_scores(dimensions):
    delta = np.array([dimensions[key] - REFERENCE[key] for key in DIMENSIONS])
    return float(np.linalg.norm(delta) / 33.)


def rank_auc(positive, negative):
    """Mann-Whitney AUC with half credit for exact ties; no fitted threshold."""
    positive, negative = np.asarray(positive), np.asarray(negative)
    differences = positive[:, None] - negative[None, :]
    return float(np.mean((differences > 0).astype(float) + .5 * (differences == 0)))


def main():
    OUTPUT.mkdir(parents=True, exist_ok=False)
    (OUTPUT / "source_snapshot").mkdir()
    (OUTPUT / "raw_images").mkdir()
    development = ROOT / "experiments/flexible_template_ablation/results/measurements.json"
    development_rows = json.loads(development.read_text(encoding="utf-8"))
    assert len(development_rows) == 32
    development_nuisance = []
    for row in development_rows:
        if row["group"].startswith("deform_"):
            continue
        dimensions = {name: row["estimated_" + name] for name in DIMENSIONS}
        development_nuisance.append({"id": row["id"], "group": row["group"],
                                    "dimension_l2_over_33": parameter_scores(dimensions),
                                    "rigid_model_gain": max(0., row["fixed_shape_error"] - row["flexible_shape_error"])})
    source_files = [Path(__file__), ROOT / "experiments/native_shape_benchmark/run_benchmark.py",
                    ROOT / "shape_analysis/geometry.py", ROOT / "shape_analysis/segmentation.py"]
    source_hashes = {str(path.relative_to(ROOT)): digest(path) for path in source_files}
    for path in source_files:
        (OUTPUT / "source_snapshot" / path.name).write_bytes(path.read_bytes())
    case_specs = specs()
    manifest = {
        "created_utc_before_rendering_or_fitting": datetime.now(timezone.utc).isoformat(),
        "fresh_seed": SEED, "pose_count": N_POSES, "case_count": len(case_specs), "cases": case_specs,
        "selection": "Eight new seed-defined poses and every existing condition; no image selected using outcomes.",
        "reference_dimensions": REFERENCE, "normalization_length_px": 33.,
        "prespecified_scores": {
            "dimension_l2_over_33": "sqrt(sum((estimated_dimension - reference_dimension)^2)) / 33",
            "rigid_model_gain": "max(0, fixed_shape_error - flexible_shape_error)",
            "raw_gap": "fixed_shape_error - flexible_shape_error; retain negative optimizer outcomes",
            "paired_dimension_l2_over_33": "sqrt(sum((estimated_dimension - same-pose rigid-control estimated_dimension)^2)) / 33",
        },
        "comparison_policy": "Report all five predetermined scores, group summaries, all four dimension deviations, and all optimization failures; do not select a best formula from results.",
        "auc_protocol": {"positive_groups": [group for group in GROUPS if group.startswith("deform_")],
                         "negative_groups": [group for group in GROUPS if not group.startswith("deform_")],
                         "scores": list(SCORES), "direction": "higher means stronger geometry-change evidence",
                         "interpretation": "Descriptive ranking of 24 versus 40 paired synthetic images; eight independent poses, no CI or threshold, no real-video performance claim."},
        "privileged_information": "Reference dimensions are known from this synthetic renderer. Same-pose rigid controls are synthetic counterfactuals unavailable for an arbitrary real frame. Real reference calibration has error.",
        "development_only_noise": {"path": str(development.relative_to(ROOT)), "sha256": digest(development),
                                   "all_prior_images": 32, "nuisance_images_used": len(development_nuisance),
                                   "independent_poses": 4, "role": "Separate nuisance distribution only; no thresholds or weights selected."},
        "source_sha256": source_hashes, "versions": {"numpy": np.__version__, "opencv": cv2.__version__, "scipy": scipy.__version__},
        "production": "No change to the fixed-template production pipeline, original benchmark, or original heldout results.",
    }
    dump(OUTPUT / "manifest.json", manifest)
    dump(OUTPUT / "development_nuisance_reference.json", development_nuisance)
    fixed_template = TTemplate(**REFERENCE)
    rows, rgbs, observed_masks, fixed_masks, flexible_masks, truth_masks, visible_masks = [], [], [], [], [], [], []
    started = time.perf_counter()
    for case in case_specs:
        rgb, truth, visible, _ = render_case(case)
        segmentation = segment_t(rgb)
        assert segmentation["valid"], f"Unexpected missing segmentation: {case['id']}"
        observed = segmentation["mask"]
        fixed = fit_pose(observed, fixed_template)
        dimensions, flexible = calibrate_template(observed)
        dimensions = asdict(dimensions)
        fixed_error, flexible_error = 1. - fixed["iou"], 1. - flexible["iou"]
        gap = fixed_error - flexible_error
        row = {**case, "is_known_geometric_change": case["group"].startswith("deform_"),
               "fixed_shape_error": float(fixed_error), "flexible_shape_error": float(flexible_error),
               "raw_fixed_minus_flexible_gap": float(gap), "rigid_model_gain": float(max(0., gap)),
               "flexible_fit_worse": bool(gap < -1e-12), "dimension_l2_over_33": parameter_scores(dimensions),
               "observed_area_px": segmentation["area"],
               "segmentation_iou_visible_truth": float((observed & visible).sum() / (observed | visible).sum()),
               "fixed_cx": fixed["cx"], "fixed_cy": fixed["cy"], "fixed_angle_deg": fixed["angle_deg"],
               "flexible_cx": flexible["cx"], "flexible_cy": flexible["cy"], "flexible_angle_deg": flexible["angle_deg"]}
        for name in DIMENSIONS:
            value = dimensions[name]
            row["estimated_" + name] = value
            row[name + "_signed_deviation_px"] = value - REFERENCE[name]
            row[name + "_absolute_deviation_over_33"] = abs(value - REFERENCE[name]) / 33.
        rows.append(row)
        rgbs.append(rgb)
        observed_masks.append(observed)
        fixed_masks.append(fixed["mask"])
        flexible_masks.append(flexible["mask"])
        truth_masks.append(truth)
        visible_masks.append(visible)
        save_rgb(OUTPUT / "raw_images" / (case["id"] + ".png"), rgb)
        if len(rows) % 8 == 0:
            print(f"{len(rows)}/64 images, {time.perf_counter() - started:.1f}s", flush=True)
    baseline = {row["pose_index"]: row for row in rows if row["group"] == "rigid_pose"}
    for row in rows:
        control = baseline[row["pose_index"]]
        deviations = []
        for name in DIMENSIONS:
            difference = row["estimated_" + name] - control["estimated_" + name]
            row[name + "_paired_signed_deviation_px"] = difference
            row[name + "_paired_absolute_deviation_over_33"] = abs(difference) / 33.
            deviations.append(difference)
        row["paired_dimension_l2_over_33"] = float(np.linalg.norm(deviations) / 33.)
        row["paired_fixed_error_change"] = row["fixed_shape_error"] - control["fixed_shape_error"]
        row["paired_flexible_error_change"] = row["flexible_shape_error"] - control["flexible_shape_error"]
    dump(OUTPUT / "measurements.json", rows)
    with (OUTPUT / "measurements.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(OUTPUT / "cases.npz", ids=np.array([row["id"] for row in rows]), rgb=np.stack(rgbs),
                        observed=np.stack(observed_masks), fixed=np.stack(fixed_masks), flexible=np.stack(flexible_masks),
                        true_full=np.stack(truth_masks), true_visible=np.stack(visible_masks))
    summaries = []
    report_keys = (*SCORES, "raw_fixed_minus_flexible_gap", *(name + "_signed_deviation_px" for name in DIMENSIONS),
                   *(name + "_paired_signed_deviation_px" for name in DIMENSIONS))
    for group in GROUPS:
        selected = [row for row in rows if row["group"] == group]
        summary = {"group": group, "count": len(selected), "flexible_fit_worse_count": sum(row["flexible_fit_worse"] for row in selected)}
        for key in report_keys:
            values = [row[key] for row in selected]
            summary[key] = {"min": float(min(values)), "median": float(np.median(values)), "max": float(max(values))}
        summaries.append(summary)
    auc = {score: rank_auc([row[score] for row in rows if row["is_known_geometric_change"]],
                          [row[score] for row in rows if not row["is_known_geometric_change"]]) for score in SCORES}
    dev_summary = {key: {"n": len(development_nuisance), "median": float(np.median([r[key] for r in development_nuisance])),
                         "max": float(max(r[key] for r in development_nuisance))}
                   for key in ("dimension_l2_over_33", "rigid_model_gain")}
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "case_count": len(rows), "pose_count": N_POSES,
               "fresh_seed": SEED, "known_change_images": sum(row["is_known_geometric_change"] for row in rows),
               "nuisance_images": sum(not row["is_known_geometric_change"] for row in rows), "groups": summaries,
               "descriptive_synthetic_auc": auc, "auc_limit": manifest["auc_protocol"]["interpretation"],
               "development_nuisance_only": dev_summary, "flexible_fit_worse_count": sum(row["flexible_fit_worse"] for row in rows),
               "elapsed_seconds": time.perf_counter() - started,
               "code_unchanged": all(digest(ROOT / name) == expected for name, expected in source_hashes.items()),
               "development_file_unchanged": digest(development) == manifest["development_only_noise"]["sha256"],
               "limits": [manifest["privileged_information"], "Color, blur, occlusion and local optimization can change fitted parameters.",
                          "Same renderer family as development; new poses and seeds do not establish camera/domain generalization.",
                          "Shape count is 64 images with eight independent pose groups, not 64 independent experiments.",
                          "All outcomes are retained; no metric formula, threshold, or sample was selected using fresh outcomes."]}
    dump(OUTPUT / "summary.json", summary)
    plot(rows)
    note(summary)
    print(json.dumps({"output": str(OUTPUT), "case_count": len(rows), "seconds": summary["elapsed_seconds"], "auc": auc}), flush=True)


def plot(rows):
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.6), constrained_layout=True)
    for axis, key, title in ((axes[0, 0], "dimension_l2_over_33", "Absolute dimension deviation / 33 px"),
                             (axes[0, 1], "paired_dimension_l2_over_33", "Dimension deviation from same-pose rigid control / 33 px"),
                             (axes[1, 0], "rigid_model_gain", "max(0, fixed residual - flexible residual)"),
                             (axes[1, 1], "flexible_shape_error", "Residual after refitting dimensions (1 - IoU)")):
        for group_index, group in enumerate(GROUPS):
            selected = [row for row in rows if row["group"] == group]
            values = [row[key] for row in selected]
            jitter = np.linspace(-.13, .13, len(values))
            axis.scatter(group_index + jitter, values, color="#9953a2" if group.startswith("deform_") else "#267e98", s=22)
            axis.plot([group_index - .22, group_index + .22], [np.median(values)] * 2, color="#151c24", linewidth=2)
        axis.set_xticks(range(8), LABELS, rotation=36, ha="right", fontsize=9)
        axis.set_title(title, fontsize=10)
        axis.set_ylim(bottom=0)
        axis.grid(axis="y", alpha=.2)
    fig.suptitle("Fresh predeclared seed: 8 poses × 8 paired conditions; no threshold selected\nDots are images; black bars are medians; reference dimensions and paired controls are privileged synthetic information", fontsize=11)
    fig.savefig(OUTPUT / "parameter_diagnostics.png", dpi=160)
    plt.close(fig)


def note(summary):
    lines = ["# 新姿态下的模板参数诊断", "", "在任何新图生成或拟合之前固定 seed=2026092206、8 个新姿态与每姿态 8 种条件，共 64 图。原先 32 张开发图只提供独立列出的干扰分布，没有用来挑阈值或调整公式。", "", "主参数量为四个尺寸相对 (33,33,8,8) 的欧氏距离，再除以固定长度 33；它没有物理长度单位。另记录同姿态刚体控制图的尺寸差、固定残差与可变残差的差值及非负部分。", "", "| 条件 | 尺寸偏差 L2/33 中位数 | 配对尺寸差 L2/33 中位数 | 非负拟合改进中位数 | 可变模板残差中位数 |", "|---|---:|---:|---:|---:|"]
    for group in summary["groups"]:
        lines.append(f"| {group['group']} | {group['dimension_l2_over_33']['median']:.4f} | {group['paired_dimension_l2_over_33']['median']:.4f} | {group['rigid_model_gain']['median']:.4f} | {group['flexible_shape_error']['median']:.4f} |")
    lines += ["", f"64 次中有 {summary['flexible_fit_worse_count']} 次可变拟合的残差更大；局部优化结果全部保留，原始差值也保存，不把截断为零的改进量误称为成功拟合。", "", "三个已知几何变化条件共 24 图，其余五个条件共 40 图。预先指定的全部指标的描述性 AUROC 如下；没有挑出最高者作为结论，没有置信区间或分类阈值：", ""]
    lines.extend(f"- {key}: {value:.4f}" for key, value in summary["descriptive_synthetic_auc"].items())
    lines += ["", "这些数值只描述同一合成渲染体系的排序行为，不是世界模型视频的异常检测准确率。64 图仅有 8 个独立姿态组。真实场景的模板尺寸来自带偏差的参考帧，而这里使用渲染器已知尺寸；同姿态未受干扰的配对控制图也属于实际逐帧分析通常没有的额外信息。", "", "尺寸变化可能补充被可变模板吸收的加宽证据，但颜色、模糊、遮挡和优化误差也可能改变估计尺寸。应并列看参数变化、原始轮廓残差与可见性，不将逐帧调尺寸接入正式分析来替换固定模板分数。"]
    (OUTPUT / "NOTE_ZH.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
