"""Dark-region occlusion evidence: controlled positives, confounds, local frames."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import csv
from pathlib import Path

import cv2
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from shape_analysis.geometry import TTemplate, fit_pose, rasterize
from shape_analysis.segmentation import segment_t
from shape_analysis.occlusion import OcclusionConfig, occlusion_evidence

ROOT = Path(__file__).resolve().parents[2]
GROUPS = ("control_rigid", "control_dim_T", "control_very_dark_T", "control_soft_shadow",
          "control_deep_shadow", "control_dark_background_border", "control_image_edge",
          "occluder_orange", "occluder_black", "occluder_dark_gray", "occluder_medium_gray",
          "occluder_light_gray", "occluder_dark_blue", "occluder_pink", "occluder_table_color")
TEMPLATE = TTemplate(33., 33., 8., 8.)


def specs():
    output = []
    for split, seed, count in (("development", 2026092204, 4), ("fresh_confirmation", 2026092205, 8)):
        rng = np.random.default_rng(seed)
        for index in range(count):
            common = {"split": split, "pose_index": index, "cx": float(rng.uniform(50, 77)),
                "cy": float(rng.uniform(52, 78)), "angle_deg": float(rng.uniform(-175, 175)),
                "noise_seed": int(rng.integers(0, 2**31)), "occluder_value": float(rng.uniform(55, 88)),
                "occluder_black_value": float(rng.uniform(20, 45)),
                "orange_green": float(rng.uniform(80, 140)), "medium_value": float(rng.uniform(105, 130))}
            for group in GROUPS:
                case = {**common, "group": group, "id": f"{split}_{index:02d}_{group}",
                        "true_occluder": group.startswith("occluder"),
                        "true_shadow": group in ("control_soft_shadow", "control_deep_shadow")}
                if group == "control_dark_background_border":
                    case.update({"cx": 20.5 + index * .05, "angle_deg": 0.})
                if group == "control_image_edge":
                    case.update({"cx": 9.5 + index * .1, "angle_deg": 0.})
                output.append(case)
    return output


def render(spec):
    supersample, size = 8, 128
    axis = (np.arange(size * supersample, dtype=np.float32) + .5) / supersample - .5
    y, x = np.meshgrid(axis, axis, indexing="ij")
    theta = np.deg2rad(spec["angle_deg"])
    dx, dy = x - spec["cx"], y - spec["cy"]
    u, v = np.cos(theta) * dx + np.sin(theta) * dy, -np.sin(theta) * dx + np.cos(theta) * dy
    shape = ((np.abs(u) < 16.5) & (v >= -16.5) & (v < -8.5)) | ((np.abs(u) < 4) & (v >= -8.5) & (v < 16.5))
    patch = (u >= -.5) & (u < 13) & (v >= 0) & (v < 7)
    patch &= (u > 1) | (np.abs(v - 3.5) < 2.7)
    actual_occluder = patch if spec["true_occluder"] else np.zeros_like(patch)
    reduce = lambda a: cv2.resize(a.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    visible, occ, full, appearance = reduce(shape & ~actual_occluder), reduce(actual_occluder), reduce(shape), reduce(patch)
    yy, xx = np.indices((size, size), dtype=float)
    background = np.broadcast_to(np.array([169., 157., 132.]), (size, size, 3)).copy()
    background += (((xx - 64) + (yy - 64)) * .02)[..., None]
    if spec["group"] == "control_dark_background_border":
        background[xx < 14] = [28., 30., 32.]
    pink = np.array([166., 90., 108.])
    if spec["group"] == "control_dim_T":
        pink *= .45
    elif spec["group"] == "control_very_dark_T":
        pink *= .2
    colors = {"occluder_orange": [222., spec["orange_green"], 24.],
        "occluder_black": [spec["occluder_black_value"]] * 3,
        "occluder_dark_gray": [spec["occluder_value"] - 4, spec["occluder_value"] - 2, spec["occluder_value"]],
        "occluder_medium_gray": [spec["medium_value"]] * 3,
        "occluder_light_gray": [175., 180., 185.], "occluder_dark_blue": [20., 30., 80.],
        "occluder_pink": [166., 90., 108.], "occluder_table_color": [169., 157., 132.]}
    color = np.asarray(colors.get(spec["group"], [0., 0., 0.]))
    rgb = background * (1 - visible - occ)[..., None] + pink * visible[..., None] + color * occ[..., None]
    if spec["true_shadow"]:
        strength = .55 if spec["group"] == "control_soft_shadow" else .22
        rgb *= (1 - appearance * (1 - strength))[..., None]
    rgb = cv2.GaussianBlur(rgb.astype(np.float32), (0, 0), .35)
    rgb += np.random.default_rng(spec["noise_seed"]).normal(0, .6, rgb.shape)
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8), full >= .5, visible >= .5, occ >= .5


def checks():
    f = np.zeros((40, 40), bool)
    f[10:30, 15:25] = True
    rgb = np.full((40, 40, 3), 180, np.uint8)
    rgb[f] = [166, 90, 108]
    observed = f.copy()
    no = occlusion_evidence(rgb, observed, f)
    assert not no["possible_dark_occlusion"]
    rgb[18:24, 19:34] = [30, 30, 30]
    observed[18:24, 19:34] = False
    result = occlusion_evidence(rgb, observed, f)
    assert result["possible_dark_occlusion"] and not result["possible_orange_occlusion"]
    # A mark entirely inside the T lacks extension into the outside band.
    rgb2 = np.full((40, 40, 3), 180, np.uint8)
    rgb2[f] = [166, 90, 108]
    rgb2[18:24, 18:22] = [30, 30, 30]
    observed2 = f.copy()
    observed2[18:24, 18:22] = False
    assert not occlusion_evidence(rgb2, observed2, f)["possible_dark_occlusion"]
    preserved = observed.copy()
    occlusion_evidence(rgb, observed, f)
    assert np.array_equal(preserved, observed)
    json.dumps(result, allow_nan=False)
    return {"status": "passed", "cases": ["visible baseline", "dark overlapping component", "internal mark excluded", "input mask unchanged", "JSON-safe"]}


def save_rows(path, rows):
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (list, dict)) else value for key, value in row.items()})


def paired_images():
    directory = ROOT / "experiments/real_vs_reconstruction"
    primary = TTemplate(**json.loads((directory / "source_snapshots/shared_human_v1_template.json").read_text())["dimensions"])
    for row in json.loads((directory / "per_image_metrics.json").read_text()):
        if row["template_mode"] != "shared_human_v1":
            continue
        suffix = "real" if row["image_family"] == "real_capture_reference" else "reconstruction"
        path = directory / "images" / f"{row['pair_id']}_{suffix}.png"
        rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        mask = segment_t(rgb)["mask"]
        yield rgb, mask, rasterize(primary, row, mask.shape), {"id": path.stem, "image_path": str(path.relative_to(ROOT)),
            "source_family": row["image_family"], "pair_id": row["pair_id"], "episode": row["episode"],
            "source_frame": row["source_frame"], "original_shape_error": row["shape_error"],
            "template": asdict(primary), "pose": {key: row[key] for key in ("cx", "cy", "angle_deg")},
            "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
            "visibility_label": "not_annotated", "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def scripted_images():
    for path in sorted((ROOT / "experiments/scripted_rollouts/runs").glob("*/analysis/summary.json")):
        summary = json.loads(path.read_text())
        if not summary.get("template"):
            continue
        template = TTemplate(**summary["template"])
        rows = json.loads((path.parent / "sampled_shape_metrics.json").read_text())
        selected = sorted(set(range(0, len(rows), 4)) | {len(rows) - 1})
        trajectory = ROOT / summary["trajectory"]
        with h5py.File(trajectory, "r") as recording:
            for index in selected:
                row = rows[index]
                if row.get("cx") is None:
                    continue
                rgb = recording["observations/images"][row["frame"]]
                mask = segment_t(rgb)["mask"]
                yield rgb, mask, rasterize(template, row, mask.shape), {"id": f"{summary['id']}_frame_{row['frame']}",
                    "source_family": "scripted_world_model", "trajectory": summary["trajectory"],
                    "source_frame": row["frame"], "original_shape_error": row["shape_error"],
                    "template": asdict(template), "pose": {key: row[key] for key in ("cx", "cy", "angle_deg")},
                    "rgb_sha256": hashlib.sha256(rgb.tobytes()).hexdigest(),
                    "visibility_label": "not_annotated"}


def snapshot_inputs(output):
    """Snapshot the exact templates and prior fits used without refitting them."""
    paired = ROOT / "experiments/real_vs_reconstruction"
    paths = [paired / "per_image_metrics.json", paired / "source_snapshots/shared_human_v1_template.json"]
    for path in sorted((ROOT / "experiments/scripted_rollouts/runs").glob("*/analysis/summary.json")):
        paths.extend([path, path.parent / "sampled_shape_metrics.json"])
    hashes = {}
    for path in paths:
        relative = path.relative_to(ROOT)
        snapshot = output / "input_snapshots" / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        payload = path.read_bytes()
        snapshot.write_bytes(payload)
        hashes[str(relative)] = hashlib.sha256(payload).hexdigest()
    return hashes


def plot_ablation(summaries, output):
    selected = [row for row in summaries if row["split"] == "fresh_confirmation"]
    y = np.arange(len(selected))
    fig, ax = plt.subplots(figsize=(10, 7), constrained_layout=True)
    ax.barh(y - .22, [r["orange_flags"] for r in selected], .22, color="#ed9436", label="Original orange cue")
    ax.barh(y, [r["dark_flags"] for r in selected], .22, color="#526479", label="Added dark cue")
    ax.barh(y + .22, [r["union_flags"] for r in selected], .22, color="#377fb4", label="Either cue")
    ax.set_yticks(y, [r["group"].replace("_", " ") for r in selected])
    ax.invert_yaxis()
    ax.set_xlim(0, 9)
    ax.set_xticks(range(9))
    ax.set_xlabel("Flagged images out of 8 paired poses per condition")
    ax.set_title("Fixed cues on fresh synthetic cases: added detections and a shadow confound\nCounts are descriptive; neither cue certifies object identity or visibility")
    ax.legend(loc="lower right")
    ax.grid(axis="x", alpha=.2)
    fig.savefig(output / "fresh_ablation.png", dpi=170)
    plt.close(fig)


def plot_gallery(examples, output):
    selected = ("control_rigid", "control_dim_T", "control_deep_shadow", "control_dark_background_border",
                "occluder_orange", "occluder_black", "occluder_dark_gray", "occluder_medium_gray",
                "occluder_dark_blue", "occluder_pink", "occluder_table_color", "control_image_edge")
    fig, axes = plt.subplots(3, 4, figsize=(13, 10), constrained_layout=True)
    for ax, name in zip(axes.ravel(), selected):
        rgb, observed, fitted, evidence = examples[name]
        ax.imshow(rgb)
        ax.contour(fitted, [.5], colors=["#ffe450"], linewidths=.8)
        if evidence["dark_support_mask"].any():
            ax.contour(evidence["dark_support_mask"], [.5], colors=["#49e4ff"], linewidths=.8)
        ax.set_title(name.replace("_", " ") + f"\norange={int(evidence['possible_orange_occlusion'])} dark={int(evidence['possible_dark_occlusion'])}", fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Fresh reserved pose0; yellow = expected T; cyan = qualifying nearby dark support\nCues are review evidence only: shadows can trigger them and similar-colored occluders can be missed", fontsize=11)
    fig.savefig(output / "synthetic_gallery.png", dpi=170)
    plt.close(fig)


def plot_real(diagnosed, output):
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    for axrow, (rgb, observed, fitted, evidence, metadata) in zip(axes, diagnosed):
        axrow[0].imshow(rgb)
        axrow[1].imshow(rgb)
        axrow[1].contour(observed, [.5], colors=["#2de787"], linewidths=1)
        axrow[1].contour(fitted, [.5], colors=["#ffe450"], linewidths=1)
        diagnostic = np.zeros_like(rgb)
        diagnostic[fitted & ~observed] = [240, 70, 70]
        diagnostic[evidence["dark_support_mask"]] = [40, 170, 235]
        diagnostic[evidence["dark_support_mask"] & fitted & ~observed] = [240, 230, 60]
        axrow[2].imshow(diagnostic)
        axrow[0].set_title(metadata["source_family"], fontsize=10)
        axrow[1].set_title(f"Original residual {metadata['original_shape_error']:.4f}; unchanged\nGreen observed / yellow fitted", fontsize=10)
        axrow[2].set_title(f"{evidence['qualifying_dark_unexplained_overlap_pixels']} dark / {evidence['unexplained_template_pixels']} missing template pixels\nYellow overlap; blue outside support; red other missing", fontsize=10)
        for ax in axrow:
            ax.set_xlim(0, 60)
            ax.set_ylim(75, 5)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Episode3 frame177: dark-region review evidence added; orange-only cue was absent\nImage is not visibility-ground-truth annotated; support connects to the image border", fontsize=11)
    fig.savefig(output / "episode3_frame177_diagnostic.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "source_snapshot").mkdir()
    configuration, cases = OcclusionConfig(), specs()
    paths = [Path(__file__).resolve(), ROOT / "shape_analysis/occlusion.py", ROOT / "shape_analysis/segmentation.py", ROOT / "shape_analysis/geometry.py"]
    manifest = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": "Descriptive evidence cue; never correct masks/scores or certify visibility",
        "config": asdict(configuration), "development_seed": 2026092204, "fresh_seed_reserved_before_run": 2026092205,
        "threshold_choice": "preset heuristics before synthetic evaluation; target real frame177 used as development diagnostic, not heldout validation",
        "case_specs": cases, "checks": checks(), "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "input_json_sha256": snapshot_inputs(output)}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    for path in paths:
        (output / "source_snapshot" / path.name).write_bytes(path.read_bytes())
    rows, examples, rgbs, masks, fitted_masks, true_occluders = [], {}, [], [], [], []
    for index, case in enumerate(cases):
        rgb, true_full, true_visible, true_occluder = render(case)
        segmentation = segment_t(rgb)
        # Use the unchanged baseline's pose when measurable. For invisible T
        # controls, known expected pose is supplied explicitly and tagged.
        fit = fit_pose(segmentation["mask"], TEMPLATE) if segmentation["valid"] else None
        fitted = fit["mask"] if fit else rasterize(TEMPLATE, case, rgb.shape[:2])
        evidence = occlusion_evidence(rgb, segmentation["mask"], fitted, configuration, include_masks=True)
        row = {**case, **{k: v for k, v in evidence.items() if not isinstance(v, np.ndarray)},
               "segmentation_valid": bool(segmentation["valid"]),
               "pose_source": "rigid_fit" if fit else "known_synthetic_pose_for_missing_T_control",
               "true_occluded_T_pixels": int((true_full & true_occluder).sum()),
               "shape_error_unchanged": float(1 - fit["iou"]) if fit else None}
        rows.append(row)
        rgbs.append(rgb)
        masks.append(segmentation["mask"])
        fitted_masks.append(fitted)
        true_occluders.append(true_occluder)
        if case["split"] == "fresh_confirmation" and case["pose_index"] == 0:
            examples[case["group"]] = (rgb, segmentation["mask"], fitted, evidence)
        if (index + 1) % 15 == 0:
            print(f"Synthetic {index + 1}/{len(cases)}", flush=True)
    save_rows(output / "synthetic_metrics", rows)
    np.savez_compressed(output / "synthetic_cases.npz", rgb=np.stack(rgbs), observed=np.stack(masks), fitted=np.stack(fitted_masks),
                        true_occluder=np.stack(true_occluders), ids=np.array([r["id"] for r in rows]))
    empirical, diagnosed = [], []
    for rgb, observed, fitted, metadata in list(paired_images()) + list(scripted_images()):
        # Check alignment to the archived baseline, not a newly selected pose.
        union = int((observed | fitted).sum())
        error = 1 - int((observed & fitted).sum()) / union if union else 1.0
        assert abs(error - metadata["original_shape_error"]) < 1e-10, metadata["id"]
        evidence = occlusion_evidence(rgb, observed, fitted, configuration, include_masks=True)
        empirical.append({**metadata, **{k: v for k, v in evidence.items() if not isinstance(v, np.ndarray)}})
        if metadata.get("pair_id") == "episode_3_frame_177":
            diagnosed.append((rgb, observed, fitted, evidence, metadata))
    save_rows(output / "empirical_evidence", empirical)
    summaries = []
    for split in ("development", "fresh_confirmation"):
        for group in GROUPS:
            selected = [r for r in rows if r["split"] == split and r["group"] == group]
            summaries.append({"split": split, "group": group, "count": len(selected), "true_occluder": selected[0]["true_occluder"],
                "orange_flags": sum(r["possible_orange_occlusion"] for r in selected),
                "dark_flags": sum(r["possible_dark_occlusion"] for r in selected),
                "union_flags": sum(r["possible_occlusion"] for r in selected),
                "valid_segmentation_count": sum(r["segmentation_valid"] for r in selected)})
    empirical_summary = []
    for family in sorted(set(r["source_family"] for r in empirical)):
        selected = [r for r in empirical if r["source_family"] == family]
        empirical_summary.append({"source_family": family, "count": len(selected), "orange_flags": sum(r["possible_orange_occlusion"] for r in selected),
            "dark_flags": sum(r["possible_dark_occlusion"] for r in selected), "union_flags": sum(r["possible_occlusion"] for r in selected),
            "interpretation": "unannotated observational counts; no occlusion accuracy claim"})
    report = {"synthetic_summaries": summaries, "empirical_summaries": empirical_summary, "checks": manifest["checks"],
        "all_empirical_residuals_reproduced": True,
        "source_unchanged": all(hashlib.sha256(p.read_bytes()).hexdigest() == manifest["source_sha256"][str(p.relative_to(ROOT))] for p in paths),
        "input_json_unchanged": all(hashlib.sha256((ROOT / p).read_bytes()).hexdigest() == digest for p, digest in manifest["input_json_sha256"].items())}
    (output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    plot_gallery(examples, output)
    plot_real(diagnosed, output)
    plot_ablation(summaries, output)
    for row in summaries:
        if row["split"] == "fresh_confirmation":
            print(row, flush=True)
    print(empirical_summary, flush=True)


if __name__ == "__main__":
    main()
