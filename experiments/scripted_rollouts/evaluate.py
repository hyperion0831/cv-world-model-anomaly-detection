"""Describe scripted rollouts and select review frames without anomaly labels.

Color statistics cover every raw frame. Fixed-reference shape fits cover every
fifth frame plus the last frame and time quantiles. Candidates are for human
review only: overlap/occlusion, color failures, and rasterization affect scores.
"""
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
import h5py
import numpy as np
from PIL import Image, ImageDraw, ImageFont

BASE = Path(__file__).resolve().parent
ROOT = BASE.parents[1]
sys.path.insert(0, str(ROOT))
from shape_analysis.geometry import calibrate_template, fit_pose
from shape_analysis.segmentation import config_dict, contact_flags, segment_t


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def font(size=15):
    try:
        return ImageFont.truetype("C:/Windows/Fonts/arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def make_sheet(images, frames, title, destination, rows_by_frame=None):
    columns = 4
    tile = 256
    row_height = 294
    sheet = Image.new("RGB", (columns * tile, 54 + row_height * ((len(frames) + columns - 1) // columns)), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 8), "SCRIPTED MODEL ROLLOUT - " + title, font=font(17), fill="black")
    draw.text((12, 30), "Raw RGB frames; selections are review candidates, not anomaly labels.", font=font(14), fill="black")
    for cell, index in enumerate(frames):
        x, y = (cell % columns) * tile, 54 + (cell // columns) * row_height
        view = Image.fromarray(images[index]).resize((tile, tile), Image.Resampling.NEAREST)
        sheet.paste(view, (x, y))
        draw.text((x + 5, y + tile + 2), f"frame {index}", font=font(), fill="black")
        item = (rows_by_frame or {}).get(index)
        if item and item["shape_error"] is not None:
            text = f"1-IoU {item['shape_error']:.3f}; orange {item['orange_overlap_pixels']}px"
            draw.text((x + 5, y + tile + 19), text, font=font(13), fill="black")
    sheet.save(destination)


def evaluate_run(run):
    source = ROOT / run["trajectory"]
    if sha256(source) != run["trajectory_sha256"]:
        raise RuntimeError(f"Raw trajectory changed: {source}")
    run_dir = source.parents[2]
    analysis_dir = run_dir / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    with h5py.File(source, "r") as data:
        images = data["observations/images"][...]
        actions = data["actions"][...]
        normalized = data["normalized_actions"][...]
        metadata = json.loads(data.attrs["metadata_json"])
        assert data.attrs["source_type"] == "scripted_world_model_rollout"
        assert bool(data.attrs["complete"])
        assert len(images) == len(actions) + 1
    segmented = [segment_t(image) for image in images]
    color_rows = [{"frame": index, "area": item["area"], "valid": bool(item["valid"]),
                   "component_fraction": item["component_fraction"], "flags": ";".join(item["flags"])}
                  for index, item in enumerate(segmented)]
    write_csv(analysis_dir / "all_frame_color_stats.csv", color_rows)
    time_frames = sorted(set([0, (len(images) - 1) // 3, 2 * (len(images) - 1) // 3, len(images) - 1]))
    sample_frames = sorted(set(range(0, len(images), 5)) | set(time_frames))
    template = None
    initial_pose = None
    reference_status = "valid"
    if segmented[0]["valid"]:
        template, initial_pose = calibrate_template(segmented[0]["mask"])
    else:
        reference_status = "invalid_initial_segmentation"
    sampled_rows = []
    for index in sample_frames:
        item = segmented[index]
        row = {"frame": index, "area": item["area"], "valid": bool(item["valid"]),
               "component_fraction": item["component_fraction"], "flags": ";".join(item["flags"]),
               "iou": None, "shape_error": None, "area_ratio_to_initial": item["area"] / max(1, segmented[0]["area"]),
               "cx": None, "cy": None, "angle_deg": None, "orange_overlap_pixels": None,
               "possible_occlusion": None, "gripper_nearby": None}
        if template is not None and item["valid"]:
            result = fit_pose(item["mask"], template, initial_pose=initial_pose)
            initial_pose = result
            row.update({key: float(result[key]) for key in ("cx", "cy", "angle_deg", "iou")})
            row["shape_error"] = 1 - result["iou"]
            row.update(contact_flags(images[index], result["mask"]))
            assert np.isfinite([row[key] for key in ("cx", "cy", "angle_deg", "iou")]).all()
        sampled_rows.append(row)
    write_csv(analysis_dir / "sampled_shape_metrics.csv", sampled_rows)
    write_json(analysis_dir / "sampled_shape_metrics.json", sampled_rows)
    selected = {}
    for index in time_frames:
        selected[index] = "time_stratified"
    scored = sorted([item for item in sampled_rows if item["shape_error"] is not None], key=lambda x: (-x["shape_error"], x["frame"]))
    added = 0
    for item in scored:
        if item["frame"] not in selected:
            selected[item["frame"]] = "high_residual"
            added += 1
        if added == 2:
            break
    quality = sorted([item for item in sampled_rows if item["flags"] or item["possible_occlusion"] or not item["valid"]],
                     key=lambda x: (x["valid"], -(x["orange_overlap_pixels"] or 0), -len(x["flags"]), x["frame"]))
    for item in quality:
        if len(selected) == 8:
            break
        if item["frame"] not in selected:
            selected[item["frame"]] = "quality_flag"
    # Invalid unsampled frames also deserve review if capacity remains.
    for item in color_rows:
        if len(selected) == 8:
            break
        if (not item["valid"] or item["flags"]) and item["frame"] not in selected:
            selected[item["frame"]] = "quality_flag"
    candidates = [{"source": str(source.resolve()), "frame": int(index), "reason": reason,
                   "source_type": "scripted_world_model_rollout", "scenario": run["id"],
                   "source_sha256": run["trajectory_sha256"],
                   "selection_method": "deterministic time thirds; up to2 highest sampled residuals; remaining quality flags; max8 deduplicated"}
                  for index, reason in sorted(selected.items())]
    rows_by_frame = {item["frame"]: item for item in sampled_rows}
    make_sheet(images, sorted(selected), run["id"], analysis_dir / "review_contact_sheet.png", rows_by_frame)
    overview_frames = [round(value) for value in np.linspace(0, len(images) - 1, 8)]
    make_sheet(images, overview_frames, run["id"] + " / uniform time", analysis_dir / "time_contact_sheet.png")
    valid_scores = [row["shape_error"] for row in sampled_rows if row["shape_error"] is not None]
    summary = {"id": run["id"], "source_type": "scripted_world_model_rollout", "episode": run["episode"], "seed": run["seed"],
               "intent": metadata["intent"], "intent_is_verified_outcome": False, "trajectory": run["trajectory"],
               "trajectory_sha256": run["trajectory_sha256"], "frames": len(images), "actions": len(actions),
               "reference_status": reference_status, "template": asdict(template) if template else None,
               "valid_segmentation_frames": sum(item["valid"] for item in segmented),
               "area_min": min(item["area"] for item in segmented), "area_max": max(item["area"] for item in segmented),
               "initial_area": segmented[0]["area"], "sampled_frames": len(sample_frames),
               "sampled_error_min": min(valid_scores) if valid_scores else None,
               "sampled_error_max": max(valid_scores) if valid_scores else None,
               "sampled_possible_occlusion_frames": [row["frame"] for row in sampled_rows if row["possible_occlusion"]],
               "action_steps_with_normalized_boundary": int(np.any(np.abs(normalized) >= .999999, axis=1).sum()),
               "selected_review_frames": len(candidates), "contact_sheet": str((analysis_dir / "review_contact_sheet.png").relative_to(ROOT)),
               "interpretation": "Image-mask disagreement only. Ranking requests human inspection; no physical anomaly or normal label assigned."}
    write_json(analysis_dir / "summary.json", summary)
    return summary, candidates


def main():
    start = time.perf_counter()
    dataset = json.loads((BASE / "dataset_manifest.json").read_text(encoding="utf-8"))
    summaries, candidates = [], []
    for run in dataset["runs"]:
        print("EVALUATE", run["id"], flush=True)
        summary, selected = evaluate_run(run)
        summaries.append(summary)
        candidates.extend(selected)
        print("DONE", run["id"], summary["sampled_error_max"], summary["valid_segmentation_frames"], flush=True)
    # Dataset-specific ranking is descriptive and is not an anomaly classifier.
    ranking = sorted(summaries, key=lambda x: -(x["sampled_error_max"] if x["sampled_error_max"] is not None else -1))
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "source_type": "scripted_world_model_rollout",
              "all_frame_color_statistics": True, "shape_sampling_stride": 5, "segmentation_config": config_dict(),
              "analysis_sources_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in (
                  Path(__file__), ROOT / "shape_analysis/geometry.py", ROOT / "shape_analysis/segmentation.py")},
              "selection_not_labels": True, "runs": summaries, "review_priority_by_max_sampled_residual": [item["id"] for item in ranking],
              "review_candidates": len(candidates), "elapsed_seconds": time.perf_counter() - start}
    write_json(BASE / "analysis_summary.json", report)
    write_json(BASE / "review_candidates.json", candidates)
    lines = ["# Scripted world-model rollout dataset", "",
             "These are scripted keyboard-control rollouts of the official learned model. They are separate from human teleoperation recordings and synthetic image controls. No physical anomaly labels have been assigned.", "",
             f"Generated {dataset['total_steps']} transitions / {dataset['total_frames']} raw RGB frames across {len(summaries)} runs, two initial episodes, and seeds 42/43.", "",
             "Each run stores its expanded key sequence, input hashes, source provenance, raw HDF5, fixed-10fps preview, all-frame color statistics, sampled shape metrics, and two contact sheets. HDF5 preserves T+1 images and T aligned actions. Timestamps are host wall-clock/monotonic inference times, not physical robot time.", "",
             "Run names describe intended controls. Contact, turning, squeezing, or deformation are not guaranteed by those names. High residual can arise from occlusion, segmentation, rasterization, view effects, or model shape change; inspection is required.", "",
             "## Review order (maximum sampled 1-IoU, not an anomaly probability)", "",
             "| Scenario | Frames | Valid color masks | Max sampled residual | Review frames |", "|---|---:|---:|---:|---:|"]
    for item in ranking:
        score = f"{item['sampled_error_max']:.3f}" if item['sampled_error_max'] is not None else "unavailable"
        lines.append(f"| {item['id']} | {item['frames']} | {item['valid_segmentation_frames']} | {score} | {item['selected_review_frames']} |")
    lines += ["", "`review_candidates.json` contains absolute source paths, frame indices, selection reasons, scripted source type, and source hashes. Candidate selection uses four time-stratified frames, up to two high-residual frames, and remaining quality-flag frames, deduplicated to at most eight per run.", "",
              "## Reproduction", "", "From the project root:", "", "```powershell", ".\\.venv\\Scripts\\python.exe experiments\\scripted_rollouts\\generate.py", ".\\.venv\\Scripts\\python.exe experiments\\scripted_rollouts\\evaluate.py", "```", "",
              "Generation verifies and skips completed runs. Existing incomplete runs are preserved and require inspection; the generator does not overwrite their raw files. The immutable expanded controls are in `plan.json`, and complete raw artifacts/hashes are in `dataset_manifest.json`."]
    (BASE / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"runs": len(summaries), "review_candidates": len(candidates), "elapsed_seconds": report["elapsed_seconds"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
