"""CPU-only, fixed-template CV extraction for the pinned real PushT sources.

Every source frame produces one CSV row, including failed fits. No interpolation,
velocity screening, template recalibration, world model, or human labels are used.
"""
from __future__ import annotations

import os
# Bound nested numerical libraries in each of the three CPU worker processes.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shape_analysis.geometry import TTemplate, fit_pose
from shape_analysis.segmentation import contact_flags, segment_t

BASE = ROOT / "experiments/temporal_scorer"
TEMPLATE_PATH = ROOT / "analyses/first_baseline_20260922/template.json"
FIELDS = ["sequence_id", "frame", "timestamp_unix", "cx_px", "cy_px", "angle_deg", "shape_error", "area", "component_fraction", "segmentation_valid", "touches_border", "possible_occlusion", "state_valid", "invalid_reason", "shape_penalty"]


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def square_rgb(image):
    """Replicate official camera_1 square center crop + INTER_AREA resize."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError("Expected source RGB uint8 HxWx3")
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return cv2.resize(image[top:top + side, left:left + side], (128, 128), interpolation=cv2.INTER_AREA)


def extract_frame(rgb, template, previous=None):
    """Return a contract row plus optional fitted pose and observed mask.

    The existing orange-over-template cue alone defines possible_occlusion;
    false does not establish full visibility. A valid fitted pose is only a CV
    measurement passing this policy, never a physical legality label.
    """
    segmented = segment_t(rgb)
    mask = segmented["mask"]
    touches = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    fitted, error_name = None, None
    if segmented["valid"]:
        try:
            fitted = fit_pose(mask, template, previous)
            if not np.isfinite([fitted["cx"], fitted["cy"], fitted["angle_deg"], fitted["iou"]]).all():
                fitted, error_name = None, "nonfinite_fit"
        except (ValueError, FloatingPointError, RuntimeError) as error:
            error_name = f"fit_failure_{type(error).__name__}"
    contact = contact_flags(rgb, fitted["mask"]) if fitted else {"possible_occlusion": False}
    residual = 1.0 - fitted["iou"] if fitted else None
    reasons = []
    if fitted is None:
        reasons.append("missing_pose")
    if residual is None or residual > .2:
        reasons.append("poor_template_fit")
    if segmented["area"] < 40:
        reasons.append("too_few_pixels")
    if segmented["component_fraction"] < .9:
        reasons.append("fragmented_segmentation")
    if touches:
        reasons.append("image_border")
    if contact["possible_occlusion"]:
        reasons.append("occlusion_cue")
    if not segmented["valid"]:
        reasons.append("invalid_segmentation")
    if error_name:
        reasons.append(error_name)
    row = {
        "cx_px": float(fitted["cx"]) if fitted else None,
        "cy_px": float(fitted["cy"]) if fitted else None,
        "angle_deg": float(fitted["angle_deg"]) if fitted else None,
        "shape_error": float(residual) if residual is not None else None,
        "area": int(segmented["area"]),
        "component_fraction": float(segmented["component_fraction"]),
        "segmentation_valid": int(segmented["valid"]),
        "touches_border": int(touches),
        "possible_occlusion": int(contact["possible_occlusion"]),
        "state_valid": int(not reasons),
        "invalid_reason": ";".join(reasons),
        "shape_penalty": int(residual > .1) if residual is not None else None,
    }
    return row, fitted, mask


def contact_sheet(samples, path, title):
    """Fixed, evenly spaced samples; raw source left, contours right."""
    cell_w, cell_h = 272, 166
    sheet = Image.new("RGB", (cell_w * 4, cell_h * 2 + 35), (245, 245, 245))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 5), title + " | raw RGB / observed green + fixed template yellow", fill=(0, 0, 0))
    for position, (index, rgb, mask, fitted, row) in enumerate(samples):
        x, y = (position % 4) * cell_w + 5, (position // 4) * cell_h + 34
        overlay = rgb.copy()
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 0), 1)
        if fitted is not None:
            vertices = np.rint(fitted["vertices"]).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(overlay, [vertices], True, (255, 255, 0), 1)
        sheet.paste(Image.fromarray(rgb), (x, y))
        sheet.paste(Image.fromarray(overlay), (x + 132, y))
        error_text = "missing" if row["shape_error"] is None else f"{row['shape_error']:.3f}"
        draw.text((x, y + 129), f"frame {index}  residual={error_text}  valid={row['state_valid']}", fill=(0, 0, 0))
        draw.text((x, y + 142), (row["invalid_reason"] or "quality policy passed")[:43], fill=(90, 35, 35))
    sheet.save(path)


def extract_sequence(source, template_data, output_dir, extraction_identity):
    cv2.setNumThreads(1)
    start = time.monotonic()
    output_dir = Path(output_dir)
    sequence_id = source["sequence_id"]
    csv_path = output_dir / f"{sequence_id}.csv"
    summary_path = output_dir / f"{sequence_id}.json"
    sheet_path = output_dir / f"{sequence_id}_contact.png"
    source_path = (ROOT / source["source_hdf5"]).resolve()
    if not source_path.is_relative_to(ROOT) or sha256(source_path) != source["source_sha256"]:
        raise ValueError(f"Source verification failed: {sequence_id}")
    if summary_path.exists():
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
        if cached.get("extraction_identity") == extraction_identity and csv_path.exists() and sheet_path.exists() and sha256(csv_path) == cached.get("csv_sha256") and sha256(sheet_path) == cached.get("contact_sheet_sha256"):
            print(f"Verified cached states: {sequence_id}", flush=True)
            return cached
        raise FileExistsError(f"Existing extraction differs; preserving {summary_path}")
    if csv_path.exists() or sheet_path.exists():
        raise FileExistsError(f"Partial output present; preserving {sequence_id}")
    template = TTemplate(**template_data["dimensions"])
    previous, rows, samples = None, [], []
    with h5py.File(source_path, "r") as data:
        images = data["obs/images/camera_1_color"]
        timestamps = data["timestamp"][:]
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8 or len(timestamps) != len(images):
            raise ValueError(f"Unexpected camera/timestamp layout: {sequence_id}")
        if len(images) < 8 or not np.isfinite(timestamps).all():
            raise ValueError(f"Insufficient frames or nonfinite source timestamp: {sequence_id}")
        sample_indices = np.rint(np.linspace(0, len(images) - 1, 8)).astype(int).tolist()
        source_image_shape = list(images.shape[1:])
        for index in range(len(images)):
            rgb = square_rgb(images[index])
            row, fitted, mask = extract_frame(rgb, template, previous)
            if fitted is not None:
                previous = {key: fitted[key] for key in ("cx", "cy", "angle_deg")}
            row.update(sequence_id=sequence_id, frame=index, timestamp_unix=float(timestamps[index]))
            rows.append(row)
            if index in sample_indices:
                samples.append((index, rgb, mask, fitted, row))
            if (index + 1) % 50 == 0:
                print(f"{sequence_id}: {index + 1}/{len(images)} frames, PID={os.getpid()}", flush=True)
    partial_csv = csv_path.with_suffix(".csv.tmp")
    with partial_csv.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    partial_csv.replace(csv_path)
    contact_sheet(samples, sheet_path, sequence_id)
    invalid = Counter(reason for row in rows for reason in row["invalid_reason"].split(";") if reason)
    summary = {
        "sequence_id": sequence_id, "source_split": source["source_split"], "episode": source["episode"],
        "source_hdf5": source["source_hdf5"], "source_sha256": source["source_sha256"],
        "source_repository": source["source_repository"], "source_revision": source["source_revision"],
        "csv": relative(csv_path), "csv_sha256": sha256(csv_path), "frame_count": len(rows),
        "valid_frame_count": sum(row["state_valid"] for row in rows),
        "segmentation_valid_frame_count": sum(row["segmentation_valid"] for row in rows),
        "fitted_frame_count": sum(row["cx_px"] is not None for row in rows),
        "shape_penalty_count": sum(row["shape_penalty"] == 1 for row in rows),
        "invalid_reason_counts": dict(invalid),
        "timestamp_nonincreasing_steps": int(np.count_nonzero(np.diff(timestamps) <= 0)),
        "source_image_shape": source_image_shape,
        "contact_sheet": relative(sheet_path), "contact_sheet_sha256": sha256(sheet_path),
        "contact_sheet_frames": sample_indices,
        "extraction_identity": extraction_identity,
        "elapsed_seconds": round(time.monotonic() - start, 3),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    write_json(summary_path, summary)
    print(f"Done {sequence_id}: {summary['valid_frame_count']}/{len(rows)} valid in {summary['elapsed_seconds']}s", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 4))
    parser.add_argument("--source-manifest", type=Path, default=BASE / "data/source_manifest.json")
    parser.add_argument("--output", type=Path, default=BASE / "states")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(BASE):
        raise ValueError("Output must stay within experiments/temporal_scorer")
    sources = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    if sources.get("status") != "verified" or len(sources["sequences"]) != 15:
        raise ValueError("Expected complete, verified fifteen-source manifest")
    template_data = json.loads(TEMPLATE_PATH.read_text(encoding="utf-8"))
    if template_data["image_shape"] != [128, 128]:
        raise ValueError("Fixed template resolution is not 128x128")
    code_paths = [Path(__file__), BASE / "fetch_sources.py", ROOT / "shape_analysis/geometry.py", ROOT / "shape_analysis/segmentation.py"]
    provenance = {
        "source_manifest": relative(args.source_manifest), "source_manifest_sha256": sha256(args.source_manifest),
        "template": relative(TEMPLATE_PATH), "template_sha256": sha256(TEMPLATE_PATH),
        "template_dimensions": template_data["dimensions"],
        "code_sha256": {relative(path): sha256(path) for path in code_paths},
    }
    identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "pusht-temporal-states-v1", "status": "extracting", "sequences": [],
        "summary": {**provenance, "extraction_identity": identity, "workers": args.workers, "device": "CPU only; CUDA hidden; no torch import", "image_preprocessing": "camera_1 RGB; centered square crop; cv2.INTER_AREA resize128", "previous_pose": "reset per episode; last finite fitted pose is an additional candidate only, not interpolation", "state_valid_policy": "finite fitted cx/cy/angle/residual; area>=40; component_fraction>=0.9; segmentation_valid; no image-border contact; no existing orange possible_occlusion cue; residual<=0.2; no velocity filter", "shape_penalty_policy": "1 iff finite residual > 0.1, else0; missing residual stays empty", "contact_sheet_selection": "8 rounded linspace frame indices including endpoints per episode; no human labels", "visibility_warning": "No orange cue does not establish full visibility; dark occlusion is not screened by this inherited baseline"},
    }
    write_json(args.output / "manifest.json", manifest)
    # Val first produces directly comparable diagnostics while train jobs queue.
    ordered = sorted(sources["sequences"], key=lambda item: (item["source_split"] != "val", item["episode"]))
    print(f"extract_states PID={os.getpid()}, {args.workers} CPU workers, {len(ordered)} episodes", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(extract_sequence, source, template_data, args.output, identity) for source in ordered]
        for future in as_completed(futures):
            manifest["sequences"].append(future.result())
            manifest["sequences"].sort(key=lambda item: (item["source_split"], item["episode"]))
            write_json(args.output / "manifest.json", manifest)
    counts = Counter()
    for row in manifest["sequences"]:
        counts.update(row["invalid_reason_counts"])
    manifest["summary"].update(
        total_frame_count=sum(row["frame_count"] for row in manifest["sequences"]),
        valid_frame_count=sum(row["valid_frame_count"] for row in manifest["sequences"]),
        invalid_reason_counts=dict(counts),
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    manifest["status"] = "complete"
    write_json(args.output / "manifest.json", manifest)
    print(f"Completed: {manifest['summary']['valid_frame_count']}/{manifest['summary']['total_frame_count']} valid frames", flush=True)


if __name__ == "__main__":
    main()
