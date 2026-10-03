"""Paired descriptive measurements with shared and episode-reference templates.

Primary: the immutable first human-recording v1 template across every image.
Sensitivity: one template calibrated from each episode's first REAL image;
visibility of that reference is unverified, and results remain separate.
Every image receives an independent rigid pose fit; the AE pose is not assumed
to equal the real-image pose. No physical validity labels are assigned.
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
from shape_analysis.geometry import TTemplate, calibrate_template, fit_pose
from shape_analysis.metrics_v2 import measure_shape
from shape_analysis.segmentation import config_dict, contact_flags, segment_t


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ";".join(value) if isinstance(value, list) else value for key, value in row.items()})


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(str(path), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def summary_stats(values):
    a = np.asarray([value for value in values if value is not None], dtype=float)
    return {"count": len(a), "min": float(a.min()), "median": float(np.median(a)),
            "mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())} if len(a) else {"count": 0}


def contact_sheets(pairs, rows):
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    title_font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 18)
    lookup = {(row["pair_id"], row["image_family"]): row for row in rows if row["template_mode"] == "shared_human_v1"}
    for episode in range(5):
        selected = [pair for pair in pairs if pair["episode"] == episode]
        # Five pairs per row, two rows. Each pair shows real on left, AE on right.
        sheet = Image.new("RGB", (2560, 54 + 2 * 306), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f"REAL CAPTURE (left) / AE RECONSTRUCTION (right) - episode {episode}", font=title_font, fill="black")
        draw.text((12, 32), "Native128 crops enlarged nearest-neighbor. No dynamics transition; no T shape-ground-truth labels.", font=font, fill="black")
        for cell, pair in enumerate(selected):
            x, y = (cell % 5) * 512, 54 + (cell // 5) * 306
            for offset, family in enumerate(("real_capture_reference", "autoencoder_reconstruction")):
                image = Image.open(ROOT / pair[family]["path"]).convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
                sheet.paste(image, (x + offset * 256, y))
                item = lookup[(pair["id"], family)]
                label = "REAL" if offset == 0 else "AE"
                draw.text((x + offset * 256 + 4, y + 258), f"f{pair['source_frame']} {label} err={item['shape_error']:.3f}", font=font, fill="black")
                draw.text((x + offset * 256 + 4, y + 278), f"tol={item['tolerant_shape_error']:.3f}; orange={item['orange_overlap_pixels']}px", font=font, fill="black")
        sheet.save(BASE / f"episode_{episode}_paired_contact_sheet.png")


def main():
    start = time.perf_counter()
    manifest = json.loads((BASE / "pairs_manifest.json").read_text(encoding="utf-8"))
    write_json(BASE / "status.json", {"phase": "measuring_pairs", "started_utc": datetime.now(timezone.utc).isoformat()})
    pairs = manifest["pairs"]
    template_doc = json.loads((BASE / "source_snapshots/shared_human_v1_template.json").read_text(encoding="utf-8"))
    shared_template = TTemplate(**template_doc["dimensions"])
    reference_path = Path(template_doc["reference_recording"])
    if sha256(reference_path) != template_doc["reference_sha256"]:
        raise RuntimeError("Human template reference recording differs from saved template provenance")
    with h5py.File(reference_path, "r") as data:
        shared_reference_area = segment_t(data["observations/images"][template_doc["reference_frame"]])["area"]
    references = {}
    images = {}
    masks = {}
    for pair in pairs:
        for family in ("real_capture_reference", "autoencoder_reconstruction"):
            path = ROOT / pair[family]["path"]
            if sha256(path) != pair[family]["sha256"]:
                raise RuntimeError(f"Paired source image changed: {path}")
            images[(pair["id"], family)] = load_rgb(path)
            masks[(pair["id"], family)] = segment_t(images[(pair["id"], family)])
        if pair["source_frame"] == 0:
            mask = masks[(pair["id"], "real_capture_reference")]
            template, pose = calibrate_template(mask["mask"])
            references[pair["episode"]] = {"template": template, "area": mask["area"],
                "reference_pair": pair["id"], "calibration_iou": pose["iou"],
                "visibility": "unverified", "contact_flags": contact_flags(images[(pair["id"], "real_capture_reference")], pose["mask"])}
    rows = []
    for mode in ("shared_human_v1", "episode_first_real_unverified"):
        for pair in pairs:
            template = shared_template if mode == "shared_human_v1" else references[pair["episode"]]["template"]
            reference_area = shared_reference_area if mode == "shared_human_v1" else references[pair["episode"]]["area"]
            for family in ("real_capture_reference", "autoencoder_reconstruction"):
                image, segmentation = images[(pair["id"], family)], masks[(pair["id"], family)]
                result = fit_pose(segmentation["mask"], template) if segmentation["valid"] else None
                predicted = result["mask"] if result else np.zeros_like(segmentation["mask"])
                contact = contact_flags(image, predicted)
                measurements = measure_shape(segmentation["mask"], predicted, tolerance_px=1.,
                    normalization_length_px=max(template.width, template.height), reference_area_px=reference_area,
                    possible_occlusion=contact["possible_occlusion"], segmentation_flags=segmentation["flags"])
                row = {"pair_id": pair["id"], "episode": pair["episode"], "source_frame": pair["source_frame"],
                       "image_family": family, "template_mode": mode, "segmentation_valid": bool(segmentation["valid"]),
                       "component_fraction": segmentation["component_fraction"], "orange_overlap_pixels": contact["orange_overlap_pixels"],
                       "gripper_nearby": contact["gripper_nearby"],
                       "cx": result["cx"] if result else None, "cy": result["cy"] if result else None,
                       "angle_deg": result["angle_deg"] if result else None, **measurements}
                rows.append(row)
            print("MEASURED", mode, pair["id"], flush=True)
    write_csv(BASE / "per_image_metrics.csv", rows)
    write_json(BASE / "per_image_metrics.json", rows)
    keys = ("shape_error", "tolerant_shape_error", "boundary_mean_px", "boundary_p95_px", "observed_area_px")
    paired = []
    for mode in ("shared_human_v1", "episode_first_real_unverified"):
        for pair in pairs:
            lookup = {row["image_family"]: row for row in rows if row["template_mode"] == mode and row["pair_id"] == pair["id"]}
            raw, recon = lookup["real_capture_reference"], lookup["autoencoder_reconstruction"]
            paired.append({"pair_id": pair["id"], "episode": pair["episode"], "source_frame": pair["source_frame"],
                           "template_mode": mode, "real_visibility_status": raw["visibility_status"],
                           "reconstruction_visibility_status": recon["visibility_status"],
                           **{f"delta_ae_minus_real_{key}": recon[key] - raw[key] if recon[key] is not None and raw[key] is not None else None for key in keys}})
    write_csv(BASE / "paired_deltas.csv", paired)
    write_json(BASE / "paired_deltas.json", paired)
    summaries = []
    for mode in ("shared_human_v1", "episode_first_real_unverified"):
        for family in ("real_capture_reference", "autoencoder_reconstruction"):
            subset = [row for row in rows if row["template_mode"] == mode and row["image_family"] == family]
            summaries.append({"template_mode": mode, "image_family": family, "images": len(subset),
                "valid_segmentation": sum(row["segmentation_valid"] for row in subset),
                "possible_occlusion": sum(row["visibility_status"] == "possible_occlusion" for row in subset),
                **{key: summary_stats([row[key] for row in subset]) for key in keys}})
    delta_summaries = [{"template_mode": mode, **{key: summary_stats([row[f"delta_ae_minus_real_{key}"] for row in paired if row["template_mode"] == mode]) for key in keys}}
                       for mode in ("shared_human_v1", "episode_first_real_unverified")]
    contact_sheets(pairs, rows)
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(), "pair_count": len(pairs), "metric_rows": len(rows),
        "scope": "Real-capture-reference vs encoder/decoder reconstruction; no dynamics and no object-shape ground truth.",
        "primary_template": {"mode": "shared_human_v1", "dimensions": asdict(shared_template), "reference_area_px": shared_reference_area},
        "secondary_templates": {str(episode): {**{key: value for key, value in ref.items() if key != "template"}, "dimensions": asdict(ref["template"])} for episode, ref in references.items()},
        "image_family_summaries": summaries, "paired_delta_summaries": delta_summaries,
        "segmentation_config": config_dict(), "fixed_tolerance_px": 1,
        "normalization": "fixed max(template.width,template.height) within each template condition",
        "pose_comparison": "Independent rigid fit perimage; no assumption that real and reconstruction poses are equal.",
        "calibration_caution": "Episode-first real references have unverified visibility, not manually certified clean references. Keep this sensitivity analysis separate from primary shared-template results.",
        "interpretation": "Signed deltas describe segmentation/template score changes caused by reconstruction, including photometric effects. They do not measure physical deformation, and residual magnitudes are not calibrated anomaly probabilities.",
        "analysis_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in [Path(__file__), ROOT / "shape_analysis/geometry.py", ROOT / "shape_analysis/metrics_v2.py", ROOT / "shape_analysis/segmentation.py"]},
        "elapsed_seconds": time.perf_counter() - start}
    write_json(BASE / "summary.json", summary)
    write_json(BASE / "status.json", {"phase": "complete", "pair_count": len(pairs), "metric_rows": len(rows), "finished_utc": datetime.now(timezone.utc).isoformat()})
    primary = delta_summaries[0]
    lines = ["# Real capture versus autoencoder reconstruction", "", "Status: complete.", "",
        "50 real-capture frames (10 time-stratified samples from each of five official real ALOHA episodes) were paired with 50 official encoder/consistency-decoder reconstructions. Each uses the same native128 square crop. No dynamics transition is used. These references have no object-shape or pose ground truth.", "",
        "`pairs_manifest.json` records source HDF5/frame/RGB hashes, original and cropped dimensions, PNG hashes, input checkpoint/config hashes, and decoder seed42. Identical decoder noise is reused perframe; the encoder condition differs. The decoder uses the checkpoint's three inference steps.", "",
        "## Primary comparison", "", "Every real and reconstructed image independently fits a rigid pose of the exact first-human-recording v1 template. Dimensions stay fixed across both image families. One-pixel tolerant discrepancy and boundary distances supplement raw 1-IoU; normalization uses the fixed maximum template dimension.", "",
        f"Across50pairs, median AE-minus-real raw1-IoU change is {primary['shape_error']['median']:.4f}; median one-pixel-tolerant change is {primary['tolerant_shape_error']['median']:.4f}. These are descriptive score changes, not physical deformation estimates or classification accuracy.", "",
        "## Calibration sensitivity", "", "A separate comparison freezes one template per episode from its first real frame. Those references have unverified visibility; this is not a certified clean-reference benchmark. These results are labeled `episode_first_real_unverified` and kept separate from `shared_human_v1`.", "",
        "## Artifacts", "", "- `images/`:100 lossless native128 RGB PNGs.", "- `episode_*_paired_contact_sheet.png`: all paired samples, realleft / reconstructionright.", "- `per_image_metrics.csv` / `.json`:200 measurements (100images under two calibration conditions), including quality states.", "- `paired_deltas.csv` / `.json`:signed reconstruction-minus-real differences.", "- `summary.json`:image-family summaries, paired summaries, calibration provenance, limitations.", "- `source_snapshots/`:modelconfig and exact sharedtemplate snapshot.", "",
        "Reproduce from the project root:", "", "```powershell", ".\\.venv\\Scripts\\python.exe experiments\\real_vs_reconstruction\\generate_pairs.py", ".\\.venv\\Scripts\\python.exe experiments\\real_vs_reconstruction\\analyze_pairs.py", "```", "",
        "Generation verifies and skips existing complete images. An incomplete generation is preserved for inspection instead of overwritten."]
    (BASE / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"phase": "complete", "pairs": len(pairs), "rows": len(rows), "elapsed_seconds": summary["elapsed_seconds"], "primary_paired_delta": primary}, indent=2), flush=True)


if __name__ == "__main__":
    main()
