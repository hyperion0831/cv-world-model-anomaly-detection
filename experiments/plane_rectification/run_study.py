"""Bounded assumed-plane experiment, independent of the production analysis.

The stored camera mapping is verified, but table/T-top parallelism to world XY
is an unverified hypothesis. No object-shape ground truth is inferred from it.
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
from experiments.plane_rectification.homography import build_rectification, json_safe, plane_projection, project, rectify
from shape_analysis.geometry import TTemplate, calibrate_template, fit_pose, polygon_vertices
from shape_analysis.metrics_v2 import measure_shape
from shape_analysis.segmentation import contact_flags, segment_t

FAMILIES = ("real_capture_reference", "autoencoder_reconstruction")
CONDITIONS = ("native_original", "assumed_plane_rectified", "roundtrip_interpolation_control")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(name, value):
    (BASE / name).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def save_csv(name, rows):
    with (BASE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: ";".join(v) if isinstance(v, list) else v for k, v in row.items()} for row in rows)


def stats(values):
    a = np.asarray([v for v in values if v is not None], dtype=float)
    return {"count": len(a), "min": float(a.min()), "median": float(np.median(a)),
            "mean": float(a.mean()), "p95": float(np.percentile(a, 95)), "max": float(a.max())} if len(a) else {"count": 0}


def load_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Unreadable image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def save_rgb(path, image):
    if not cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR)):
        raise RuntimeError(f"Could not save {path}")


def variants(rgb, spec):
    rect, valid = rectify(rgb, spec)
    back = cv2.warpPerspective(rect, spec["rectified_to_native"], (128, 128), flags=cv2.INTER_LINEAR)
    back_valid = cv2.warpPerspective(valid.astype(np.uint8), spec["rectified_to_native"], (128, 128), flags=cv2.INTER_NEAREST) > 0
    return {CONDITIONS[0]: (rgb, np.ones((128, 128), bool)), CONDITIONS[1]: (rect, valid), CONDITIONS[2]: (back, back_valid)}


def camera_and_math_checks(pairs):
    audits, k0, e0 = [], None, None
    for episode in range(5):
        pair = next(p for p in pairs if p["episode"] == episode)
        path = ROOT / pair["source_hdf5"]
        if sha(path) != pair["source_hdf5_sha256"]:
            raise RuntimeError("Source HDF5 changed")
        with h5py.File(path, "r") as data:
            k = data["obs/images/camera_1_intrinsics"][:]
            e = data["obs/images/camera_1_extrinsics"][:]
            bases = data["obs/world_t_robot_base"][:]
        if k0 is None:
            k0, e0 = k[0], e[0]
        item = {"episode": episode, "source_hdf5": str(path), "source_sha256": pair["source_hdf5_sha256"],
                "K_constant": bool(np.array_equal(k, np.broadcast_to(k[0], k.shape))),
                "E_constant": bool(np.array_equal(e, np.broadcast_to(e[0], e.shape))),
                "K_equal_episode0": bool(np.array_equal(k[0], k0)), "E_equal_episode0": bool(np.array_equal(e[0], e0)),
                "robot_base_normals_parallel_world_z": bool(np.allclose(bases[:, :, :3, 2], [0, 0, 1], atol=1e-6))}
        assert all(item[key] for key in ("K_constant", "E_constant", "K_equal_episode0", "E_equal_episode0", "robot_base_normals_parallel_world_z"))
        audits.append(item)
    spec = build_rectification(k0, e0)
    c = spec["camera_center_world"]
    xy = project(np.linalg.inv(spec["world_plane_to_native"]), [[25, 25], [64, 64], [102, 102], [102, 25]])
    heights = []
    for height in (0., .02, .05, .10):
        hp = plane_projection(spec["K_native"], e0, height)
        observed = project(hp, xy)
        recovered = project(np.linalg.inv(spec["world_plane_to_native"]), observed)
        scale = (0 - c[2]) / (height - c[2])
        expected = c[:2] + scale * (xy - c[:2])
        error = float(np.max(np.abs(expected - recovered)))
        assert error < 1e-8
        heights.append({"true_parallel_plane_height": height, "assumed_height": 0., "uniform_scale": float(scale), "max_xy_identity_error": error})
    rejected = {}
    for label, kwargs in (("plane_through_camera", {"plane_height": float(c[2])}),
                          ("plane_behind_camera", {"plane_height": float(c[2] + .2)})):
        try:
            build_rectification(k0, e0, **kwargs)
        except ValueError as error:
            rejected[label] = str(error)
        else:
            raise AssertionError(f"Invalid geometry accepted: {label}")
    projected = project(spec["world_plane_to_native"], xy)
    transformed = project(spec["native_to_rectified"], projected)
    expected = project(spec["world_plane_to_rectified"], xy)
    correspondence_error = float(np.max(np.abs(transformed - expected)))
    assert correspondence_error < 1e-8
    doc = {"camera_id": 1, "verified_convention": "E maps world to camera; single_realsense.py constructs board2cam @ world2board.",
        "plane_hypothesis": "The T top/table surface is parallel to the ChArUco/world XY plane. This is NOT independently verified by metadata or official source.",
        "world_height": "Assume z=0 only as a rectification gauge. Unknown constant parallel height changes recovered XY by uniform scale and translation, not shape.",
        "lens_distortion": "Official calibration uses lens coefficients, but HDF5 does not store them and raw capture is not explicitly undistorted. Pinhole-only approximation.",
        "base_pose_warning": "calibrate_robot.py labels the base transforms as pose manual guess. Base normals are supporting convention evidence, not precise object/camera GT.",
        "crop": "480x640 -> square480 with left80, top0 ->128. OpenCV pixel-center resize convention is included.",
        "density_policy": "sqrt(abs(det(center plane-to-native Jacobian))) preserves center area density; 128x128 output does not create additional information.",
        "camera_audits": audits, "homography": json_safe(spec), "parallel_height_checks": heights,
        "invalid_geometry_rejections": rejected, "max_homography_point_identity_error_px": correspondence_error,
        "primary_source": "https://github.com/WangYixuan12/interactive_world_sim/blob/3ba69b41d070d7a56e79c287da5b24a7d90742aa/interactive_world_sim/real_world/single_realsense.py#L492-L505"}
    save_json("camera_geometry.json", doc)
    return spec


def score(rgb, valid, template, reference_area):
    segmentation = segment_t(rgb)
    pose = fit_pose(segmentation["mask"], template) if segmentation["valid"] else None
    mask = pose["mask"] if pose else np.zeros((128, 128), bool)
    contact = contact_flags(rgb, mask)
    invalid = int(np.count_nonzero(mask & ~valid))
    flags = segmentation["flags"] + (["template_overlaps_unavailable_warp_source"] if invalid else [])
    measurements = measure_shape(segmentation["mask"], mask, tolerance_px=1.,
        normalization_length_px=max(template.width, template.height), reference_area_px=reference_area,
        possible_occlusion=contact["possible_occlusion"], segmentation_flags=flags)
    return {"segmentation_valid": bool(segmentation["valid"]), "component_fraction": segmentation["component_fraction"],
            "orange_overlap_pixels": contact["orange_overlap_pixels"], "gripper_nearby": contact["gripper_nearby"],
            "invalid_source_pixels_under_template": invalid,
            "cx": pose["cx"] if pose else None, "cy": pose["cy"] if pose else None,
            "angle_deg": pose["angle_deg"] if pose else None, **measurements}


def synthetic_controls(spec):
    # These controls have known rigid shape and pinhole projection. Real images do not.
    density = spec["native_equivalent_pixels_per_assumed_meter"]
    metric = TTemplate(33/density, 33/density, 8.5/density, 8.5/density)
    rows, samples = [], []
    for native_center in ((30, 30), (64, 64), (98, 98)):
        xy = project(np.linalg.inv(spec["world_plane_to_native"]), [native_center])[0]
        for angle in (0, 30, 60, 90, 120, 150):
            vertices = polygon_vertices(metric, float(xy[0]), float(xy[1]), angle)
            projected = project(spec["world_plane_to_native"], vertices)
            recovered = project(spec["native_to_rectified"], projected)
            exact = project(spec["world_plane_to_rectified"], vertices)
            point_error = float(np.max(np.abs(exact - recovered)))
            assert point_error < 1e-8
            # Independent polygon rasterization at4x followed by area downsampling.
            canvas = np.zeros((512, 512), np.uint8)
            cv2.fillPoly(canvas, [np.round((projected + .5)*4 - .5).astype(np.int32)], 255)
            native = cv2.resize(canvas, (128, 128), interpolation=cv2.INTER_AREA)
            rect = cv2.warpPerspective(native, spec["native_to_rectified"], (128, 128), flags=cv2.INTER_LINEAR)
            sample = {"center": native_center, "world_angle": angle, "native": native, "rectified": rect, "point_error": point_error}
            samples.append(sample)
    # One fixed shape calibration per image condition, from the same center/reference angle.
    reference = next(s for s in samples if s["center"] == (64, 64) and s["world_angle"] == 0)
    templates = {condition: calibrate_template(reference[condition] >= 128)[0] for condition in ("native", "rectified")}
    for item in samples:
        for condition, template in templates.items():
            mask = item[condition] >= 128
            pose = fit_pose(mask, template)
            metric_row = measure_shape(mask, pose["mask"], tolerance_px=1., normalization_length_px=max(template.width, template.height))
            rows.append({"source_type": "synthetic_known_plane_rigid_T", "native_center_x": item["center"][0], "native_center_y": item["center"][1],
                         "world_angle_deg": item["world_angle"], "condition": condition, "point_identity_error_px": item["point_error"], **metric_row})
    sheet = Image.new("RGB", (6*256, 3*160+38), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 13)
    draw.text((8, 8), "KNOWN SYNTHETIC PLANAR T: native (left) / assumed-plane rectification (right), displayed at native128", font=font, fill="black")
    for i, item in enumerate(samples):
        x, y = (i % 6)*256, 38 + (i//6)*160
        for j, condition in enumerate(("native", "rectified")):
            panel = Image.fromarray(item[condition]).convert("RGB")
            sheet.paste(panel, (x+j*128, y))
        draw.text((x+3, y+134), f"center={item['center']} angle={item['world_angle']}", font=font, fill="black")
    sheet.save(BASE / "synthetic_projection_controls.png")
    summaries = {c: {key: stats([r[key] for r in rows if r["condition"] == c]) for key in ("shape_error", "tolerant_shape_error", "boundary_mean_px")} for c in templates}
    assert max(r["tolerant_shape_error"] for r in rows if r["condition"] == "rectified") < .025
    save_json("synthetic_controls.json", {"known_ground_truth_applies_only_to_these_controls": True,
        "supersampling": "4x polygon rasterization then native128 INTER_AREA; rectification uses INTER_LINEAR.",
        "count": len(samples), "templates": {c: asdict(t) for c, t in templates.items()}, "summaries": summaries, "rows": rows})
    save_csv("synthetic_controls.csv", rows)
    return summaries


def harmonic_description(rows, baseline):
    output = []
    for family in FAMILIES:
        for condition in CONDITIONS:
            subset = [r for r in rows if r["image_family"] == family and r["condition"] == condition]
            angles = np.radians([baseline[(r["pair_id"], family)]["angle_deg"] for r in subset])
            y = np.array([r["shape_error"] for r in subset])
            x = np.column_stack([np.ones(len(y)), np.sin(2*angles), np.cos(2*angles), np.sin(4*angles), np.cos(4*angles)])
            coefficients = np.linalg.lstsq(x, y, rcond=None)[0]
            pred = x @ coefficients
            sst = np.sum((y-y.mean())**2)
            output.append({"image_family": family, "condition": condition, "images": len(y),
                "angle_source": "independent original-image rigid fit, common across conditions",
                "basis": ["constant", "sin2theta", "cos2theta", "sin4theta", "cos4theta"],
                "coefficients": coefficients.tolist(), "descriptive_in_sample_r_squared": float(1-np.sum((y-pred)**2)/sst),
                "caution": "Descriptive only: five correlated episodes, position/visibility confounded; no hypothesis test or generalization claim."})
    return output


def plots_and_sheets(pairs, rows, paths):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lookup = {(r["pair_id"], r["image_family"], r["condition"]): r for r in rows}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), constrained_layout=True)
    for col, family in enumerate(FAMILIES):
        native = [lookup[(p["id"], family, CONDITIONS[0])] for p in pairs]
        rect = [lookup[(p["id"], family, CONDITIONS[1])] for p in pairs]
        color = [p["episode"] for p in pairs]
        axes[0,col].scatter([r["shape_error"] for r in native], [r["shape_error"] for r in rect], c=color, cmap="tab10", s=28)
        limit = max(.2, max(r["shape_error"] for r in native+rect)*1.06)
        axes[0,col].plot([0,limit],[0,limit],"--",color="gray",linewidth=1)
        axes[0,col].set(xlabel="Original 1-IoU", ylabel="Rectified 1-IoU", title=family.replace("_", " "), xlim=(0,limit), ylim=(0,limit))
        for condition, marker, label in ((CONDITIONS[0], "o", "Original"), (CONDITIONS[1], "x", "Rectified")):
            values = [lookup[(p["id"], family, condition)] for p in pairs]
            axes[1,col].scatter([r["angle_deg"] for r in native], [r["shape_error"] for r in values], s=20, marker=marker, alpha=.75, label=label)
        axes[1,col].set(xlabel="Original fitted angle (degrees)", ylabel="1-IoU")
        axes[1,col].legend()
    fig.suptitle("Assumed world-XY plane; descriptive scores, no physical-shape ground truth")
    fig.savefig(BASE / "paired_score_comparison.png", dpi=160)
    plt.close(fig)
    font = ImageFont.truetype("C:/Windows/Fonts/arial.ttf", 14)
    for episode in range(5):
        selected = [p for p in pairs if p["episode"] == episode][::3]
        sheet = Image.new("RGB", (6*192, len(selected)*225+45), "white")
        draw = ImageDraw.Draw(sheet)
        draw.text((8, 8), f"Episode{episode}: REAL original / rectified / roundtrip | AE original / rectified / roundtrip", font=font, fill="black")
        for rowidx, pair in enumerate(selected):
            y = 45+rowidx*225
            for fidx, family in enumerate(FAMILIES):
                for cidx, condition in enumerate(CONDITIONS):
                    x = (fidx*3+cidx)*192
                    image = Image.open(paths[(pair["id"], family, condition)]).convert("RGB").resize((192,192), Image.Resampling.NEAREST)
                    sheet.paste(image, (x,y))
                    r = lookup[(pair["id"],family,condition)]
                    draw.text((x+3,y+194), f"f{pair['source_frame']} err={r['shape_error']:.3f}", font=font, fill="black")
        sheet.save(BASE / f"episode_{episode}_conditions.png")


def main():
    started = time.perf_counter()
    (BASE / "images").mkdir(exist_ok=True)
    save_json("status.json", {"phase": "running", "started_utc": datetime.now(timezone.utc).isoformat()})
    pair_path = ROOT / "experiments/real_vs_reconstruction/pairs_manifest.json"
    pairs = json.loads(pair_path.read_text(encoding="utf-8"))["pairs"]
    spec = camera_and_math_checks(pairs)
    ref_path = ROOT / "analyses/first_baseline_20260922/template.json"
    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    assert sha(ref["reference_recording"]) == ref["reference_sha256"]
    with h5py.File(ref["reference_recording"], "r") as data:
        reference = data["observations/images"][ref["reference_frame"]]
    references, templates, areas = {}, {}, {}
    for condition, (rgb, valid) in variants(reference, spec).items():
        segmentation = segment_t(rgb)
        template, pose = calibrate_template(segmentation["mask"]) if condition != CONDITIONS[0] else (TTemplate(**ref["dimensions"]), None)
        templates[condition], areas[condition] = template, segmentation["area"]
        path = BASE / "images" / f"calibration_{condition}.png"
        save_rgb(path, rgb)
        references[condition] = {"dimensions": asdict(template), "reference_area_px": areas[condition],
            "calibration_iou": pose["iou"] if pose else ref["reference_iou"], "path": str(path.relative_to(ROOT)), "sha256": sha(path),
            "reference_visibility": "unverified", "same_reference_frame": True}
    previous = json.loads((ROOT / "experiments/real_vs_reconstruction/per_image_metrics.json").read_text(encoding="utf-8"))
    baseline = {(r["pair_id"], r["image_family"]): r for r in previous if r["template_mode"] == "shared_human_v1"}
    rows, paths, image_manifest = [], {}, []
    for pair in pairs:
        for family in FAMILIES:
            source = ROOT / pair[family]["path"]
            assert sha(source) == pair[family]["sha256"]
            rgb = load_rgb(source)
            for condition, (image, valid) in variants(rgb, spec).items():
                if condition == CONDITIONS[0]:
                    path = source
                    measurement = {key: value for key, value in baseline[(pair["id"],family)].items() if key not in ("pair_id","episode","source_frame","image_family","template_mode")}
                    measurement["invalid_source_pixels_under_template"] = 0
                else:
                    path = BASE / "images" / f"{pair['id']}_{family}_{condition}.png"
                    save_rgb(path, image)
                    measurement = score(image, valid, templates[condition], areas[condition])
                paths[(pair["id"],family,condition)] = path
                row = {"pair_id": pair["id"], "episode": pair["episode"], "source_frame": pair["source_frame"], "image_family": family, "condition": condition, **measurement}
                # Force identical field ordering for CSV across original and new metrics.
                if rows:
                    row = {key: row[key] for key in rows[0]}
                rows.append(row)
                image_manifest.append({"pair_id":pair["id"], "image_family":family, "condition":condition,
                    "path": str(path.relative_to(ROOT)), "sha256":sha(path), "source_png_sha256":pair[family]["sha256"]})
        print("MEASURED", pair["id"], flush=True)
    save_json("per_image_metrics.json", rows)
    save_csv("per_image_metrics.csv", rows)
    save_json("image_manifest.json", {"pair_manifest": str(pair_path.relative_to(ROOT)), "pair_manifest_sha256":sha(pair_path), "images":image_manifest})
    lookup = {(r["pair_id"],r["image_family"],r["condition"]):r for r in rows}
    metrics = ("shape_error","tolerant_shape_error","boundary_mean_px","boundary_p95_px","observed_area_px")
    deltas = []
    for pair in pairs:
        for family in FAMILIES:
            original = lookup[(pair["id"],family,CONDITIONS[0])]
            for condition in CONDITIONS[1:]:
                altered = lookup[(pair["id"],family,condition)]
                deltas.append({"pair_id":pair["id"],"episode":pair["episode"],"source_frame":pair["source_frame"],"image_family":family,"condition":condition,
                    **{f"delta_vs_original_{m}":altered[m]-original[m] for m in metrics}})
    save_json("paired_condition_deltas.json",deltas)
    save_csv("paired_condition_deltas.csv",deltas)
    summaries = [{"image_family":family,"condition":condition,"images":50,
        "valid_segmentation":sum(r["segmentation_valid"] for r in rows if r["image_family"]==family and r["condition"]==condition),
        "possible_occlusion":sum(r["visibility_status"]=="possible_occlusion" for r in rows if r["image_family"]==family and r["condition"]==condition),
        "invalid_source_overlap_count":sum(r["invalid_source_pixels_under_template"]>0 for r in rows if r["image_family"]==family and r["condition"]==condition),
        **{m:stats([r[m] for r in rows if r["image_family"]==family and r["condition"]==condition]) for m in metrics}}
        for family in FAMILIES for condition in CONDITIONS]
    delta_summaries = [{"image_family":family,"condition":condition,
        **{m:stats([r[f"delta_vs_original_{m}"] for r in deltas if r["image_family"]==family and r["condition"]==condition]) for m in metrics}}
        for family in FAMILIES for condition in CONDITIONS[1:]]
    save_json("preliminary_summary.json", {"image_family_summaries":summaries,"paired_delta_summaries":delta_summaries})
    print("PAIR_METRICS_COMPLETE", json.dumps(delta_summaries), flush=True)
    synthetic = synthetic_controls(spec)
    plots_and_sheets(pairs,rows,paths)
    summary = {"created_utc":datetime.now(timezone.utc).isoformat(),"status":"complete","pairs":50,"images":100,"metric_rows":len(rows),
        "experimental_only":True,"production_integrated":False,"uses_gpu":False,
        "assumption":"T top plane parallel to calibration-board/world XY; not independently verified.",
        "camera_tilt_degrees":spec["camera_tilt_from_negative_world_z_degrees"],
        "source_template":ref,"condition_templates":references,"image_family_summaries":summaries,"paired_delta_summaries":delta_summaries,
        "orientation_description":harmonic_description(rows,baseline),"synthetic_controls":synthetic,
        "fit_policy":"Independent rigid pose perimage; each condition has one fixed shape calibrated from the SAME human-world-model reference frame. No perimage size adjustment.",
        "baseline_policy":"Original condition reuses hash-verified pair images and exact shared_human_v1 measurements from real_vs_reconstruction.",
        "baseline_metrics_sha256":sha(ROOT/"experiments/real_vs_reconstruction/per_image_metrics.json"),
        "interpolation_control":"G then inverseG with two bilinear resamples; net geometric transform is identity. It is an interpolation sensitivity check, not an exact matched blur control.",
        "limits":["No T shape/pose GT for real captures", "Unknown lens distortion", "Unverified plane parallelism", "Unverified visibility even when orange flag absent", "Condition-specific once-calibration and segmentation can affect scores", "All images128x128; rectification adds no information", "Five correlated episodes; descriptive comparison only"],
        "analysis_sha256":{str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),BASE/"homography.py",ROOT/"shape_analysis/geometry.py",ROOT/"shape_analysis/metrics_v2.py",ROOT/"shape_analysis/segmentation.py")},
        "elapsed_seconds":time.perf_counter()-started}
    save_json("summary.json",summary)
    save_json("status.json",{"phase":"complete","finished_utc":datetime.now(timezone.utc).isoformat(),"metric_rows":len(rows),"synthetic_cases":18})
    print(json.dumps({"complete":True,"elapsed_seconds":summary["elapsed_seconds"],"synthetic":synthetic},indent=2),flush=True)


if __name__ == "__main__":
    main()
