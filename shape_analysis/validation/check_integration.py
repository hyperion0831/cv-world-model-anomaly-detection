"""Read-only audit of saved outputs plus tiny, explicitly synthetic CPU fixtures."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import traceback
import uuid

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from shape_analysis.analyze import analyze
from shape_analysis.annotation_io import validate_manifest
from shape_analysis.review import build_review

BATCH = ROOT / "analyses/scripted_batch_v2_20260922"
HUMAN = ROOT / "recordings/20260918T175116_5d9808/trajectory.hdf5"
HUMAN_SHA = "a7564969d1ab7a753c413dca8d0b8dc2b7b5801d6b42738b391e9995d4d9eb24"
CHECKS = []


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check(name, function):
    try:
        details = function()
        CHECKS.append({"name": name, "passed": True, "details": details})
        print("PASS", name, flush=True)
    except Exception as error:
        CHECKS.append({"name": name, "passed": False, "error": repr(error), "traceback": traceback.format_exc()})
        print("FAIL", name, repr(error), flush=True)


def expect_rejection(function):
    try:
        function()
    except ValueError as error:
        return {"rejection": str(error)}
    raise AssertionError("Invalid input was accepted")


def audit_inputs():
    assert digest(HUMAN) == HUMAN_SHA
    provenance = read_json(ROOT / "research/20260922_methods/data_provenance.json")
    files = []
    for item in provenance["files"]:
        observed = digest(ROOT / item["local_path"])
        assert observed == item["local_sha256"] == item["full_real_aloha_sha256"]
        files.append({"path": item["local_path"], "sha256": observed})
    plan = read_json(ROOT / "experiments/scripted_rollouts/dataset_manifest.json")
    with h5py.File(ROOT / plan["runs"][0]["trajectory"], "r") as source:
        recorded_inputs = json.loads(source.attrs["metadata_json"])["files_sha256"]
    model_inputs = []
    for name, expected in recorded_inputs.items():
        if name.endswith(".ckpt") or name.endswith("config.yaml"):
            observed = digest(ROOT / name)
            assert observed == expected, name
            model_inputs.append({"path": name, "sha256": observed})
    repo = ROOT / "interactive_world_sim"
    status = subprocess.check_output(["git", "status", "--porcelain"], cwd=repo, text=True).strip()
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    assert not status, status
    assert commit == "3ba69b41d070d7a56e79c287da5b24a7d90742aa"
    return {"human_sha256": digest(HUMAN), "official_val_files": files, "model_inputs": model_inputs,
            "official_git_status": "clean", "official_git_commit": commit}


def decode_video(path, expected_count):
    video = cv2.VideoCapture(str(path))
    assert video.isOpened(), path
    frames, dimensions = 0, None
    fps = video.get(cv2.CAP_PROP_FPS)
    try:
        while True:
            success, frame = video.read()
            if not success:
                break
            assert frame.ndim == 3 and frame.shape[-1] == 3 and frame.size
            dimensions = list(frame.shape)
            frames += 1
    finally:
        video.release()
    assert frames == expected_count, (str(path), frames, expected_count)
    assert abs(fps - 10.0) < 1e-5, fps
    return {"decoded_frames": frames, "shape": dimensions, "fps": fps}


def close(actual, expected, tolerance=1e-11):
    assert np.isclose(float(actual), float(expected), rtol=0, atol=tolerance), (actual, expected)


def audit_run(run, batch_summary, shared):
    source = ROOT / run["trajectory"]
    output = BATCH / run["id"]
    assert digest(source) == run["trajectory_sha256"]
    summary = read_json(output / "summary.json")
    assert summary == batch_summary["results"][run["id"]]
    assert read_json(output / "template.json") == shared
    assert summary["template_dimensions"] == shared["dimensions"]
    with (output / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with h5py.File(source, "r") as original, h5py.File(output / "analysis.hdf5", "r") as analysis:
        count = len(original["observations/images"])
        assert count == len(rows) == summary["frame_count"] == run["frames"]
        assert count == len(original["actions"]) + 1
        metadata = json.loads(original.attrs["metadata_json"])
        assert original.attrs["complete"] and metadata["source_type"] == "scripted_world_model_rollout"
        assert metadata["human_teleoperation"] is False
        assert metadata["episode"] == run["episode"] and metadata["seed"] == run["seed"]
        assert analysis.attrs["source_sha256"] == run["trajectory_sha256"]
        timestamps = original["observations/timestamp_unix"][:]
        assert np.isfinite(timestamps).all() and np.all(np.diff(timestamps) > 0)
        np.testing.assert_array_equal(timestamps, analysis["timestamp_unix"][:])
        observed = analysis["segmentation_masks"][:].astype(bool)
        fitted = analysis["template_masks"][:].astype(bool)
        corners = analysis["fitted_template_corners_xy"][:]
        assert observed.shape == fitted.shape == (count, 128, 128)
        assert corners.shape == (count, 8, 2)
        errors, tolerant, boundary_p95, flags = [], [], [], []
        cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
        for index, row in enumerate(rows):
            assert int(row["frame"]) == index
            assert (output / "frames" / f"frame_{index:04d}.png").is_file()
            close(row["timestamp_unix"], timestamps[index], 1e-6)
            close(row["elapsed_seconds"], timestamps[index] - timestamps[0])
            mask, template = observed[index], fitted[index]
            intersection, union = (mask & template).sum(), (mask | template).sum()
            close(row["segmented_area_px"], mask.sum())
            if row["shape_error"]:
                iou = intersection / union
                error = 1.0 - iou
                # At Euclidean radius 1 the exact neighborhood is the 5-pixel cross.
                near_template = cv2.dilate(template.astype(np.uint8), cross).astype(bool)
                near_mask = cv2.dilate(mask.astype(np.uint8), cross).astype(bool)
                tolerance_error = ((mask & ~near_template).sum() + (template & ~near_mask).sum()) / union
                close(row["template_iou"], iou)
                close(row["shape_error"], error)
                close(row["tolerant_shape_error"], tolerance_error)
                edges = np.linalg.norm(np.roll(corners[index], -1, axis=0) - corners[index], axis=1)
                if errors:
                    np.testing.assert_allclose(edges, first_edges, atol=3e-5, rtol=0)
                else:
                    first_edges = edges
                errors.append(error)
                tolerant.append(tolerance_error)
                boundary_p95.append(float(row["boundary_p95_px"]))
            flags.append(bool(row["review_flags"]))
        close(summary["mean_shape_error"], np.mean(errors))
        close(summary["max_shape_error"], max(errors))
        close(summary["mean_tolerant_shape_error"], np.mean(tolerant))
        close(summary["max_boundary_p95_px"], max(boundary_p95))
        assert summary["review_frame_count"] == sum(flags)
        assert summary["valid_fit_count"] == len(errors)
    report = (output / "report.html").read_text(encoding="utf-8")
    assert f"平均轮廓误差<b>{summary['mean_shape_error']:.4f}</b>" in report
    sequence = json.loads(re.search(r"const frames=(.*?);const slider", report).group(1))
    assert len(sequence) == len(rows)
    for index, entry in enumerate(sequence):
        assert entry["frame"] == index
        close(entry["error"], rows[index]["shape_error"])
        assert entry["flags"] == rows[index]["review_flags"]
    for target in re.findall(r'(?:src|href)="([^"#]+)"', report):
        assert (output / target).is_file(), target
    video = decode_video(output / "annotated_10fps.mp4", len(rows))
    preview = decode_video(source.with_name("preview_10fps.mp4"), len(rows))
    return {"frames": len(rows), "mask_iou_and_one_pixel_tolerance": "all rows independently verified",
            "rigid_corner_edge_lengths": "fixed within float32 tolerance", "summary_and_report": "match CSV",
            "annotated_video": video, "source_preview": preview, "source_sha256": digest(source)}


def audit_review():
    folder = ROOT / "reviews/pilot_79_frames_20260922"
    manifest = read_json(folder / "manifest.json")
    cases, sources = validate_manifest(manifest)
    assert len(cases) == 79 and len(sources) == 9
    assert "annotations" not in manifest
    for source in sources.values():
        assert digest(source["source"]) == source["sha256"]
        if Path(source["source"]).resolve() == HUMAN.resolve():
            assert source["source_type"] == "human_operated_recording"
        else:
            assert source["source_type"] == "scripted_world_model_rollout"
            assert source["metadata"]["human_teleoperation"] is False
    assets = set()
    for case in cases.values():
        assert not ({"shape", "visibility", "segmentation", "notes", "annotations"} & case.keys())
        assert case["source_type"] == sources[case["source_id"]]["source_type"]
        for key in ("image", "previous_image", "next_image", "reference_image", "segmentation_image"):
            assets.add(folder / case[key])
        with h5py.File(sources[case["source_id"]]["source"], "r") as data:
            png = cv2.imdecode(np.fromfile(folder / case["image"], dtype=np.uint8), cv2.IMREAD_COLOR)
            np.testing.assert_array_equal(cv2.cvtColor(png, cv2.COLOR_BGR2RGB), data["observations/images"][case["frame"]])
    for path in assets:
        assert path.is_file()
        assert cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR) is not None
    page = (folder / "review.html").read_text(encoding="utf-8")
    assert "const labels={}" in page
    assert "REVIEW_MANIFEST_JSON" not in page
    embedded = json.loads(re.search(r"const manifest=(.*?);\s*const byId", page, re.S).group(1))
    assert embedded == manifest
    return {"cases": len(cases), "sources": len(sources), "unique_assets_decoded": len(assets),
            "current_images_match_HDF5": True, "labels_initially_empty": True,
            "browser_interaction": "not tested by this script"}


def fixture_hdf(path, visible, timestamps, reference):
    frames = np.stack([reference.copy() if show else np.zeros_like(reference) for show in visible])
    with h5py.File(path, "x") as data:
        data.attrs["complete"] = True
        data.attrs["metadata_json"] = json.dumps({"source_type": "synthetic_integration_fixture", "human_teleoperation": False})
        data.create_dataset("observations/images", data=frames)
        data.create_dataset("observations/timestamp_unix", data=np.asarray(timestamps, dtype=float))
        data.create_dataset("actions", data=np.zeros((len(frames) - 1, 4), np.float32))


def audit_missing_frame(fixture, template, blank_index):
    output = fixture.parent / (fixture.stem + "_analysis")
    analyze(fixture, output, template_path=template)
    with (output / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    missing = rows[blank_index]
    assert missing["shape_error"] == missing["template_iou"] == ""
    assert missing["tolerant_shape_error"] == missing["boundary_p95_px"] == ""
    assert missing["measurement_status"] == "missing_mask"
    assert "empty_observed_mask" in missing["review_flags"]
    assert all(row["area_change_pct"] == "" for row in rows) if blank_index == 0 else True
    assert read_json(output / "summary.json")["valid_fit_count"] == len(rows) - 1
    assert (output / "report.html").is_file()
    decode_video(output / "annotated_10fps.mp4", len(rows))
    return {"blank_frame": blank_index, "rows": len(rows), "blank_scores": "unavailable", "output": str(output.relative_to(ROOT))}


def audit_all_missing(fixture, template):
    output = fixture.parent / "all_blank_analysis"
    analyze(fixture, output, template_path=template)
    summary = read_json(output / "summary.json")
    assert summary["valid_fit_count"] == 0
    assert summary["mean_shape_error"] is summary["mean_tolerant_shape_error"] is None
    with (output / "metrics.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert all(row["shape_error"] == row["tolerant_shape_error"] == "" for row in rows)
    assert "平均轮廓误差<b>不可用</b>" in (output / "report.html").read_text(encoding="utf-8")
    decode_video(output / "annotated_10fps.mp4", len(rows))
    return {"frames": len(rows), "valid_fits": 0, "scores": "unavailable; never zero-normal"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edge-only", action="store_true", help="Carry forward prior full artifact audit and rerun changed edge cases only.")
    args = parser.parse_args()
    plan = read_json(ROOT / "experiments/scripted_rollouts/dataset_manifest.json")
    batch = read_json(BATCH / "batch_summary.json")
    template = Path(batch["template"])
    shared = read_json(template)
    check("official_and_human_inputs_unchanged", audit_inputs)
    check("batch_total_and_template_identity", lambda: audit_batch_identity(plan, batch, template))
    if args.edge_only:
        previous = read_json(Path(__file__).with_name("integration_validation.json"))
        carried = [entry for entry in previous["checks"] if entry["name"].startswith("saved_artifacts_") or entry["name"] == "review_assets_provenance_and_blank_labels"]
        assert len(carried) == 9 and all(entry["passed"] for entry in carried)
        CHECKS.extend({**entry, "carried_forward_from_utc": entry.get("carried_forward_from_utc", previous["checked_utc"])} for entry in carried)
    else:
        for run in plan["runs"]:
            if run["status"] == "complete":
                check("saved_artifacts_" + run["id"], lambda run=run: audit_run(run, batch, shared))
        check("review_assets_provenance_and_blank_labels", audit_review)
    check("historical_batch_code_snapshot_integrity", audit_snapshots)
    fixture_dir = Path(__file__).parent / "integration_fixtures" / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid.uuid4().hex[:6])
    fixture_dir.mkdir(parents=True)
    (fixture_dir / "TEST_ONLY.txt").write_text("Synthetic edge-case fixtures for software validation; not human annotations, real demonstrations, or a shape benchmark.\n", encoding="utf-8")
    with h5py.File(HUMAN, "r") as data:
        reference = data["observations/images"][0]
    for name, visible, times in (("first_blank", [False, True], [10., 11.]),
                                 ("middle_blank", [True, False, True], [10., 11., 12.]),
                                 ("all_blank", [False, False], [10., 11.]),
                                 ("nan_timestamp", [True, True], [10., float("nan")]),
                                 ("decreasing_timestamp", [True, True], [10., 9.])):
        fixture_hdf(fixture_dir / (name + ".hdf5"), visible, times, reference)
    check("shared_template_first_frame_missing", lambda: audit_missing_frame(fixture_dir / "first_blank.hdf5", template, 0))
    check("shared_template_intermediate_frame_missing", lambda: audit_missing_frame(fixture_dir / "middle_blank.hdf5", template, 1))
    check("shared_template_all_frames_missing", lambda: audit_all_missing(fixture_dir / "all_blank.hdf5", template))
    for name in ("nan_timestamp", "decreasing_timestamp"):
        fixture = fixture_dir / (name + ".hdf5")
        check("analyze_rejects_" + name, lambda fixture=fixture: expect_rejection(lambda: analyze(fixture, fixture_dir / (fixture.stem + "_analysis"), template_path=template)))
        check("review_rejects_" + name, lambda fixture=fixture: expect_rejection(lambda: build_review([{"source": str(fixture), "frame": 0}], fixture_dir / (fixture.stem + "_review"))))
    source = fixture_dir / "middle_blank.hdf5"
    for hash_key in ("source_sha256", "trajectory_sha256"):
        candidates = [{"source": str(source), "frame": 0, hash_key: digest(source)},
                      {"source": str(source), "frame": 0, hash_key: "f" * 64}]
        check("review_rejects_duplicate_wrong_" + hash_key,
              lambda candidates=candidates, hash_key=hash_key: expect_rejection(lambda: build_review(candidates, fixture_dir / ("wrong_" + hash_key))))
        blank_hash = [{"source": str(source), "frame": 0, hash_key: ""}]
        check("review_rejects_explicit_empty_" + hash_key,
              lambda blank_hash=blank_hash, hash_key=hash_key: expect_rejection(lambda: build_review(blank_hash, fixture_dir / ("empty_" + hash_key))))
    for index, value in enumerate((True, 0.5)):
        check("review_rejects_noninteger_frame_" + str(index), lambda value=value, index=index: expect_rejection(lambda: build_review([{"source": str(source), "frame": value}], fixture_dir / f"invalid_frame_{index}")))
    conflicting = [{"source": str(source), "frame": 0, "source_type": "human_operated_recording"}]
    check("review_rejects_false_source_type", lambda: expect_rejection(lambda: build_review(conflicting, fixture_dir / "false_source_type")))
    config = read_json(BATCH / "configuration.json")
    drift = {name: {"batch_sha256": expected, "current_sha256": digest(ROOT / "shape_analysis" / name),
                    "matches_current": digest(ROOT / "shape_analysis" / name) == expected}
             for name, expected in config["source_code_sha256"].items()}
    for name, record in drift.items():
        snapshot = ROOT / "research/code_snapshots/scripted_batch_v2_20260922" / name
        if snapshot.is_file():
            record["snapshot"] = str(snapshot.relative_to(ROOT))
            record["snapshot_sha256"] = digest(snapshot)
            record["snapshot_matches_batch"] = digest(snapshot) == record["batch_sha256"]
    payload = {"schema": "pusht-integration-validation-v1", "checked_utc": datetime.now(timezone.utc).isoformat(),
               "passed": all(item["passed"] for item in CHECKS), "checks": CHECKS,
               "mode": "focused edge rerun; full artifact checks explicitly carried forward" if args.edge_only else "full artifact and edge audit",
               "historical_batch_code": drift, "fixture_directory": str(fixture_dir.relative_to(ROOT)),
               "scope": "CPU-only: saved masks, CSV/report math, original hashes, all MP4 frames, review image identity, isolated invalid/missing-input cases. No 623-frame pose refitting, no GPU, no actual browser test."}
    output = Path(__file__).with_name("integration_validation.json")
    if output.is_file():
        previous = read_json(output)
        payload["previous_runs"] = previous.get("previous_runs", []) + [{
            "checked_utc": previous["checked_utc"], "passed": previous["passed"],
            "failed_checks": [entry["name"] for entry in previous["checks"] if not entry["passed"]],
            "fixture_directory": previous["fixture_directory"],
        }]
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(output, flush=True)
    return 0 if payload["passed"] else 1


def audit_batch_identity(plan, batch, template):
    config = read_json(BATCH / "configuration.json")
    assert digest(ROOT / "experiments/scripted_rollouts/dataset_manifest.json") == config["manifest_sha256"]
    assert digest(template) == config["template_sha256"]
    assert sum(run["frames"] for run in plan["runs"] if run["status"] == "complete") == batch["frame_count"] == 623
    assert batch["run_count"] == len(batch["results"]) == 8
    assert batch["source_type"] == plan["source_type"] == "scripted_world_model_rollout"
    return {"frames": 623, "runs": 8, "template_sha256": digest(template), "manifest_sha256": config["manifest_sha256"]}


def audit_snapshots():
    config = read_json(BATCH / "configuration.json")
    result = []
    for name, expected in config["source_code_sha256"].items():
        path = ROOT / "research/code_snapshots/scripted_batch_v2_20260922" / name
        observed = digest(path)
        assert observed == expected, name
        result.append({"path": str(path.relative_to(ROOT)), "sha256": observed})
    return result


if __name__ == "__main__":
    raise SystemExit(main())
