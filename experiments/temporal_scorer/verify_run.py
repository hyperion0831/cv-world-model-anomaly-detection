"""Independently verify a completed scorer run; never train or tune anything.

Run after extraction, training, and assessment have finished. The only output is
RUN/verification.json. Counts follow the source files, not an assumed episode
length. These checks establish pipeline integrity, not physical accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
from urllib.parse import unquote, urlsplit
import zipfile

import h5py
import numpy as np
import torch

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
from model import score_windows

REVISION = "6c3010b4d8c0fae8b683856ca1c550869d5bdb04"
HUMAN_SHA = "a7564969d1ab7a753c413dca8d0b8dc2b7b5801d6b42738b391e9995d4d9eb24"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return float("nan")


def truth(value):
    return str(value).strip().lower() in {"true", "1", "yes"}


def penalty(row):
    residual = number(row.get("shape_error"))
    return int(residual > .1) if np.isfinite(residual) else None


def usable(row):
    """Recompute the specified policy without using dataset/extractor helpers."""
    pose = [number(row.get(k)) for k in ("cx_px", "cy_px", "angle_deg")]
    residual = number(row.get("shape_error"))
    area = number(row.get("area", row.get("segmented_area_px")))
    fraction = number(row.get("component_fraction"))
    border = truth(row.get("touches_border")) or "touches_image_border" in str(row.get("review_flags", ""))
    return bool(np.isfinite(pose).all() and np.isfinite(residual) and residual <= .2
                and np.isfinite(area) and area >= 40 and np.isfinite(fraction) and fraction >= .9
                and not border and not truth(row.get("possible_occlusion"))
                and ("segmentation_valid" not in row or truth(row["segmentation_valid"])))


def accepted_starts(rows, timestamps_required):
    accepted = set()
    for i in range(max(0, len(rows) - 4)):
        part = rows[i:i + 5]
        frames = [int(r["frame"]) for r in part]
        if frames != list(range(frames[0], frames[0] + 5)) or not all(usable(r) for r in part):
            continue
        stamps = np.array([number(r.get("timestamp_unix")) for r in part])
        if timestamps_required and (not np.isfinite(stamps).all() or np.any(np.diff(stamps) <= 0)):
            continue
        accepted.add(frames[0])
    return accepted


def close(actual, expected, name, atol=1e-10):
    require(np.isfinite(actual) and np.isfinite(expected) and abs(actual - expected) <= atol,
            f"{name}: {actual!r} != {expected!r}")


def verify_sources(dataset_manifest):
    path = ROOT / dataset_manifest["state_manifest"]
    require(digest(path) == dataset_manifest["state_manifest_sha256"], "State manifest hash changed")
    manifest = read_json(path)
    require(manifest["status"] == "complete", "State extraction is incomplete")
    require(len(manifest["sequences"]) == 15, "Expected fifteen source episodes")
    source_manifest = read_json(ROOT / manifest["summary"]["source_manifest"])
    require(source_manifest["status"] == "verified", "Source download is not verified")
    require(digest(ROOT / manifest["summary"]["source_manifest"]) == manifest["summary"]["source_manifest_sha256"], "Source inventory hash changed")
    fetched = {s["sequence_id"]: s for s in source_manifest["sequences"]}
    rows_by_group, sources = {}, {}
    total = valid = 0
    for source in manifest["sequences"]:
        group = source["sequence_id"]
        require(group not in sources, f"Duplicate sequence id {group}")
        require(source["source_revision"] == REVISION, f"Unpinned source {group}")
        require(source["source_sha256"] == fetched[group]["source_sha256"], f"Source inventory mismatch {group}")
        hdf5, csv_path = ROOT / source["source_hdf5"], ROOT / source["csv"]
        require(hdf5.stat().st_size == fetched[group]["size_bytes"], f"Source size mismatch {group}")
        require(digest(hdf5) == source["source_sha256"], f"Source hash mismatch {group}")
        require(digest(csv_path) == source["csv_sha256"], f"CSV hash mismatch {group}")
        rows = read_csv(csv_path)
        with h5py.File(hdf5, "r") as data:
            count = len(data["obs/images/camera_1_color"])
            stamps = np.asarray(data["timestamp"][:])
        require(len(rows) == count == source["frame_count"], f"Source/CSV length mismatch {group}")
        require([int(r["frame"]) for r in rows] == list(range(count)), f"Dropped or reordered frames {group}")
        require(np.array_equal(stamps, np.array([float(r["timestamp_unix"]) for r in rows])), f"Timestamp values changed {group}")
        for row in rows:
            require(row["sequence_id"] == group, f"CSV identity mismatch {group}")
            require(truth(row["state_valid"]) == usable(row), f"Quality policy mismatch {group}/{row['frame']}")
            p = penalty(row)
            require(row["shape_penalty"] == ("" if p is None else str(p)), f"Shape policy mismatch {group}/{row['frame']}")
        frame_valid = sum(usable(r) for r in rows)
        require(frame_valid == source["valid_frame_count"], f"Validity count mismatch {group}")
        total += count
        valid += frame_valid
        sources[group], rows_by_group[group] = source, rows
    require(total == manifest["summary"]["total_frame_count"], "Total source frame count mismatch")
    require(valid == manifest["summary"]["valid_frame_count"], "Total valid frame count mismatch")
    return sources, rows_by_group, {"episodes": len(sources), "source_frames": total, "valid_frames": valid,
                                  "all_source_and_csv_hashes_match": True, "all_rows_match_policy": True}


def verify_windows(dataset_path, manifest, sources, rows_by_group):
    require(digest(dataset_path) == manifest["dataset_sha256"], "NPZ hash changed")
    data = dict(np.load(dataset_path, allow_pickle=False))
    original = sorted((s for s in sources.values() if s["source_split"] == "train"), key=lambda s: int(s["episode"]))
    heldout = sorted((s for s in sources.values() if s["source_split"] == "val"), key=lambda s: int(s["episode"]))
    require([s["episode"] for s in original] == list(range(10)), "Unexpected selected train episodes")
    require([s["episode"] for s in heldout] == list(range(5)), "Unexpected selected val episodes")
    expected = {"train": original[:8], "validation": original[8:], "test": heldout}
    expected_splits = {s["sequence_id"]: name for name, group in expected.items() for s in group}
    require(manifest["split_episodes"] == expected_splits, "Episode assignment differs from fixed split")
    all_hashes = [s["source_sha256"] for s in sources.values()]
    require(len(set(all_hashes)) == len(all_hashes), "Duplicated source content across episode identities")
    accepted_by_group = {group: accepted_starts(rows, True) for group, rows in rows_by_group.items()}
    metadata = read_json(dataset_path.parent / "samples.json")
    sample_map = {(m["split"], m["sample_index"]): m for m in metadata}
    require(len(sample_map) == len(metadata), "Duplicate sample metadata identity")
    counts = {}
    for split, selected_sources in expected.items():
        states, labels = data[split + "_states"], data[split + "_labels"]
        groups, starts = data[split + "_groups"], data[split + "_starts"]
        require(states.shape == (len(labels), 5, 3) and np.isfinite(states).all(), f"Invalid states {split}")
        require(set(np.unique(labels)) == {0, 1}, f"Invalid labels {split}")
        require(set(groups).issubset({s["sequence_id"] for s in selected_sources}), f"Wrong groups {split}")
        original_keys = set()
        pair_counts = Counter()
        for i, (state, label, group, start) in enumerate(zip(states, labels, groups, starts)):
            start = int(start)
            rows = rows_by_group[str(group)]
            part = rows[start:start + 5]
            require(start in accepted_by_group[str(group)], f"Rejected or nonconsecutive window entered {split}/{group}/{start}")
            observed = np.array([[float(r[k]) for k in ("cx_px", "cy_px", "angle_deg")] for r in part], dtype=np.float32)
            meta = sample_map[(split, i)]
            require(meta["sequence_id"] == group and meta["source_sha256"] == sources[str(group)]["source_sha256"], "Sample source identity mismatch")
            require(meta["start_frame"] == start and meta["end_frame"] == start + 4 and meta["label"] == int(label), "Sample window metadata mismatch")
            require(meta["kind"] == data[split + "_kinds"][i] and meta["severity"] == data[split + "_severities"][i], "Sample corruption metadata mismatch")
            require(np.array_equal(np.diff([float(r["timestamp_unix"]) for r in part]), np.array(meta["dt"])), "Sample timestamp gaps mismatch")
            pair_counts[(str(group), start, int(label))] += 1
            if label == 1:
                require(np.array_equal(state, observed), f"Positive does not match source CSV {split}/{i}")
                require(meta["kind"] == "positive", "Original is not marked positive")
                original_keys.add((str(group), start))
            else:
                require(not np.array_equal(state, observed), "Negative did not change source")
                require(np.all((state[:, :2] >= 0) & (state[:, :2] <= 127)), "Corrupted xy outside image")
                require(np.all((state[:, 2] >= -180) & (state[:, 2] < 180)), "Corrupted angle not wrapped")
        expected_keys = {(s["sequence_id"], start) for s in selected_sources for start in accepted_by_group[s["sequence_id"]]}
        require(original_keys == expected_keys, f"Missing or extra accepted positive windows {split}")
        require(all(pair_counts[(g, s, label)] == 1 for g, s in expected_keys for label in (0, 1)), f"Windows lack one-to-one pairs {split}")
        counts[split] = {"original": int((labels == 1).sum()), "perturbed": int((labels == 0).sum())}
        require(counts[split] == manifest["sample_counts"][split], f"Dataset counts mismatch {split}")
        coverage = {r["sequence_id"]: r for r in manifest["coverage"][split]}
        require(set(coverage) == {s["sequence_id"] for s in selected_sources}, f"Coverage groups mismatch {split}")
        for group, row in coverage.items():
            require(row["source_sha256"] == sources[group]["source_sha256"], "Coverage source hash mismatch")
            require(row["csv_sha256"] == sources[group]["csv_sha256"], "Coverage CSV hash mismatch")
            require(row["accepted_windows"] == len(accepted_by_group[group]), "Coverage accepted count mismatch")
            require(row["candidate_windows"] == max(0, len(rows_by_group[group]) - 4), "Coverage candidate count mismatch")
    require(len(metadata) == sum(len(data[s + "_labels"]) for s in expected), "Extra sample metadata")
    return data, {"split_counts": counts, "episode_and_content_disjoint": True,
                  "positive_states_and_timestamps_match_source": True, "invalid_gaps_never_compressed": True}


def independent_metrics(labels, scores, threshold):
    """Pairwise win/tie counting, independent of the training rank formula."""
    truth_array = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    require(np.isfinite(scores).all(), "Nonfinite prediction scores")
    positives, negatives = scores[truth_array], scores[~truth_array]
    require(len(positives) and len(negatives), "Both classes needed")
    wins = 0.0
    for start in range(0, len(positives), 256):
        comparison = positives[start:start + 256, None]
        wins += np.count_nonzero(comparison > negatives) + .5 * np.count_nonzero(comparison == negatives)
    prediction = scores >= threshold
    tp = int(np.count_nonzero(truth_array & prediction))
    tn = int(np.count_nonzero(~truth_array & ~prediction))
    fp, fn = len(negatives) - tn, len(positives) - tp
    return {"n": len(scores), "auroc_consistency_positive": wins / (len(positives) * len(negatives)),
            "balanced_accuracy": .5 * (tp / len(positives) + tn / len(negatives)),
            "accuracy": (tp + tn) / len(scores),
            "confusion_consistency_positive": {"tp": tp, "tn": tn, "fp": fp, "fn": fn}}


def verify_training(run, dataset_path, data):
    config, evaluation = read_json(run / "training_config.json"), read_json(run / "evaluation.json")
    checkpoint = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
    dataset_sha = digest(dataset_path)
    require(all(item["dataset_sha256"] == dataset_sha for item in (config, evaluation, checkpoint)), "Training artifacts refer to different datasets")
    require(str(config["device"]).startswith("cuda") and config.get("gpu_name"), "Run did not declare CUDA training")
    require(checkpoint["training_config"]["device"] == config["device"], "Checkpoint device metadata mismatch")
    history = read_csv(run / "history.csv")
    require([int(r["epoch"]) for r in history] == list(range(1, len(history) + 1)), "Training history is not consecutive")
    selected_loss, selected_epoch = float("inf"), None
    for row in history:
        loss = float(row["validation_bce"])
        require(np.isfinite(loss) and np.isfinite(float(row["train_bce"])), "Nonfinite training loss")
        if loss < selected_loss - 1e-6:
            selected_loss, selected_epoch = loss, int(row["epoch"])
    require(selected_epoch == checkpoint["epoch"] == evaluation["best_epoch"], "Best epoch does not follow validation improvement rule")
    close(selected_loss, checkpoint["validation_bce"], "Selected checkpoint BCE")
    close(selected_loss, evaluation["best_validation_bce"], "Evaluation best BCE")
    require(selected_loss <= min(float(r["validation_bce"]) for r in history) + 1e-6, "Selected loss is not validation minimum within min_delta")
    predictions = read_csv(run / "test_predictions.csv")
    labels = data["test_labels"]
    require(len(predictions) == len(labels), "Test prediction length mismatch")
    result = {}
    for name, score_column, flag_column, threshold_key in (
            ("network", "consistency_score", "prediction_consistent", "validation_threshold"),
            ("baseline", "baseline_score", "baseline_prediction_consistent", "baseline_validation_threshold")):
        scores = np.array([float(r[score_column]) for r in predictions])
        require(np.all((scores >= 0) & (scores <= 1)), f"{name} scores outside [0,1]")
        threshold = float(checkpoint[threshold_key])
        close(threshold, evaluation[name]["validation"]["threshold"], f"{name} validation threshold")
        close(threshold, evaluation[name]["test"]["threshold"], f"{name} test threshold")
        for i, row in enumerate(predictions):
            require(int(row["window_index"]) == i and row["source_group"] == data["test_groups"][i]
                    and row["kind"] == data["test_kinds"][i] and int(row["label"]) == int(labels[i]), "Test prediction identity mismatch")
            require(int(row[flag_column]) == int(scores[i] >= threshold), f"{name} prediction/threshold mismatch")
        calculated = independent_metrics(labels, scores, threshold)
        for key, value in calculated.items():
            if isinstance(value, dict) or isinstance(value, int):
                require(value == evaluation[name]["test"][key], f"{name}/{key} mismatch")
            else:
                close(value, evaluation[name]["test"][key], f"{name}/{key}")
        result[name] = calculated
    selected = np.unique(np.r_[np.linspace(0, len(labels) - 1, min(12, len(labels)), dtype=int),
                               np.flatnonzero(labels == 0)[:2], np.flatnonzero(labels == 1)[:2]])
    cpu = score_windows(run / "best.pt", data["test_states"][selected])
    saved_scores = np.array([float(predictions[i]["consistency_score"]) for i in selected])
    maximum_error = float(np.max(np.abs(cpu - saved_scores)))
    require(maximum_error <= 1e-5, f"CPU/GPU scoring mismatch: {maximum_error}")
    result.update(best_epoch=selected_epoch, validation_minimum_verified=True, declared_training_device=config["device"],
                  gpu_name=config["gpu_name"], cpu_recomputed_samples=len(selected), cpu_gpu_max_absolute_error=maximum_error,
                  metric_method="Pairwise positive wins plus half ties; independent confusion counts")
    return checkpoint, result


def verify_assessment(assessment, checkpoint):
    manifest = read_json(assessment / "application_manifest.json")
    threshold = float(checkpoint["validation_threshold"])
    close(float(manifest["motion_threshold"]), threshold, "Application threshold")
    require(manifest["shape_threshold"] == .1, "Application shape threshold changed")
    totals = Counter()
    focus = {}
    for name, info in manifest["clips"].items():
        source = ROOT / info["source_metrics"]
        require(digest(source) == info["source_metrics_sha256"], f"Application source changed {name}")
        observed = read_csv(source)
        scored = read_csv(assessment / "applications" / name / "frame_scores.csv")
        require(len(observed) == len(scored) == info["frame_count"], f"Application row count mismatch {name}")
        ends = {start + 4 for start in accepted_starts(observed, False)}
        available = flags = 0
        for original, row in zip(observed, scored):
            frame = int(row["frame"])
            require(frame == int(original["frame"]), "Application frame identity mismatch")
            expected_penalty = penalty(original)
            require(row["shape_penalty"] == ("" if expected_penalty is None else str(expected_penalty)), "Application shape penalty mismatch")
            require(truth(row["pose_usable"]) == usable(original), "Application pose policy mismatch")
            if expected_penalty is not None:
                close(float(row["shape_residual"]), float(original["shape_error"]), "Application residual changed")
            else:
                require(row["shape_residual"] == "", "Missing shape residual was filled")
            if frame in ends:
                score = number(row["motion_score"])
                require(np.isfinite(score) and 0 <= score <= 1 and row["motion_status"] == "available", "Available window lost its score")
                require(int(row["motion_flag"]) == int(score < threshold), "Application motion flag mismatch")
                close(float(row["motion_penalty"]), 1 - score, "Motion penalty mismatch")
                available += 1
                flags += int(row["motion_flag"])
            else:
                require(all(row[key] == "" for key in ("motion_score", "motion_penalty", "motion_flag")), "Unavailable motion was filled with a score/normal flag")
                require(row["motion_status"] != "available", "Unavailable window labelled available")
            if number(original.get("shape_error")) > .2:
                require(row["motion_score"] == "" and row["shape_penalty"] == "1", "Poor-shape frame lost its shape penalty or received a GRU score")
            if "ep0_s43_bilateral_inward_then_hold" in name and frame in (96, 152):
                focus[str(frame)] = {"shape_penalty": int(row["shape_penalty"]), "motion_available": row["motion_score"] != ""}
        require(available == info["motion_scored_windows"] and flags == info["motion_flagged_windows"], "Application summary count mismatch")
        require(info["unavailable_is_not_normal"] is True, "Missing-state semantics omitted")
        totals.update(frames=len(scored), scored_windows=available, unavailable_frames=len(scored) - available)
    require(focus == {"96": {"shape_penalty": 1, "motion_available": False}, "152": {"shape_penalty": 1, "motion_available": False}}, "Expected seed43 checks missing or wrong")
    return {**dict(totals), "clips": len(manifest["clips"]), "seed43_critical_frames": focus,
            "missing_motion_never_assumed_normal": True, "shape_penalty_preserved": True}


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        self.links.extend(value for name, value in attrs if name in {"href", "src"} and value)


def verify_links(assessment):
    count = 0
    pages = sorted(assessment.rglob("*.html"))
    require(pages, "Assessment has no HTML report")
    for page in pages:
        parser = LocalLinks()
        parser.feed(page.read_text(encoding="utf-8-sig"))
        for link in parser.links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc or not parts.path:
                continue
            target = (page.parent / unquote(parts.path)).resolve()
            require(target.exists(), f"Broken report link: {page.name}: {link}")
            count += 1
    return {"html_pages": len(pages), "local_links_checked": count, "all_exist": True}


def verify_protected():
    repo = ROOT / "interactive_world_sim"
    status = subprocess.run(["git", "status", "--porcelain=v1", "--untracked-files=no"], cwd=repo,
                            capture_output=True, text=True, check=True).stdout
    require(not status.strip(), "Official tracked repository has changes")
    human = ROOT / "recordings/20260918T175116_5d9808/trajectory.hdf5"
    require(digest(human) == HUMAN_SHA, "Original human-operated recording changed")
    old = read_json(ROOT / ".cache/file_organization_20260923/protected_before.json")
    count = 0
    for category in ("public_folder", "public_zip", "public_pdf"):
        for entry in old["categories"][category]["files"]:
            path = ROOT / entry["path"]
            require(path.stat().st_size == entry["size_bytes"] and digest(path) == entry["sha256"], f"Public deliverable changed: {entry['path']}")
            count += 1
    public = ROOT / "handoff/Progress_20260922"
    folder_files = {p.relative_to(public).as_posix(): p for p in public.rglob("*") if p.is_file()}
    require(len(folder_files) == 3, "Public folder no longer contains exactly three files")
    with zipfile.ZipFile(ROOT / "handoff/Progress_20260922.zip") as archive:
        members = [i for i in archive.infolist() if not i.is_dir()]
        require(len(members) == 3 and archive.testzip() is None, "Public ZIP file count/CRC failure")
        matched = set()
        for entry in members:
            relative = entry.filename.removeprefix("Progress_20260922/")
            require(relative in folder_files, "Unexpected public ZIP member")
            with archive.open(entry) as stream:
                checksum = hashlib.file_digest(stream, "sha256").hexdigest()
            require(checksum == digest(folder_files[relative]), "ZIP and public folder differ")
            matched.add(relative)
        require(matched == set(folder_files), "Public ZIP duplicates or omits files")
    return {"official_tracked_git_clean": True, "original_recording_unchanged": True,
            "protected_public_files_checked": count, "public_zip_exactly_three_matching_files": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--assessment", type=Path, required=True)
    args = parser.parse_args()
    run, dataset, assessment = args.run.resolve(), args.dataset.resolve(), args.assessment.resolve()
    require(run.is_dir(), "Run directory must already exist")
    report = {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
              "run": str(run), "dataset": str(dataset), "assessment": str(assessment),
              "verification_code_sha256": digest(__file__), "checks": {},
              "scope": "Artifact identity, data splitting, measurements, numerical evaluation, missing-state semantics, links and protected files.",
              "physical_accuracy_verified": False, "training_or_tuning_performed": False,
              "limitation": "Passing checks does not validate CV ground truth, real physical anomaly accuracy or probability calibration."}
    failure = None
    try:
        torch.set_num_threads(2)
        inventory = read_json(dataset.parent / "dataset_manifest.json")
        sources, rows, result = verify_sources(inventory)
        report["checks"]["sources"] = result
        print("Verified source identities and every extracted row.", flush=True)
        data, result = verify_windows(dataset, inventory, sources, rows)
        report["checks"]["windows"] = result
        print("Verified disjoint splits and source-matched windows.", flush=True)
        checkpoint, result = verify_training(run, dataset, data)
        report["checks"]["training_and_metrics"] = result
        require(read_json(assessment / "application_manifest.json")["checkpoint_sha256"] == digest(run / "best.pt"), "Assessment checkpoint changed")
        report["checks"]["assessment"] = verify_assessment(assessment, checkpoint)
        report["checks"]["report_links"] = verify_links(assessment)
        report["checks"]["protected_files"] = verify_protected()
        report["status"] = "passed"
    except Exception as error:
        failure = error
        report["status"] = "failed"
        report["failure"] = f"{type(error).__name__}: {error}"
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    destination = run / "verification.json"
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "verification": str(destination)}, ensure_ascii=False), flush=True)
    if failure is not None:
        raise failure


if __name__ == "__main__":
    main()
