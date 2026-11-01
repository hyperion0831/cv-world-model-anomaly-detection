"""Build source-grouped five-frame anomaly samples from saved SAM masks.

The input manifest names real caches and completed MPPI collections. Images and
masks are not resampled or edited: samples.json records exact source indices,
including the same permutation for RGB and masks. Generated labels are weak
shape-rule labels. The trained features never include the rule measurements.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import h5py
import numpy as np


WINDOW = 5
MOTION_NAMES = (
    "relative_cx_over_128", "relative_cy_over_128", "sin_double_relative_axis",
    "cos_double_relative_axis_minus_one", "step_cx_over_128", "step_cy_over_128",
    "wrapped_double_step_axis_over_pi",
)
SHAPE_NAMES = (
    "log_area_ratio_to_reference", "log_normalized_perimeter_ratio_to_reference",
    "solidity_minus_reference", "eccentricity_minus_reference",
    *tuple(f"signed_log1p_hu_{i}_over_1e_minus12_minus_reference_over_30" for i in range(1, 8)),
)
FEATURE_NAMES = MOTION_NAMES + SHAPE_NAMES
FEATURE_VERSION = "sam_mask_relative_motion7_shape11_v1"
KINDS = ("real_normal", "generated_normal", "shuffle", "deformation")
SPLITS = ("train", "validation", "test")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def resolve(base, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def axis_wrap(angle):
    """PCA axes are equivalent modulo pi, not modulo two pi."""
    return (np.asarray(angle) + np.pi / 2) % np.pi - np.pi / 2


def describe_mask(mask):
    """Centroid, undirected principal-axis angle, and eleven shape values."""
    mask = np.asarray(mask)
    if mask.shape != (128, 128) or mask.dtype != np.bool_:
        raise ValueError("Mask must be bool[128,128]")
    yy, xx = np.nonzero(mask)
    if len(xx) < 2:
        raise ValueError("A nonempty measurable mask is required; no imputation")
    points = np.column_stack((xx, yy)).astype(np.float64)
    center = points.mean(axis=0)
    covariance = (points - center).T @ (points - center) / len(points)
    values, vectors = np.linalg.eigh(covariance)
    axis = vectors[:, -1]
    angle = float(axis_wrap(np.arctan2(axis[1], axis[0])))
    eccentricity = float(np.sqrt(max(0.0, 1 - values[0] / max(values[1], 1e-12))))
    image = np.ascontiguousarray(mask, dtype=np.uint8)
    contours, _ = cv2.findContours(image, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(contour, True) for contour in contours)
    hull = cv2.convexHull(points.astype(np.int32))
    hull_image = np.zeros_like(image)
    cv2.fillConvexPoly(hull_image, hull, 1)
    area = float(len(points))
    solidity = area / max(float(hull_image.sum()), area)
    hu = cv2.HuMoments(cv2.moments(image, binaryImage=True)).reshape(7)
    # A symmetric T can have Hu7=0 mathematically but +/-1e-20 numerically.
    # A signed log(abs(Hu)) would turn those roundoff changes into large steps.
    # This fixed soft transform is continuous at zero and selected before data
    # construction/training. It is not fitted to any split or outcome.
    signed_log_hu = np.sign(hu) * np.log1p(np.abs(hu) / 1e-12) / 30.0
    shape = np.r_[np.log(area), np.log(max(perimeter / np.sqrt(area), 1e-12)),
                  solidity, eccentricity, signed_log_hu]
    return np.r_[center, angle], shape


def window_features(masks, reference_mask):
    masks = np.asarray(masks)
    if masks.shape != (WINDOW, 128, 128) or masks.dtype != np.bool_:
        raise ValueError("Expected five bool masks with shape [5,128,128]")
    _, reference_shape = describe_mask(reference_mask)
    described = [describe_mask(mask) for mask in masks]
    states = np.stack([value[0] for value in described])
    shapes = np.stack([value[1] for value in described]) - reference_shape
    relative_xy = (states[:, :2] - states[:1, :2]) / 128.0
    relative_angle = 2 * axis_wrap(states[:, 2] - states[0, 2])
    step_xy = np.zeros((WINDOW, 2), np.float64)
    step_xy[1:] = np.diff(states[:, :2], axis=0) / 128.0
    step_angle = np.zeros(WINDOW, np.float64)
    step_angle[1:] = 2 * axis_wrap(np.diff(states[:, 2])) / np.pi
    motion = np.column_stack((relative_xy, np.sin(relative_angle),
                              np.cos(relative_angle) - 1, step_xy, step_angle))
    features = np.concatenate((motion, shapes), axis=1).astype(np.float32)
    if not np.isfinite(features).all():
        raise ValueError("Non-finite mask feature")
    # State angle is radians and modulo pi. It is not the former T-template angle.
    return features, states.astype(np.float32)


def permutation_for(masks, rng):
    """A nonmonotone order; reject identity, reversal and invisible reordering."""
    for _ in range(128):
        permutation = rng.permutation(WINDOW)
        differences = np.diff(permutation)
        if np.all(differences > 0) or np.all(differences < 0):
            continue
        if np.array_equal(masks, masks[permutation]):
            continue
        return permutation
    return None


def classify_generated(valid, gains):
    valid, gains = np.asarray(valid), np.asarray(gains)
    if valid.shape != (5,) or valid.dtype != np.bool_ or gains.shape != (5,):
        raise ValueError("Generated window needs five validity flags and gains")
    if not valid.all():
        return "invalid"
    if not np.isfinite(gains).all():
        raise ValueError("Valid generated gains must be finite")
    if np.all(gains <= 0.05):
        return "generated_normal"
    if gains[-1] >= 0.1 and np.count_nonzero(gains[-3:] >= 0.1) >= 2:
        return "deformation"
    return "ambiguous"


def validate_sources(sources, base):
    identifiers, source_hashes = {}, {}
    normalized = []
    for row in sources:
        row = dict(row)
        source_id, split = row["source_id"], row["split"]
        if not isinstance(source_id, str) or not source_id or split not in SPLITS:
            raise ValueError("Need nonempty source_id and train/validation/test split")
        if source_id in identifiers:
            raise ValueError(f"Duplicate source_id: {source_id}")
        identifiers[source_id] = split
        row["real_cache"] = resolve(base, row.get("real_cache", row.get("path")))
        if "reference_mask" in row:
            row["reference_mask"] = resolve(base, row["reference_mask"])
        elif "refmask" in row:
            row["reference_mask"] = resolve(base, row["refmask"])
        if "source_hdf5" in row:
            row["source_hdf5"] = resolve(base, row["source_hdf5"])
            fingerprint = sha(row["source_hdf5"])
            if fingerprint in source_hashes:
                raise ValueError("Same source bytes assigned to multiple groups: " + source_id)
            source_hashes[fingerprint] = source_id
            row["source_sha256"] = fingerprint
        row["generated_runs"] = [resolve(base, path) for path in row.get("generated_runs", [])]
        if len(set(row["generated_runs"])) != len(row["generated_runs"]):
            raise ValueError("Duplicate generated collection in source")
        normalized.append(row)
    if not normalized:
        raise ValueError("No sources")
    generated_paths = [str(path) for row in normalized for path in row["generated_runs"]]
    if len(set(generated_paths)) != len(generated_paths):
        raise ValueError("A generated collection occurs in multiple source groups")
    return normalized


def validate_cache(cache):
    required = ("rgb", "masks", "valid", "residuals", "gains", "frame_indices", "timestamps")
    missing = [key for key in required if key not in cache]
    if missing:
        raise ValueError("Real cache missing keys: " + str(missing))
    n = len(cache["rgb"])
    if (cache["rgb"].dtype != np.uint8 or cache["rgb"].shape != (n, 128, 128, 3)
        or cache["masks"].dtype != np.bool_ or cache["masks"].shape != (n, 128, 128)
        or cache["valid"].dtype != np.bool_ or cache["valid"].shape != (n,)
        or any(cache[key].shape != (n,) for key in ("residuals", "gains", "frame_indices", "timestamps"))
        or not np.issubdtype(cache["frame_indices"].dtype, np.integer)
        or len(set(cache["frame_indices"].tolist())) != n
        or not np.all(np.diff(cache["frame_indices"]) > 0)
        or not np.isfinite(cache["timestamps"]).all()):
        raise ValueError("Real cache dtype/shape/frame identity mismatch")
    if any(not np.isfinite(cache[key][cache["valid"]]).all() for key in ("residuals", "gains")):
        raise ValueError("Valid real frame has missing/nonfinite rule measurement")
    if np.any(cache["masks"][cache["valid"]].sum(axis=(1, 2)) < 2):
        raise ValueError("Valid real frame has empty mask")


def generated_trajectories(root, source):
    """Yield only complete actual executions, retaining a failure record otherwise."""
    status_path = root / "status.json"
    if not status_path.is_file() or read_json(status_path).get("status") != "complete":
        return [], [{"collection": str(root), "reason": "collection_incomplete"}]
    config = read_json(root / "config.json")
    if "source_hdf5" in source and Path(config["source_hdf5"]).resolve() != source["source_hdf5"]:
        if sha(config["source_hdf5"]) != source["source_sha256"]:
            raise ValueError("Generated collection has different source episode")
    reference = np.load(root / "reference_mask.npy", allow_pickle=False)
    if reference.dtype != np.bool_:
        raise ValueError("Generated reference mask must be bool")
    rows = []
    for seed in config["seeds"]:
        for mode in config["modes"]:
            directory = root / f"{mode}_s{seed}"
            if read_json(directory / "status.json").get("status") != "complete":
                raise ValueError("Top-level complete but child incomplete")
            scores = read_json(directory / "frame_scores.json")
            path = directory / "trajectory.hdf5"
            with h5py.File(path, "r") as f:
                if not bool(f.attrs["complete"]):
                    raise ValueError("HDF5 incomplete")
                if f.attrs["action_alignment"] != "images[i] -- actions[i] --> images[i+1]":
                    raise ValueError("Unknown action alignment")
                rgb = f["observations/images"][:]
                masks = f["sam/masks"][:]
                n = len(rgb)
                if (len(scores) != n or rgb.dtype != np.uint8 or rgb.shape != (n, 128, 128, 3)
                    or masks.dtype != np.bool_ or masks.shape != (n, 128, 128)
                    or f["actions"].shape != (n - 1, 4)):
                    raise ValueError("Generated frame/mask/action mismatch")
                if [score["step"] for score in scores] != list(range(n)):
                    raise ValueError("Generated score steps do not match image indices")
                if "source_hdf5" in source and Path(str(f.attrs["source_hdf5"])).resolve() != source["source_hdf5"]:
                    if sha(str(f.attrs["source_hdf5"])) != source["source_sha256"]:
                        raise ValueError("Generated HDF5 source mismatch")
            valid = np.array([bool(score["valid"]) for score in scores])
            gains = np.array([score["gain"] if score["gain"] is not None else np.nan for score in scores])
            residuals = np.array([score["residual"] if score["residual"] is not None else np.nan for score in scores])
            if (not np.isfinite(gains[valid]).all() or not np.isfinite(residuals[valid]).all()
                or np.any(masks[valid].sum(axis=(1, 2)) < 2)):
                raise ValueError("Valid generated frame has invalid mask/measurements")
            rows.append(dict(path=path, rgb=rgb, masks=masks, valid=valid, gains=gains,
                             residuals=residuals, reference=reference, scores_path=directory / "frame_scores.json",
                             reference_path=root / "reference_mask.npy", mode=mode, seed=seed,
                             source_end_frame=config["source_end_frame"]))
    return rows, []


def load_quality_exclusions(path, sources):
    """Validate explicit wrong-target reviews without changing masks or labels."""
    if path is None:
        return None, {}
    path = Path(path).resolve()
    document = read_json(path)
    review_type = "assistant_visual_quality_review"
    if (document.get("schema") != "anomaly-quality-exclusions-v1"
        or document.get("review_type") != review_type
        or document.get("purpose") != "exclude_wrong_target_masks_before_training"
        or not isinstance(document.get("exclusions"), list)):
        raise ValueError("Unknown quality exclusion schema, review type or purpose")
    source_map = {source["source_id"]: source for source in sources}
    normalized, by_trajectory = [], {}
    for entry in document["exclusions"]:
        if entry.get("review_type") != review_type or not str(entry.get("reason", "")).strip():
            raise ValueError("Every quality exclusion needs review type and reason")
        source_id = entry.get("source_id")
        if source_id not in source_map:
            raise ValueError("Quality exclusion has unknown source_id")
        source = source_map[source_id]
        trajectory = resolve(path.parent, entry["trajectory"])
        collection = resolve(path.parent, entry["collection"])
        if (collection not in source["generated_runs"] or trajectory.parent.parent != collection
            or not trajectory.is_file()):
            raise ValueError("Quality exclusion does not match a configured source trajectory")
        if str(trajectory) in by_trajectory:
            raise ValueError("Duplicate quality exclusion trajectory; combine frame indices")
        frames = entry["frame_indices"]
        if (not isinstance(frames, list) or not frames
            or any(not isinstance(frame, int) or isinstance(frame, bool) for frame in frames)
            or len(set(frames)) != len(frames)):
            raise ValueError("Quality frame indices must be distinct integers")
        with h5py.File(trajectory, "r") as f:
            if (not bool(f.attrs["complete"]) or str(f.attrs["mode"]) != entry["mode"]
                or int(f.attrs["seed"]) != entry["seed"]):
                raise ValueError("Quality exclusion mode/seed/completion mismatch")
            if min(frames) < 0 or max(frames) >= len(f["observations/images"]):
                raise ValueError("Quality exclusion frame index outside trajectory")
            if "source_hdf5" in source:
                actual_source = Path(str(f.attrs["source_hdf5"])).resolve()
                if actual_source != source["source_hdf5"] and sha(actual_source) != source["source_sha256"]:
                    raise ValueError("Quality exclusion has a different source episode")
        row = dict(source_id=source_id, collection=str(collection), trajectory=str(trajectory),
                   mode=entry["mode"], seed=int(entry["seed"]), frame_indices=sorted(frames),
                   reason=entry["reason"], review_type=review_type)
        normalized.append(row)
        by_trajectory[str(trajectory)] = set(frames)
    metadata = dict(path=str(path), sha256=sha(path), schema=document["schema"], review_type=review_type,
                    purpose=document["purpose"], exclusions=normalized, trajectory_count=len(normalized),
                    frame_count=sum(len(row["frame_indices"]) for row in normalized),
                    interpretation="Wrong-target mask quality exclusions; no normal/anomaly class labels assigned")
    return metadata, by_trajectory


def build(manifest_path, output, seed=20261101, real_stride=2, quality_exclusions=None):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    if real_stride < 1:
        raise ValueError("Stride must be positive")
    sources = validate_sources(read_json(manifest_path)["sources"], manifest_path.parent)
    quality_metadata, identity_frames = load_quality_exclusions(quality_exclusions, sources)
    output.mkdir(parents=True, exist_ok=False)
    source_records, samples, features, states, gains, residuals = [], [], [], [], [], []
    coverage = []
    matched_quality_trajectories = set()

    def add(source, kind, storage, indices, original_indices, permutation, array, reference,
            frame_gains, frame_residuals, reference_path, mode=None, sampling_seed=None, source_end_frame=None):
        index = np.asarray(indices, dtype=np.int64)
        feature, state = window_features(array[index], reference)
        sample_id = f'{source["source_id"]}:{kind}:{mode or "real"}:{sampling_seed}:{source_end_frame}:{original_indices[0]}:{original_indices[-1]}'
        sample = dict(sample_id=sample_id, source_id=source["source_id"], split=source["split"],
                      kind=kind, label=int(kind in ("shuffle", "deformation")),
                      storage_path=str(storage), storage_format="npz" if storage.suffix == ".npz" else "hdf5",
                      rgb_key="rgb" if storage.suffix == ".npz" else "observations/images",
                      mask_key="masks" if storage.suffix == ".npz" else "sam/masks",
                      storage_indices=index.tolist(), original_frame_indices=list(map(int, original_indices)),
                      frame_indices=np.asarray(original_indices)[permutation].astype(int).tolist(),
                      permutation=list(map(int, permutation)), reference_mask_path=reference_path,
                      mode=mode, sampling_seed=sampling_seed, source_end_frame=source_end_frame,
                      action_transition_valid=kind != "shuffle",
                      action_indices=None if kind == "shuffle" or storage.suffix == ".npz" else list(range(int(index[0]), int(index[-1]))),
                      label_origin="temporal_permutation" if kind == "shuffle" else
                                   "generated_shape_rule" if kind in ("deformation", "generated_normal") else "original_real_recording")
        samples.append(sample); features.append(feature); states.append(state)
        gains.append(frame_gains[index]); residuals.append(frame_residuals[index])

    for source in sources:
        cache_path = source["real_cache"]
        with np.load(cache_path, allow_pickle=False) as archive:
            cache = {key: archive[key] for key in archive.files}
        validate_cache(cache)
        if "reference_mask" in source:
            reference_path = source["reference_mask"]
            reference = np.load(reference_path, allow_pickle=False)
            reference_description = str(reference_path)
        elif "reference_mask" in cache:
            reference = cache["reference_mask"]
            reference_path = cache_path
            reference_description = str(cache_path) + "::reference_mask"
        else:
            raise ValueError("Need reference_mask path or reference_mask array in cache")
        describe_mask(reference)
        source_record = dict(source_id=source["source_id"], split=source["split"],
                             real_cache=str(cache_path), real_cache_sha256=sha(cache_path),
                             reference_mask=reference_description, reference_sha256=sha(reference_path),
                             source_hdf5=str(source.get("source_hdf5", "")), source_sha256=source.get("source_sha256"),
                             generated=[], failed_collections=[])
        counts = Counter(real_total_frames=len(cache["rgb"]), real_valid_frames=int(cache["valid"].sum()))
        if quality_metadata is not None:
            counts["generated_identity_excluded_windows"] = 0
        salted = int.from_bytes(hashlib.sha256(source["source_id"].encode()).digest()[:8], "little")
        rng = np.random.default_rng(np.random.SeedSequence([seed, salted]))
        for start in range(0, len(cache["rgb"]) - WINDOW + 1, real_stride):
            counts["real_attempted_windows"] += 1
            original = np.arange(start, start + WINDOW)
            frame_ids = cache["frame_indices"][original]
            if not np.all(np.diff(frame_ids) == 1):
                counts["real_nonconsecutive_windows"] += 1
                continue
            if not np.all(np.diff(cache["timestamps"][original]) > 0):
                counts["real_nonincreasing_time_windows"] += 1
                continue
            if not cache["valid"][original].all():
                counts["real_invalid_windows"] += 1
                continue
            add(source, "real_normal", cache_path, original, frame_ids, np.arange(WINDOW), cache["masks"],
                reference, cache["gains"], cache["residuals"], reference_description)
            counts["real_normal"] += 1
            permutation = permutation_for(cache["masks"][original], rng)
            if permutation is None:
                counts["shuffle_unobservable_windows"] += 1
                continue
            shuffled_features, _ = window_features(cache["masks"][original[permutation]], reference)
            if np.array_equal(shuffled_features, features[-1]):
                counts["shuffle_feature_identical_windows"] += 1
                continue
            add(source, "shuffle", cache_path, original[permutation], frame_ids, permutation, cache["masks"],
                reference, cache["gains"], cache["residuals"], reference_description)
            counts["shuffle"] += 1
        for collection in source["generated_runs"]:
            trajectories, failures = generated_trajectories(collection, source)
            source_record["failed_collections"].extend(failures)
            for trajectory in trajectories:
                path = trajectory["path"]
                excluded_frames = identity_frames.get(str(path.resolve()), set())
                if str(path.resolve()) in identity_frames:
                    matched_quality_trajectories.add(str(path.resolve()))
                source_record["generated"].append(dict(path=str(path), sha256=sha(path),
                    scores_path=str(trajectory["scores_path"]), scores_sha256=sha(trajectory["scores_path"]),
                    reference_mask=str(trajectory["reference_path"]), reference_sha256=sha(trajectory["reference_path"])))
                counts["generated_total_frames"] += len(trajectory["rgb"])
                counts["generated_valid_frames"] += int(trajectory["valid"].sum())
                for start in range(len(trajectory["rgb"]) - WINDOW + 1):
                    counts["generated_attempted_windows"] += 1
                    indices = np.arange(start, start + WINDOW)
                    kind = classify_generated(trajectory["valid"][indices], trajectory["gains"][indices])
                    if kind == "invalid":
                        counts["generated_invalid_windows"] += 1
                        continue
                    if any(int(index) in excluded_frames for index in indices):
                        counts["generated_identity_excluded_windows"] += 1
                        continue
                    if kind == "ambiguous":
                        counts["generated_ambiguous_windows"] += 1
                        continue
                    add(source, kind, path, indices, indices, np.arange(WINDOW), trajectory["masks"],
                        trajectory["reference"], trajectory["gains"], trajectory["residuals"],
                        str(trajectory["reference_path"]), trajectory["mode"], trajectory["seed"],
                        trajectory["source_end_frame"])
                    counts[kind] += 1
        coverage.append(dict(source_id=source["source_id"], split=source["split"], **counts))
        source_records.append(source_record)

    if matched_quality_trajectories != set(identity_frames):
        raise ValueError("Quality exclusion entry was not matched to a completed input trajectory")
    if len({sample["sample_id"] for sample in samples}) != len(samples):
        raise ValueError("Sample IDs are not unique; collection paths/source identities overlap")
    if not samples:
        raise ValueError("No accepted windows")
    feature_array = np.stack(features).astype(np.float32)
    arrays = dict(features=feature_array, features_motion=feature_array[:, :, :7],
                  states=np.stack(states).astype(np.float32), labels=np.array([sample["label"] for sample in samples], np.int8),
                  split=np.array([sample["split"] for sample in samples]), groups=np.array([sample["source_id"] for sample in samples]),
                  kinds=np.array([sample["kind"] for sample in samples]), sample_ids=np.array([sample["sample_id"] for sample in samples]),
                  gains=np.stack(gains).astype(np.float64), residuals=np.stack(residuals).astype(np.float64))
    with (output / "dataset.npz").open("xb") as stream:
        np.savez_compressed(stream, **arrays)
    save_json(output / "samples.json", samples)
    metadata = dict(schema="anomaly-dataset-v2", feature_version=FEATURE_VERSION, feature_names=list(FEATURE_NAMES),
        motion_feature_count=7, feature_inputs="SAM masks and fixed per-source reference mask only",
        excluded_model_inputs=["RGB", "source identity", "split", "label", "reward", "gain", "residual", "SAM confidence"],
        label_meaning={"0":"unmodified real or generated low-gain reference window", "1":"temporal shuffle or generated shape-rule candidate"},
        created_utc=datetime.now(timezone.utc).isoformat(), seed=seed, real_stride=real_stride, generated_stride=1,
        observations_per_window=5, source_manifest=str(manifest_path), source_manifest_sha256=sha(manifest_path),
        hu_transform="sign(Hu)*log1p(abs(Hu)/1e-12)/30; fixed numerical regularizer before training",
        source_code_sha256=sha(Path(__file__)), dataset_sha256=sha(output / "dataset.npz"),
        samples_sha256=sha(output / "samples.json"), sample_count=len(samples), sources=source_records, coverage=coverage,
        counts={split:{kind:sum(s["split"]==split and s["kind"]==kind for s in samples) for kind in KINDS} for split in SPLITS},
        grouping="Every original episode, its shuffled copies and all generated starts stay in one split",
        action_semantics="Shuffle windows have no valid physical action transitions; no synthetic action sequence is assigned",
        generated_labels="Weak labels from frozen shape rules; not independently annotated physical-anomaly truth",
        quality_exclusions=quality_metadata,
        shape_rules=dict(normal_all_five_gain_lte=0.05, anomaly_last_gain_gte=0.1, anomaly_last_three_required=2,
                         all_five_valid_required=True))
    save_json(output / "metadata.json", metadata)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--real-stride", type=int, default=2)
    parser.add_argument("--quality-exclusions", type=Path,
                        help="Optional explicit assistant wrong-target mask review; original masks/scores unchanged")
    args = parser.parse_args()
    result = build(args.manifest, args.out, args.seed, args.real_stride, args.quality_exclusions)
    print(json.dumps(dict(status="complete", sample_count=result["sample_count"], counts=result["counts"],
                          dataset_sha256=result["dataset_sha256"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
