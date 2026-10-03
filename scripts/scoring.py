"""Run shape analysis and five-observation motion scoring from this repository.

Relative command-line paths are resolved from the repository root. Every
command writes to a new directory under outputs/ and preserves frozen artifacts.
The numerical implementations are imported from the accompanying source files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys


CODE = Path(__file__).resolve().parents[1]
PACKAGE = CODE
DATA = CODE / "artifacts" / "20260928" / "04_实验数据"
OUTPUTS = CODE / "outputs"
MODULES = CODE / "experiments" / "temporal_scorer"
CONFIG = CODE / "config"
DEFAULT_CLIP = "scripted_batch_v2_20260922__ep0_s42_left_horizontal"

# Set these before importing the numerical libraries. No command selects a GPU
# unless train --device cuda is explicitly supplied.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_variable] = "2"
sys.path.insert(0, str(CODE))
sys.path.insert(0, str(MODULES))


def resolved(path: str | Path) -> Path:
    path = Path(path)
    return (path if path.is_absolute() else CODE / path).resolve()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def new_output(args) -> Path:
    output = resolved(args.output or Path("outputs") / args.command)
    if output == OUTPUTS.resolve() or not output.is_relative_to(OUTPUTS.resolve()):
        raise ValueError("Output must be a new subdirectory under this repository's outputs/ directory")
    if output.exists():
        raise FileExistsError(f"Preserving existing output; choose another --output: {output}")
    return output


def rebuild_data(args, output: Path) -> None:
    import dataset

    # Source CSV paths in the manifest are relative to the repository root.
    # The builder retains source SHA256 checks, episode splits and seeds.
    dataset.build(CONFIG / "state_sources.json", output)


def evaluate(args, output: Path) -> None:
    import torch
    from model import FEATURE_VERSION, score_windows
    from train import baseline_scores, by_kind, load_dataset, metrics

    torch.set_num_threads(2)
    checkpoint = resolved(args.checkpoint)
    dataset_path = resolved(args.dataset)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    dataset_hash = digest(dataset_path)
    if saved["dataset_sha256"] != dataset_hash:
        raise ValueError("Dataset SHA256 differs from the frozen checkpoint")
    if saved["feature_version"] != FEATURE_VERSION:
        raise ValueError("Checkpoint feature version differs from the supplied code")
    parts = load_dataset(dataset_path)
    threshold = float(saved["validation_threshold"])
    baseline_threshold = float(saved["baseline_validation_threshold"])
    baseline_config = saved["baseline_config"]
    network, baseline = {}, {"config": baseline_config}
    predictions = {}
    for split in ("validation", "test"):
        part = parts[split]
        scores = score_windows(checkpoint, part["states"])
        base_scores = baseline_scores(part["states"], baseline_config)
        network[split] = metrics(part["labels"], scores, threshold)
        baseline[split] = metrics(part["labels"], base_scores, baseline_threshold)
        if split == "test":
            network["test_by_kind"] = by_kind(part, scores, threshold)
            baseline["test_by_kind"] = by_kind(part, base_scores, baseline_threshold)
        predictions[split] = (scores, base_scores)
    result = {
        "checkpoint_sha256": digest(checkpoint),
        "dataset_sha256": dataset_hash,
        "feature_version": FEATURE_VERSION,
        "evaluation_device": "cpu",
        "cpu_threads": 2,
        "thresholds_and_baseline_scales": "Loaded unchanged from the frozen checkpoint; no fitting or threshold selection",
        "network": network,
        "baseline": baseline,
        "network_minus_baseline_test": {
            "auroc": network["test"]["auroc_consistency_positive"] - baseline["test"]["auroc_consistency_positive"],
            "balanced_accuracy": network["test"]["balanced_accuracy"] - baseline["test"]["balanced_accuracy"],
        },
        "interpretation": "Original CV windows versus synthetic perturbations, not physical anomaly ground truth",
    }
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "evaluation.json", result)
    part = parts["test"]
    scores, base_scores = predictions["test"]
    with (output / "test_predictions.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("window_index", "source_group", "kind", "label", "consistency_score", "prediction_consistent", "baseline_score", "baseline_prediction_consistent"))
        for index, value in enumerate(scores):
            writer.writerow((index, part["groups"][index], part["kinds"][index], int(part["labels"][index]), float(value), int(value >= threshold), float(base_scores[index]), int(base_scores[index] >= baseline_threshold)))
    print(json.dumps({"network_test": network["test"], "baseline_test": baseline["test"]}, ensure_ascii=False))


def score_clips(args, output: Path) -> None:
    import torch
    import score

    torch.set_num_threads(2)
    checkpoint = resolved(args.checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    threshold = float(saved["validation_threshold"])
    if args.all_clips:
        paths = sorted((DATA / "generated_scores").glob("*/metrics.csv"))
    elif args.metrics:
        paths = [resolved(path) for path in args.metrics]
    else:
        paths = [DATA / "generated_scores" / DEFAULT_CLIP / "metrics.csv"]
    if not paths:
        raise FileNotFoundError("No metrics.csv inputs found")
    named = [(path.parent.name if path.name == "metrics.csv" else path.stem, path.resolve()) for path in paths]
    if len({name for name, _ in named}) != len(named):
        raise ValueError("Input clip names repeat; score those files in separate output directories")
    for _, path in named:
        if not path.is_file():
            raise FileNotFoundError(path)
    output.mkdir(parents=True, exist_ok=False)
    clips = {}
    for name, source in named:
        # apply_clip only uses ROOT to describe the input path in its summary.
        # External user inputs can be on another drive, so use their own parent
        # as the reference root when they are outside the extracted package.
        source_root = PACKAGE if source.is_relative_to(PACKAGE) else source.parent
        score.ROOT = source_root
        target = output / name
        summary = score.apply_clip(source, checkpoint, threshold, target)
        summary["source_metrics_reference_root"] = str(source_root)
        write_json(target / "summary.json", summary)
        clips[name] = summary
        print(f"SCORED {name}: {summary['motion_scored_windows']} windows / {summary['frame_count']} frames", flush=True)
    write_json(output / "application_manifest.json", {
        "checkpoint_sha256": digest(checkpoint),
        "device": "cpu", "cpu_threads": 2,
        "shape_threshold": 0.1, "motion_threshold": threshold,
        "threshold_selection": "Loaded unchanged from checkpoint",
        "clips": clips,
    })


def extract_demo(args, output: Path) -> None:
    import cv2
    from shape_analysis.analyze import analyze

    cv2.setNumThreads(2)
    analyze(resolved(args.input), output, template_path=resolved(args.template))


def extract_real(args, output: Path) -> None:
    # This module hides CUDA on import, so import it only in this CPU extraction
    # command. Training and evaluation never import it.
    import extract_states
    import cv2
    import h5py
    import numpy as np
    from shape_analysis.geometry import TTemplate

    cv2.setNumThreads(2)
    source = resolved(args.input)
    template_path = resolved(args.template)
    specification = json.loads(template_path.read_text(encoding="utf-8"))
    if specification["image_shape"] != [128, 128]:
        raise ValueError("The fixed template must use 128x128 coordinates")
    template = TTemplate(**specification["dimensions"])
    source_hash = digest(source)
    official = json.loads((CONFIG / "official_sources.json").read_text(encoding="utf-8"))
    sources = official["sequences"] if isinstance(official, dict) else official
    matched = next((item for item in sources if item["source_sha256"] == source_hash), None)
    sequence_id = args.sequence_id or (matched["sequence_id"] if matched else source.stem)
    rows, previous = [], None
    with h5py.File(source, "r") as data:
        images = data["obs/images/camera_1_color"]
        timestamps = data["timestamp"][:]
        if images.ndim != 4 or images.shape[-1] != 3 or images.dtype != np.uint8:
            raise ValueError("Expected RGB uint8 camera_1_color frames")
        if timestamps.shape != (len(images),) or len(images) < 8 or not np.isfinite(timestamps).all():
            raise ValueError("Expected at least eight frames and one finite timestamp per frame")
        image_shape = list(images.shape[1:])
        output.mkdir(parents=True, exist_ok=False)
        for index in range(len(images)):
            rgb = extract_states.square_rgb(images[index])
            row, fitted, _ = extract_states.extract_frame(rgb, template, previous)
            if fitted is not None:
                previous = {key: fitted[key] for key in ("cx", "cy", "angle_deg")}
            row.update(sequence_id=sequence_id, frame=index, timestamp_unix=float(timestamps[index]))
            rows.append(row)
            if (index + 1) % 50 == 0 or index + 1 == len(images):
                print(f"EXTRACTED {sequence_id}: {index + 1}/{len(images)} frames", flush=True)
    csv_path = output / "states.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=extract_states.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "summary.json", {
        "sequence_id": sequence_id,
        "source_file": str(source), "source_sha256": source_hash,
        "matched_pinned_official_source": matched,
        "template_sha256": digest(template_path), "template_dimensions": specification["dimensions"],
        "device": "cpu", "opencv_threads": 2,
        "frame_count": len(rows), "source_image_shape": image_shape,
        "valid_frame_count": sum(row["state_valid"] for row in rows),
        "timestamp_nonincreasing_steps": int(np.count_nonzero(np.diff(timestamps) <= 0)),
        "csv": "states.csv", "csv_sha256": digest(csv_path),
        "image_preprocessing": "camera_1 RGB; centered square crop; cv2.INTER_AREA resize128",
        "previous_pose": "Reset per episode; last finite fitted pose is an additional candidate, not interpolation",
        "human_labels_used": False,
    })


def train_model(args, output: Path) -> None:
    from train import train

    train(resolved(args.dataset), output, device=args.device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    handlers = {
        "rebuild-data": (rebuild_data, "Rebuild five-observation samples from the supplied pose CSVs"),
        "evaluate": (evaluate, "Recompute validation/test GRU and baseline scores with frozen thresholds"),
        "score": (score_clips, "Score the demo, all supplied clips, or specified metrics.csv inputs on CPU"),
        "extract-demo": (extract_demo, "Analyze the supplied 91-frame raw generated recording on CPU"),
        "extract-real": (extract_real, "Extract poses from one supplied official-format real HDF5 recording on CPU"),
        "train": (train_model, "Train a new GRU and baseline run; defaults to CPU"),
    }
    for name, (handler, help_text) in handlers.items():
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.set_defaults(handler=handler)
        command.add_argument("--output", type=Path, help=f"New output directory; default: outputs/{name}, relative to the repository root")
        if name in ("evaluate", "train"):
            command.add_argument("--dataset", type=Path, default=DATA / "samples" / "dataset.npz")
        if name in ("evaluate", "score"):
            command.add_argument("--checkpoint", type=Path, default=DATA / "model" / "best.pt")
        if name == "score":
            selection = command.add_mutually_exclusive_group()
            selection.add_argument("--metrics", type=Path, nargs="+", help="One or more pose/analysis CSVs; relative paths start at the repository root")
            selection.add_argument("--all-clips", action="store_true", help="Score every supplied generated_scores/*/metrics.csv")
        if name in ("extract-demo", "extract-real"):
            command.add_argument("--template", type=Path, default=CONFIG / "template.json")
            if name == "extract-demo":
                command.add_argument("--input", type=Path, default=CODE / "examples" / "left_push.hdf5")
            else:
                command.add_argument("--input", type=Path, required=True, help="Official-format HDF5 with camera_1_color and timestamp")
                command.add_argument("--sequence-id", help="Optional output sequence identifier; otherwise match the pinned source SHA256 or use the filename")
        if name == "train":
            command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    output = new_output(args)
    args.handler(args, output)
    print(f"OUTPUT {output}", flush=True)


if __name__ == "__main__":
    main()
