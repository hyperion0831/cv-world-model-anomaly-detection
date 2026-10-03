"""Train a five-frame consistency scorer on pre-split original/corrupted windows.

Example: python experiments/temporal_scorer/train.py --dataset dataset.npz --output run
Training defaults to CUDA when available. The test split is evaluated only after
all selection; inference checkpoints remain portable to CPU.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn

try:
    from .model import FEATURE_NAMES, FEATURE_VERSION, TemporalScorer, features, validate_states, wrap_degrees
except ImportError:
    from model import FEATURE_NAMES, FEATURE_VERSION, TemporalScorer, features, validate_states, wrap_degrees


SEED = 20260927
KINDS = ("positive", "single_position", "single_angle", "noise")


def load_dataset(path: Path) -> dict:
    result = {}
    with np.load(path, allow_pickle=False) as archive:
        for split in ("train", "validation", "test"):
            part = {key: archive[f"{split}_{key}"] for key in ("states", "labels", "groups", "kinds")}
            states, single = validate_states(part["states"])
            if single or len(states) == 0:
                raise ValueError(f"{split}: a nonempty batch of five-frame windows is required")
            n = len(states)
            for key in ("labels", "groups", "kinds"):
                if part[key].shape != (n,):
                    raise ValueError(f"{split}_{key} must have shape ({n},)")
            labels = np.asarray(part["labels"], dtype=np.float32)
            if not np.isfinite(labels).all() or set(np.unique(labels)) != {0.0, 1.0}:
                raise ValueError(f"{split}: both binary classes 0 and 1 are required")
            if part["groups"].dtype.kind not in "US" or part["kinds"].dtype.kind not in "US":
                raise ValueError(f"{split}: group and kind arrays must use NumPy string dtypes")
            groups, kinds = part["groups"].astype(str), part["kinds"].astype(str)
            if np.any(groups == "") or not set(kinds).issubset(KINDS):
                raise ValueError(f"{split}: blank group or unknown corruption kind")
            if not np.array_equal(kinds == "positive", labels == 1):
                raise ValueError(f"{split}: kind=positive must correspond exactly to label=1")
            result[split] = {"states": states, "labels": labels, "groups": groups, "kinds": kinds}
    for first, second in (("train", "validation"), ("train", "test"), ("validation", "test")):
        overlap = set(result[first]["groups"]) & set(result[second]["groups"])
        if overlap:
            raise ValueError(f"Source groups leak between {first} and {second}: {sorted(overlap)}")
    return result


def auc_roc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    negatives = len(labels) - positives
    if positives == 0 or negatives == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    values = scores[order]
    boundaries = np.r_[0, np.flatnonzero(np.diff(values)) + 1, len(values)]
    ranks = np.empty(len(values), dtype=np.float64)
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[start:stop]] = (start + 1 + stop) / 2.0
    return float((ranks[labels].sum() - positives * (positives + 1) / 2.0) / (positives * negatives))


def metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    truth = np.asarray(labels, dtype=bool)
    prediction = np.asarray(scores) >= threshold
    tp = int(np.sum(truth & prediction))
    tn = int(np.sum(~truth & ~prediction))
    fp = int(np.sum(~truth & prediction))
    fn = int(np.sum(truth & ~prediction))
    pos_recall = tp / (tp + fn) if tp + fn else None
    neg_recall = tn / (tn + fp) if tn + fp else None
    return {
        "n": len(truth), "threshold": float(threshold),
        "auroc_consistency_positive": auc_roc(truth, scores),
        "balanced_accuracy": (pos_recall + neg_recall) / 2 if pos_recall is not None and neg_recall is not None else None,
        "accuracy": (tp + tn) / len(truth),
        "f1_consistency_positive": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "f1_corruption_positive": 2 * tn / (2 * tn + fp + fn) if 2 * tn + fp + fn else 0.0,
        "original_acceptance_recall": pos_recall,
        "corruption_detection_recall": neg_recall,
        "original_false_alarm_rate": fn / (tp + fn) if tp + fn else None,
        "confusion_consistency_positive": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def choose_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, dict]:
    """Max validation balanced accuracy; ties choose threshold nearest 0.5."""
    truth = np.asarray(labels, dtype=np.int64)
    values = np.asarray(scores, dtype=np.float64)
    order = np.argsort(-values, kind="mergesort")
    sorted_scores, sorted_truth = values[order], truth[order]
    end = np.r_[np.flatnonzero(np.diff(sorted_scores)) + 1, len(values)]
    count_pos = np.cumsum(sorted_truth)[end - 1]
    count_neg = end - count_pos
    positives, negatives = int(truth.sum()), len(truth) - int(truth.sum())
    if not positives or not negatives:
        raise ValueError("Threshold selection requires both validation classes")
    candidates = np.r_[np.nextafter(sorted_scores[0], np.inf), sorted_scores[end - 1]]
    balanced = np.r_[0.5, 0.5 * (count_pos / positives + 1.0 - count_neg / negatives)]
    best = np.flatnonzero(np.isclose(balanced, balanced.max(), rtol=0, atol=1e-12))
    selected = best[np.argmin(np.abs(candidates[best] - 0.5))]
    threshold = float(candidates[selected])
    return threshold, metrics(labels, scores, threshold)


def motion_components(states: np.ndarray) -> np.ndarray:
    batch, _ = validate_states(states)
    delta_xy = np.diff(batch[:, :, :2], axis=1)
    delta_angle = wrap_degrees(np.diff(batch[:, :, 2], axis=1))
    return np.column_stack((
        np.linalg.norm(delta_xy, axis=2).max(axis=1),
        np.abs(delta_angle).max(axis=1),
        np.linalg.norm(np.diff(delta_xy, axis=1), axis=2).max(axis=1),
        np.abs(wrap_degrees(np.diff(delta_angle, axis=1))).max(axis=1),
    ))


def fit_baseline(train: dict) -> dict:
    components = motion_components(train["states"][train["labels"] == 1])
    quantiles = (0.95, 0.95, 0.90, 0.90)
    raw_scales = np.asarray([np.quantile(components[:, j], q) for j, q in enumerate(quantiles)])
    # Floors avoid division by zero in stationary training data; they are fixed
    # constants in the original pixel/degree units, never fit on validation/test.
    floors = np.array([1e-3, 1e-3, 1e-3, 1e-3])
    return {
        "components": ["max_step_distance_px", "max_wrapped_step_angle_deg", "max_second_difference_distance_px", "max_wrapped_second_difference_angle_deg"],
        "quantiles": list(quantiles), "training_positive_quantiles": raw_scales.tolist(),
        "scale_floors": floors.tolist(), "scales": np.maximum(raw_scales, floors).tolist(),
        "formula": "consistency = 1 / (1 + max(components / scales))",
    }


def baseline_scores(states: np.ndarray, config: dict) -> np.ndarray:
    anomaly = np.max(motion_components(states) / np.asarray(config["scales"]), axis=1)
    return 1.0 / (1.0 + anomaly)


def by_kind(part: dict, scores: np.ndarray, threshold: float) -> dict:
    result = {}
    original = part["labels"] == 1
    for kind in KINDS:
        selected = part["kinds"] == kind
        if not selected.any():
            result[kind] = {"n": 0}
            continue
        record = metrics(part["labels"][selected], scores[selected], threshold)
        if kind != "positive":
            comparison = original | selected
            record["auroc_vs_original"] = auc_roc(part["labels"][comparison], scores[comparison])
        result[kind] = record
    return result


def predict(model: TemporalScorer, inputs: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.inference_mode():
        return torch.sigmoid(model(inputs)).cpu().numpy()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    """Serialize tensors plus JSON-only metadata, compatible with weights_only."""
    metadata = {key: value for key, value in checkpoint.items() if key != "state_dict"}
    # JSON reconstruction strips NumPy string subclasses from nested containers.
    # Unsupported metadata fails here rather than making an unsafe-load checkpoint.
    safe = json.loads(json.dumps(metadata, ensure_ascii=False, allow_nan=False))
    safe["state_dict"] = {name: tensor.detach().cpu() for name, tensor in checkpoint["state_dict"].items()}
    torch.save(safe, path)


def configure_device(device: str, seed: int = SEED) -> torch.device:
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but is unavailable in this Python environment")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    return torch.device(device)


def train(dataset_path: Path, output: Path, device: str = "auto") -> dict:
    expected = ("best.pt", "history.csv", "evaluation.json", "test_predictions.csv", "training_config.json")
    if any((output / filename).exists() for filename in expected):
        raise FileExistsError("Output contains an existing run; choose a new output directory")
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    data = load_dataset(dataset_path)
    output.mkdir(parents=True, exist_ok=True)
    requested_device = device
    target_device = configure_device(device)
    config = {
        "seed": SEED, "requested_device": requested_device, "device": str(target_device), "cpu_threads": 2,
        "gpu_name": torch.cuda.get_device_name(target_device) if target_device.type == "cuda" else None,
        "cuda_version": torch.version.cuda, "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
        "model_config": {"input_size": 7, "hidden_size": 32, "window_length": 5},
        "feature_version": FEATURE_VERSION, "feature_names": list(FEATURE_NAMES),
        "fixed_coordinate_scale": 128.0, "learned_normalization": False,
        "optimizer": "Adam", "learning_rate": 1e-3, "weight_decay": 1e-4,
        "batch_size": 128, "max_epochs": 100, "patience": 12, "early_stop_min_delta": 1e-6,
        "checkpoint_selection": "minimum validation unweighted binary cross entropy",
        "threshold_selection": "maximum validation balanced accuracy; ties nearest 0.5",
        "dataset_path": str(dataset_path.resolve()), "dataset_sha256": dataset_hash,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "torch_version": str(torch.__version__), "numpy_version": str(np.__version__),
        "score_meaning": "consistency with original training windows versus constructed corruptions; not calibrated physical probability",
        "splits": {name: {"n": len(part["labels"]), "groups": sorted({str(group) for group in part["groups"]}), "kind_counts": {kind: int(np.sum(part["kinds"] == kind)) for kind in KINDS}} for name, part in data.items()},
    }
    write_json(output / "training_config.json", config)
    x_train = torch.from_numpy(features(data["train"]["states"])).to(target_device)
    y_train = torch.from_numpy(data["train"]["labels"]).to(target_device)
    x_validation = torch.from_numpy(features(data["validation"]["states"])).to(target_device)
    y_validation = torch.from_numpy(data["validation"]["labels"]).to(target_device)
    model = TemporalScorer(hidden_size=32).to(target_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    history, best_loss, stale, best_epoch = [], float("inf"), 0, 0
    generator = torch.Generator(device="cpu").manual_seed(SEED)
    for epoch in range(1, 101):
        model.train()
        order = torch.randperm(len(x_train), generator=generator)
        total_loss = 0.0
        for start in range(0, len(order), 128):
            indices = order[start:start + 128].to(target_device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(x_train[indices]), y_train[indices])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        model.eval()
        with torch.inference_mode():
            validation_loss = float(loss_fn(model(x_validation), y_validation))
        history.append({"epoch": epoch, "train_bce": total_loss / len(x_train), "validation_bce": validation_loss})
        if validation_loss < best_loss - 1e-6:
            best_loss, best_epoch, stale = validation_loss, epoch, 0
            save_checkpoint(output / "best.pt", {
                "state_dict": {name: tensor.detach().cpu() for name, tensor in model.state_dict().items()},
                "model_config": config["model_config"],
                "feature_version": FEATURE_VERSION, "feature_names": list(FEATURE_NAMES),
                "dataset_sha256": dataset_hash, "seed": SEED,
                "epoch": epoch, "validation_bce": validation_loss, "training_config": config,
            })
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or stale >= 12:
            print(f"epoch={epoch} train_bce={history[-1]['train_bce']:.6f} validation_bce={validation_loss:.6f} best_epoch={best_epoch}", flush=True)
        if stale >= 12:
            break
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("epoch", "train_bce", "validation_bce"))
        writer.writeheader()
        writer.writerows(history)
    return evaluate_saved(dataset_path, output, requested_device)


def evaluate_saved(dataset_path: Path, output: Path, device: str = "auto") -> dict:
    """Evaluate a frozen saved network once; never train or replace its weights.

    This also resumes a run whose training finished but post-training loading or
    evaluation failed. Any existing evaluation output blocks a second evaluation.
    """
    if any((output / filename).exists() for filename in ("evaluation.json", "test_predictions.csv")):
        raise FileExistsError("Evaluation outputs already exist; refusing another test evaluation")
    config = json.loads((output / "training_config.json").read_text(encoding="utf-8"))
    checkpoint = torch.load(output / "best.pt", map_location="cpu", weights_only=True)
    dataset_hash = hashlib.sha256(dataset_path.read_bytes()).hexdigest()
    if dataset_hash != config["dataset_sha256"] or dataset_hash != checkpoint["dataset_sha256"]:
        raise ValueError("Dataset SHA differs from the frozen training run")
    if checkpoint["feature_version"] != FEATURE_VERSION or config["feature_version"] != FEATURE_VERSION:
        raise ValueError("Feature version differs from the frozen training run")
    if checkpoint["model_config"] != config["model_config"] or checkpoint["seed"] != config["seed"]:
        raise ValueError("Checkpoint model configuration or seed differs from saved training metadata")
    with (output / "history.csv").open(newline="", encoding="utf-8") as handle:
        history = list(csv.DictReader(handle))
    best_epoch, best_loss = int(checkpoint["epoch"]), float(checkpoint["validation_bce"])
    best_row = [row for row in history if int(row["epoch"]) == best_epoch]
    if len(best_row) != 1 or not np.isclose(float(best_row[0]["validation_bce"]), best_loss, atol=1e-9, rtol=0):
        raise ValueError("Saved best epoch does not match the preserved training history")
    data = load_dataset(dataset_path)
    target_device = configure_device(device, seed=int(checkpoint["seed"]))
    model = TemporalScorer(hidden_size=int(checkpoint["model_config"]["hidden_size"])).to(target_device)
    model.load_state_dict(checkpoint["state_dict"])
    x_validation = torch.from_numpy(features(data["validation"]["states"])).to(target_device)
    validation_scores = predict(model, x_validation)
    threshold, validation_metrics = choose_threshold(data["validation"]["labels"], validation_scores)
    baseline = fit_baseline(data["train"])
    baseline_validation = baseline_scores(data["validation"]["states"], baseline)
    baseline_threshold, baseline_validation_metrics = choose_threshold(data["validation"]["labels"], baseline_validation)
    checkpoint["validation_threshold"] = threshold
    checkpoint["baseline_config"] = baseline
    checkpoint["baseline_validation_threshold"] = baseline_threshold
    save_checkpoint(output / "best.pt", checkpoint)
    # Test inference occurs once, after the model and both thresholds are fixed.
    test_scores = predict(model, torch.from_numpy(features(data["test"]["states"])).to(target_device))
    baseline_test = baseline_scores(data["test"]["states"], baseline)
    test_metrics = metrics(data["test"]["labels"], test_scores, threshold)
    baseline_test_metrics = metrics(data["test"]["labels"], baseline_test, baseline_threshold)
    evaluation = {
        "dataset_sha256": dataset_hash, "feature_version": FEATURE_VERSION, "seed": int(checkpoint["seed"]),
        "evaluation_device": str(target_device),
        "best_epoch": best_epoch, "epochs_run": len(history), "best_validation_bce": best_loss,
        "network": {"validation": validation_metrics, "test": test_metrics, "test_by_kind": by_kind(data["test"], test_scores, threshold)},
        "baseline": {"config": baseline, "validation": baseline_validation_metrics, "test": baseline_test_metrics, "test_by_kind": by_kind(data["test"], baseline_test, baseline_threshold)},
        "network_minus_baseline_test": {
            "auroc": test_metrics["auroc_consistency_positive"] - baseline_test_metrics["auroc_consistency_positive"],
            "balanced_accuracy": test_metrics["balanced_accuracy"] - baseline_test_metrics["balanced_accuracy"],
        },
        "limitations": [
            "Negative windows are synthetic corruptions; performance does not establish real-world physical validity or calibration.",
            "Original observed trajectories are construction positives, not independently verified physical-consistency labels.",
            "Overlapping windows within one episode are dependent; these window-level metrics have no independent-sample confidence claim.",
            "Test data is used once after validation selection; any future tuning on these results makes this a development test.",
        ],
    }
    write_json(output / "evaluation.json", evaluation)
    with (output / "test_predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("window_index", "source_group", "kind", "label", "consistency_score", "prediction_consistent", "baseline_score", "baseline_prediction_consistent"))
        for i, score in enumerate(test_scores):
            writer.writerow((i, data["test"]["groups"][i], data["test"]["kinds"][i], int(data["test"]["labels"][i]), float(score), int(score >= threshold), float(baseline_test[i]), int(baseline_test[i] >= baseline_threshold)))
    print(json.dumps({"output": str(output.resolve()), "best_epoch": best_epoch, "test": test_metrics, "baseline_test": baseline_test_metrics}, ensure_ascii=False), flush=True)
    return evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--evaluate-only", action="store_true", help="Evaluate existing frozen checkpoint without retraining; refuses existing evaluation outputs")
    args = parser.parse_args()
    if args.evaluate_only:
        evaluate_saved(args.dataset, args.output, args.device)
    else:
        train(args.dataset, args.output, args.device)


if __name__ == "__main__":
    main()
