"""Train and evaluate mask-feature GRUs on source-separated constructed samples.

python experiments/anomaly_v2/train.py --dataset DATA/dataset.npz --output NEW --device cuda
All selections use train/validation only. Test windows are scored after freezing
weights and threshold; labels describe permutation or SAM-rule construction.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch import nn

try:
    from .models import SCHEMA, MaskFeatureGRU, fit_scaler, transform, predict
except ImportError:
    from models import SCHEMA, MaskFeatureGRU, fit_scaler, transform, predict


SPLITS = ("train", "validation", "test")
KINDS = ("real_normal", "generated_normal", "shuffle", "deformation")


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save_json(path, obj):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def load_dataset(path):
    with np.load(path, allow_pickle=False) as z:
        required = ("features", "labels", "split", "groups", "kinds", "sample_ids")
        data = {key: z[key] for key in required}
        data["gains"] = z["gains"] if "gains" in z else None
    x, y = data["features"], data["labels"]
    if x.ndim != 3 or x.shape[1] != 5 or x.shape[2] < 7 or not np.isfinite(x).all():
        raise ValueError("Expected finite feature array [N,5,D>=7]")
    n = len(x)
    if not n or y.shape != (n,) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected nonempty binary anomaly labels")
    for key in ("split", "groups", "kinds", "sample_ids"):
        if data[key].shape != (n,) or data[key].dtype.kind not in "US":
            raise ValueError("Expected string metadata: " + key)
        data[key] = data[key].astype(str)
        if np.any(data[key] == ""):
            raise ValueError("Blank metadata: " + key)
    if len(set(data["sample_ids"])) != n:
        raise ValueError("Repeated sample IDs")
    if not set(data["split"]).issubset(SPLITS) or not set(data["kinds"]).issubset(KINDS):
        raise ValueError("Unknown split or sample kind")
    if not np.array_equal(np.isin(data["kinds"], ["shuffle", "deformation"]), y == 1):
        raise ValueError("Kind/label mismatch")
    if data["gains"] is not None and data["gains"].shape != (n, 5):
        raise ValueError("Expected diagnostic gains [N,5]")
    for group in set(data["groups"]):
        if len(set(data["split"][data["groups"] == group])) != 1:
            raise ValueError("Source group leaks across splits: " + group)
    result = {}
    for split in SPLITS:
        mask = data["split"] == split
        if not mask.any():
            raise ValueError("Empty split: " + split)
        result[split] = {key: value[mask] if value is not None else None for key, value in data.items()}
        if split != "test" and set(y[mask]) != {0, 1}:
            raise ValueError("Both classes required for training/selection: " + split)
    return result


def sample_weights(labels, kinds, groups):
    """Equal total mass per present label, then kind, then source group.

    Returned weights have mean one. Overlapping windows from a longer source
    cannot acquire more loss mass than another source of the same kind.
    """
    labels, kinds, groups = map(np.asarray, (labels, kinds, groups))
    if not len(labels) or labels.shape != kinds.shape or labels.shape != groups.shape:
        raise ValueError("Invalid weighting arrays")
    weights = np.zeros(len(labels), np.float64)
    classes = np.unique(labels)
    for label in classes:
        class_mask = labels == label
        class_kinds = np.unique(kinds[class_mask])
        for kind in class_kinds:
            kind_mask = class_mask & (kinds == kind)
            sources = np.unique(groups[kind_mask])
            for group in sources:
                mask = kind_mask & (groups == group)
                weights[mask] = 1 / (len(classes) * len(class_kinds) * len(sources) * mask.sum())
    return (weights * len(weights)).astype(np.float32)


def auc_roc(y, scores):
    y, scores = np.asarray(y, bool), np.asarray(scores, float)
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="mergesort")
    boundaries = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1, len(scores)]
    ranks = np.empty(len(scores))
    for start, stop in zip(boundaries[:-1], boundaries[1:]):
        ranks[order[start:stop]] = (start + 1 + stop) / 2
    return float((ranks[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(y, scores):
    y, scores = np.asarray(y, bool), np.asarray(scores, float)
    if not y.sum():
        return None
    order = np.argsort(-scores, kind="mergesort")
    ends = np.r_[np.flatnonzero(np.diff(scores[order])) + 1, len(scores)]
    tp = np.cumsum(y[order])[ends - 1]
    recall = tp / y.sum()
    return float(np.sum(np.diff(np.r_[0., recall]) * tp / ends))


def metrics(y, scores, threshold):
    y, scores = np.asarray(y, bool), np.asarray(scores, float)
    if y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid metric inputs")
    pred = scores >= threshold
    tp, tn = int((y & pred).sum()), int((~y & ~pred).sum())
    fp, fn = int((~y & pred).sum()), int((y & ~pred).sum())
    recall = tp / (tp + fn) if tp + fn else None
    fpr = fp / (fp + tn) if fp + tn else None
    precision = tp / (tp + fp) if tp + fp else None
    return dict(n=len(y), positives=int(y.sum()), negatives=int((~y).sum()), threshold=float(threshold),
                auroc=auc_roc(y, scores), average_precision=average_precision(y, scores),
                balanced_accuracy=(recall + 1 - fpr) / 2 if recall is not None and fpr is not None else None,
                accuracy=(tp + tn) / len(y) if len(y) else None, recall=recall, false_positive_rate=fpr,
                precision=precision, confusion=dict(tp=tp, tn=tn, fp=fp, fn=fn))


def choose_threshold(y, scores):
    """Maximize validation BA; tied values closest to .5, then larger threshold."""
    y, scores = np.asarray(y, np.int64), np.asarray(scores, float)
    if set(np.unique(y)) != {0, 1} or not np.isfinite(scores).all():
        raise ValueError("Threshold selection requires both finite validation classes")
    order = np.argsort(-scores, kind="mergesort")
    values, truth = scores[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(values)) + 1, len(values)]
    tp = np.cumsum(truth)[ends - 1]
    fp = ends - tp
    candidates = np.r_[np.nextafter(values[0], np.inf), values[ends - 1]]
    ba = np.r_[.5, .5 * (tp / y.sum() + 1 - fp / (len(y) - y.sum()))]
    tied = np.flatnonzero(np.isclose(ba, ba.max(), rtol=0, atol=1e-12))
    selected = tied[np.argmin(np.abs(candidates[tied] - .5))]
    return float(candidates[selected])


def motion_components(features):
    x = np.asarray(features)
    xy, angle = x[:, 1:, 4:6], x[:, 1:, 6]
    second_angle = (np.diff(angle, axis=1) + 1) % 2 - 1
    return np.column_stack((np.linalg.norm(xy, axis=-1).max(axis=1), np.abs(angle).max(axis=1),
                            np.linalg.norm(np.diff(xy, axis=1), axis=-1).max(axis=1),
                            np.abs(second_angle).max(axis=1)))


def fit_baseline(train):
    values = motion_components(train["features"][train["labels"] == 0])
    quantiles = [.95, .95, .90, .90]
    raw = [float(np.quantile(values[:, i], q)) for i, q in enumerate(quantiles)]
    return dict(scales=np.maximum(raw, 1e-4).tolist(), raw_quantiles=raw, quantiles=quantiles,
                scale_floor=1e-4, fit_sources="all train normal kinds only",
                components=["max_step_xy_over128", "max_double_axis_step_over_pi",
                            "max_second_difference_xy_over128", "max_wrapped_double_axis_second_difference_over_pi"],
                formula="a=max(component/scale); anomaly_score=a/(1+a)")


def baseline_scores(part, config, use_shape=False):
    severity = np.max(motion_components(part["features"]) / np.asarray(config["scales"]), axis=1)
    if use_shape:
        if part.get("gains") is None or not np.isfinite(part["gains"]).all():
            raise ValueError("Shape-rule diagnostic requires finite recorded gains")
        severity = np.maximum(severity, np.max(part["gains"], axis=1) / .1)
    return severity / (1 + severity)


def evaluate(part, scores, threshold):
    y, kinds, groups = part["labels"], part["kinds"], part["groups"]
    result = {"overall": metrics(y, scores, threshold),
              "by_kind": {k: metrics(y[kinds == k], scores[kinds == k], threshold) for k in KINDS},
              "by_source": {g: metrics(y[groups == g], scores[groups == g], threshold) for g in sorted(set(groups))},
              "comparisons": {}}
    for name, selected_kinds in {
        "shuffle_vs_real_normal": ["shuffle", "real_normal"],
        "deformation_vs_generated_normal": ["deformation", "generated_normal"],
        "deformation_vs_all_normal": ["deformation", "generated_normal", "real_normal"],
    }.items():
        mask = np.isin(kinds, selected_kinds)
        result["comparisons"][name] = metrics(y[mask], scores[mask], threshold)
    macro = {}
    for key in ("auroc", "average_precision", "balanced_accuracy", "recall", "false_positive_rate"):
        values = [v[key] for v in result["by_source"].values() if v[key] is not None]
        macro[key] = {"mean": float(np.mean(values)) if values else None, "sources": len(values)}
    result["source_macro"] = macro
    return result


def prediction_csv(path, data, scores, threshold):
    with Path(path).open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["split", "sample_id", "source_group", "kind", "label", "anomaly_score", "threshold", "prediction"])
        writer.writeheader()
        for split, part in data.items():
            for i, score in enumerate(scores[split]):
                writer.writerow(dict(split=split, sample_id=str(part["sample_ids"][i]), source_group=str(part["groups"][i]),
                                     kind=str(part["kinds"][i]), label=int(part["labels"][i]), anomaly_score=float(score),
                                     threshold=float(threshold), prediction=int(score >= threshold)))


def set_seed(seed, device):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def train_one(data, out, feature_indices, seed, device, hyper, source_info):
    out.mkdir(exist_ok=False)
    started = time.perf_counter()
    set_seed(seed, device)
    scaler = fit_scaler(data["train"]["features"][:, :, feature_indices])
    inputs = {name: transform(part["features"][:, :, feature_indices], scaler) for name, part in data.items()}
    x = torch.from_numpy(inputs["train"]).to(device)
    y = torch.as_tensor(data["train"]["labels"], dtype=torch.float32, device=device)
    weight = torch.from_numpy(sample_weights(y.cpu().numpy(), data["train"]["kinds"], data["train"]["groups"])).to(device)
    xv = torch.from_numpy(inputs["validation"]).to(device)
    yv = torch.as_tensor(data["validation"]["labels"], dtype=torch.float32, device=device)
    wv = torch.from_numpy(sample_weights(yv.cpu().numpy(), data["validation"]["kinds"], data["validation"]["groups"])).to(device)
    model_config = dict(input_size=len(feature_indices), hidden_size=hyper["hidden_size"])
    model = MaskFeatureGRU(**model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hyper["learning_rate"], weight_decay=hyper["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(reduction="none")
    config = dict(**source_info, seed=seed, requested_device=str(device), model_config=model_config,
                  feature_indices=list(feature_indices), scaler=scaler, hyperparameters=hyper,
                  parameter_count=sum(p.numel() for p in model.parameters()), created_utc=now(),
                  loss_weighting="equal labels; within label equal kinds; within kind equal source groups; mean weight one",
                  checkpoint_selection="minimum validation label-kind-source-balanced BCE",
                  threshold_selection="maximum unweighted validation balanced accuracy; ties nearest .5 then larger",
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  torch=str(torch.__version__), numpy=str(np.__version__))
    save_json(out / "config.json", config)
    best_loss, best_state, best_epoch, stale = float("inf"), None, None, 0
    try:
        with (out / "history.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_weighted_bce", "validation_weighted_bce", "validation_bce", "elapsed_seconds"])
            writer.writeheader()
            for epoch in range(1, hyper["max_epochs"] + 1):
                model.train()
                permutation = torch.randperm(len(x), device=device)
                train_loss = 0.
                for start in range(0, len(x), hyper["batch_size"]):
                    idx = permutation[start:start + hyper["batch_size"]]
                    optimizer.zero_grad(set_to_none=True)
                    weighted = loss_fn(model(x[idx]), y[idx]) * weight[idx]
                    loss = weighted.mean()
                    loss.backward()
                    optimizer.step()
                    train_loss += float(weighted.detach().sum().cpu())
                model.eval()
                with torch.inference_mode():
                    per_sample = loss_fn(model(xv), yv)
                    val_loss = float((per_sample * wv).mean().cpu())
                    val_unweighted = float(per_sample.mean().cpu())
                if not np.isfinite([train_loss, val_loss, val_unweighted]).all():
                    raise FloatingPointError("Non-finite training loss")
                writer.writerow(dict(epoch=epoch, train_weighted_bce=train_loss / len(x),
                                     validation_weighted_bce=val_loss, validation_bce=val_unweighted,
                                     elapsed_seconds=time.perf_counter() - started))
                f.flush()
                if val_loss < best_loss - 1e-6:
                    best_loss, best_epoch, stale = val_loss, epoch, 0
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                else:
                    stale += 1
                if stale >= hyper["patience"]:
                    break
        model.load_state_dict(best_state)
        val_scores = predict(model, inputs["validation"], device)
        threshold = choose_threshold(data["validation"]["labels"], val_scores)
        # Test labels and scores do not participate in any selection above.
        scores = {name: predict(model, values, device) for name, values in inputs.items()}
        checkpoint = dict(schema=SCHEMA, state_dict=best_state, model_config=model_config,
                          source_feature_count=data["train"]["features"].shape[2], feature_indices=list(feature_indices),
                          scaler=scaler, threshold=threshold, seed=seed, best_epoch=best_epoch,
                          dataset_sha256=source_info["dataset_sha256"], feature_names=source_info.get("feature_names"),
                          label_semantics="1=constructed anomaly; 0=unmodified real or low-gain generated window")
        torch.save(checkpoint, out / "best.pt")
        result = dict(seed=seed, best_epoch=best_epoch, best_validation_weighted_bce=best_loss,
                      epochs_completed=epoch, threshold=threshold, wall_seconds=time.perf_counter() - started,
                      checkpoint_sha256=sha(out / "best.pt"), splits={name: evaluate(data[name], s, threshold) for name, s in scores.items()})
        save_json(out / "evaluation.json", result)
        prediction_csv(out / "predictions.csv", data, scores, threshold)
        save_json(out / "completion.json", dict(status="complete", completed_utc=now()))
        return result
    except BaseException as exc:
        save_json(out / "failure.json", dict(status="failed", at_utc=now(), error=str(exc), traceback=traceback.format_exc()))
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0 or min(args.epochs, args.patience, args.batch_size) < 1:
        p.error("Invalid seeds or training limits")
    data = load_dataset(args.dataset)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = args.dataset.with_name("metadata.json")
    source_info = dict(dataset=str(args.dataset.resolve()), dataset_sha256=sha(args.dataset),
                       metadata_sha256=sha(metadata) if metadata.is_file() else None,
                       feature_names=json.loads(metadata.read_text(encoding="utf-8")).get("feature_names") if metadata.is_file() else None,
                       source_code_sha256={str(Path(__file__).name): sha(__file__), "models.py": sha(Path(__file__).with_name("models.py"))},
                       split_sources={split: sorted(set(part["groups"])) for split, part in data.items()},
                       split_kind_counts={split: {kind: int((part["kinds"] == kind).sum()) for kind in KINDS} for split, part in data.items()},
                       label_semantics="1=permutation or SAM-shape-rule candidate; 0=original real or low-gain generated",
                       source_of_labels="automatic construction; no human labels")
    hyper = dict(hidden_size=32, learning_rate=.001, weight_decay=.0001, max_epochs=args.epochs,
                 patience=args.patience, batch_size=args.batch_size, scaler_floor=.001)
    save_json(args.output / "protocol.json", dict(**source_info, hyperparameters=hyper, seeds=args.seeds,
                                                argv=sys.argv, cwd=str(Path.cwd()), started_utc=now(), device=args.device,
                                                comparison="motion-only vs motion-and-shape GRU, same split and training settings"))
    baseline = fit_baseline(data["train"])
    save_json(args.output / "baseline_config.json", baseline)
    results = {}
    for name, use_shape in [("motion_jump", False), ("shape_motion_rule", True)]:
        if use_shape and any(part["gains"] is None or not np.isfinite(part["gains"]).all() for part in data.values()):
            results[name] = dict(status="unavailable", reason="Missing finite diagnostic gains")
            continue
        scores = {split: baseline_scores(part, baseline, use_shape) for split, part in data.items()}
        threshold = choose_threshold(data["validation"]["labels"], scores["validation"])
        result = dict(threshold=threshold, splits={split: evaluate(data[split], value, threshold) for split, value in scores.items()},
                      interpretation="SAM rule used to construct deformation labels; rule agreement is circular, not independent accuracy" if use_shape else "train-scaled motion statistics")
        folder = args.output / name; folder.mkdir()
        save_json(folder / "evaluation.json", result)
        prediction_csv(folder / "predictions.csv", data, scores, threshold)
        results[name] = result
    for name, indices in [("motion_gru", list(range(7))), ("shape_motion_gru", list(range(data["train"]["features"].shape[2])))]:
        results[name] = []
        for seed in args.seeds:
            result = train_one(data, args.output / f"{name}_s{seed}", indices, seed, device, hyper, source_info)
            results[name].append(result)
            print(json.dumps({"model": name, "seed": seed, "best_epoch": result["best_epoch"],
                              "test": result["splits"]["test"]["overall"]}, ensure_ascii=False), flush=True)
    summary = dict(results=results, completed_utc=now(),
                   evaluation_scope="Constructed shuffle discrimination and agreement with SAM-rule weak deformation labels; grouped source holdout",
                   seed_summary={})
    for name in ("motion_gru", "shape_motion_gru"):
        summary["seed_summary"][name] = {}
        for metric in ("auroc", "average_precision", "balanced_accuracy", "recall", "false_positive_rate"):
            values = [r["splits"]["test"]["overall"][metric] for r in results[name]]
            values = [v for v in values if v is not None]
            summary["seed_summary"][name][metric] = dict(mean=float(np.mean(values)) if values else None,
                                                         std=float(np.std(values)) if values else None, seeds=len(values))
    save_json(args.output / "summary.json", summary)
    save_json(args.output / "completion.json", dict(status="complete", completed_utc=now(), school_gpu_used=False))


if __name__ == "__main__":
    main()
