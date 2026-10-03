"""Retrospective synthetic metric comparison under an archived fixed policy."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def auc_pairwise(positive, negative):
    """P(score_positive > score_negative) + 0.5 P(tie)."""
    positive, negative = np.asarray(positive), np.asarray(negative)
    if not len(positive) or not len(negative):
        raise ValueError("Both classes are needed for AUROC")
    differences = positive[:, None] - negative[None, :]
    return float(np.mean((differences > 0) + .5 * (differences == 0)))


def auc_rank(positive, negative):
    """Independent midrank calculation for checking the pairwise implementation."""
    values = np.concatenate([positive, negative])
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + 1 + end) / 2
        start = end
    npositive, nnegative = len(positive), len(negative)
    return float((ranks[:npositive].sum() - npositive * (npositive + 1) / 2) / (npositive * nnegative))


def roc(positive, negative):
    thresholds = np.r_[np.inf, np.unique(np.r_[positive, negative])[::-1], -np.inf]
    tpr = np.array([np.mean(positive >= value) for value in thresholds])
    fpr = np.array([np.mean(negative >= value) for value in thresholds])
    return fpr, tpr


def trapezoid(y, x):
    return float(np.sum((y[1:] + y[:-1]) * np.diff(x) / 2))


def checks():
    cases = [([2, 3], [0, 1], 1.), ([0, 1], [2, 3], 0.), ([1, 1], [1, 1], .5),
             ([1, 2], [0, 1], .875), ([0, 2], [1, 3], .25)]
    for positive, negative, expected in cases:
        assert auc_pairwise(positive, negative) == expected
        assert auc_rank(positive, negative) == expected
    rng = np.random.default_rng(103)
    for _ in range(30):
        positive, negative = rng.integers(0, 8, 13), rng.integers(0, 8, 17)
        pairwise = auc_pairwise(positive, negative)
        assert abs(pairwise - auc_rank(positive, negative)) < 1e-12
        x, y = roc(positive, negative)
        assert abs(pairwise - trapezoid(y, x)) < 1e-12
    assert not bool(1. > 1.)
    return {"status": "passed", "known_auc_cases": len(cases), "independent_random_tie_cases": 30,
            "checks": ["pairwise vs midrank AUROC", "ROC trapezoid area", "strict threshold ties negative"]}


def save_rows(path, rows):
    path.with_suffix(".json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value) if isinstance(value, (dict, list)) else value for key, value in row.items()})


def interval(values):
    return np.quantile(values, [.025, .975], method="linear").tolist()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    policy_path = HERE / "policy.json"
    policy = json.loads(policy_path.read_text())
    source = ROOT / policy["input_path"]
    assert sha256(source) == policy["input_sha256"], "Input differs from frozen policy"
    # Archive policy/input before doing any threshold or test calculations.
    (output / "policy_snapshot.json").write_bytes(policy_path.read_bytes())
    (output / "input_metrics_snapshot.json").write_bytes(source.read_bytes())
    (output / "source_snapshot.py").write_bytes(Path(__file__).read_bytes())
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": policy["study_status"],
        "input_sha256": sha256(source), "policy_sha256": sha256(policy_path), "script_sha256": sha256(Path(__file__)),
        "checks": checks(), "interpretation": "Previously inspected synthetic cases; no unseen or real-world detection claim"}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    rows = json.loads(source.read_text())
    groups = policy["positive_groups"] + policy["negative_groups"]
    metrics = list(policy["metrics"])
    cubes = {}
    for split, expected_count in (("development", 8), ("heldout", 16)):
        poses = sorted({r["pose_index"] for r in rows if r["split"] == split})
        assert len(poses) == expected_count
        cube = np.empty((len(poses), len(groups), len(metrics)))
        for i, pose in enumerate(poses):
            for j, group in enumerate(groups):
                selected = [r for r in rows if r["split"] == split and r["pose_index"] == pose and r["group"] == group]
                assert len(selected) == 1
                assert selected[0]["measurement_status"] == "available"
                for k, name in enumerate(metrics):
                    spec = policy["metrics"][name]
                    value = float(selected[0][spec["source"]])
                    cube[i, j, k] = abs(value) if spec["transform"] == "absolute" else value
        assert np.isfinite(cube).all()
        cubes[split] = cube
    positive_indices = np.arange(len(policy["positive_groups"]))
    all_negative_indices = np.array([groups.index(g) for g in policy["negative_groups"]])
    visible_negative_indices = np.array([groups.index(g) for g in policy["visible_negative_groups"]])
    negative_sets = {"all_nuisance_negatives": all_negative_indices, "visible_negatives_only": visible_negative_indices}
    rng = np.random.default_rng(policy["bootstrap"]["seed"])
    bootstrap_indices = rng.integers(0, 16, (policy["bootstrap"]["replicates"], 16))
    summaries, condition_rows, points = [], [], []
    frozen_thresholds = {}
    for mode, negative_indices in negative_sets.items():
        frozen_thresholds[mode] = {}
        for metric_index, metric in enumerate(metrics):
            threshold = float(np.quantile(cubes["development"][:, negative_indices, metric_index].ravel(), .95, method="linear"))
            frozen_thresholds[mode][metric] = threshold
    (output / "development_thresholds.json").write_text(json.dumps(frozen_thresholds, indent=2), encoding="utf-8")
    heldout = cubes["heldout"]
    for mode, negative_indices in negative_sets.items():
        for metric_index, metric in enumerate(metrics):
            threshold = frozen_thresholds[mode][metric]
            positive = heldout[:, positive_indices, metric_index].ravel()
            negative = heldout[:, negative_indices, metric_index].ravel()
            auc = auc_pairwise(positive, negative)
            assert abs(auc - auc_rank(positive, negative)) < 1e-12
            fpr, tpr = roc(positive, negative)
            assert abs(auc - trapezoid(tpr, fpr)) < 1e-12
            for x, y in zip(fpr, tpr):
                points.append({"policy": mode, "metric": metric, "fpr": float(x), "tpr": float(y)})
            bootstrap = []
            for indices in bootstrap_indices:
                sampled = heldout[indices]
                p, n = sampled[:, positive_indices, metric_index].ravel(), sampled[:, negative_indices, metric_index].ravel()
                bootstrap.append((auc_pairwise(p, n), np.mean(p > threshold), np.mean(n > threshold)))
            bootstrap = np.asarray(bootstrap)
            summary = {"policy": mode, "metric": metric, "threshold": threshold,
                "development_negative_count": int(cubes["development"][:, negative_indices, metric_index].size),
                "heldout_positive_count": len(positive), "heldout_negative_count": len(negative), "heldout_pose_count": 16,
                "auroc": auc, "tpr": float(np.mean(positive > threshold)), "fpr": float(np.mean(negative > threshold)),
                "auroc_pose_bootstrap_95pct": interval(bootstrap[:, 0]), "tpr_pose_bootstrap_95pct": interval(bootstrap[:, 1]),
                "fpr_pose_bootstrap_95pct": interval(bootstrap[:, 2]),
                "unchanged_all_nuisance_threshold_visible_fpr": float(np.mean(heldout[:, visible_negative_indices, metric_index] > frozen_thresholds['all_nuisance_negatives'][metric]))}
            summaries.append(summary)
            for group_index in list(positive_indices) + list(negative_indices):
                scores = heldout[:, group_index, metric_index]
                condition_rows.append({"policy": mode, "metric": metric, "group": groups[group_index],
                    "true_deformation": bool(group_index in positive_indices), "threshold": threshold,
                    "count": len(scores), "flag_count": int(np.sum(scores > threshold)),
                    "flag_rate": float(np.mean(scores > threshold)),
                    "score_median": float(np.median(scores)), "score_min": float(scores.min()), "score_max": float(scores.max()),
                    "auroc_vs_policy_negatives": auc_pairwise(scores, negative) if group_index in positive_indices else None})
    save_rows(output / "summary", summaries)
    save_rows(output / "per_condition", condition_rows)
    save_rows(output / "roc_points", points)
    colors = ["#377eb8", "#e68429", "#4b9a62", "#9b64ad"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), constrained_layout=True)
    for ax, mode in zip(axes, negative_sets):
        for metric, color in zip(metrics, colors):
            curve = [p for p in points if p["policy"] == mode and p["metric"] == metric]
            summary = next(r for r in summaries if r["policy"] == mode and r["metric"] == metric)
            ax.plot([p["fpr"] for p in curve], [p["tpr"] for p in curve], color=color,
                label=f"{policy['metrics'][metric]['label']} (AUC {summary['auroc']:.3f})")
            ax.scatter([summary["fpr"]], [summary["tpr"]], marker="o", color=color, s=28, zorder=5)
        ax.plot([0, 1], [0, 1], "--", color=".65", linewidth=1)
        ax.set(xlabel="False-positive rate on specified nuisance conditions", ylabel="True-positive rate on known geometric distortions",
            title="All five nuisance conditions" if mode == "all_nuisance_negatives" else "Visible only: rigid / color / blur",
            xlim=(-.025, 1.025), ylim=(-.025, 1.025))
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(alpha=.15)
    fig.suptitle("Retrospective synthetic comparison: 16 shared poses, previously inspected cases\nDots use fixed development-negative 95th percentile; no deployment threshold", fontsize=11)
    fig.savefig(output / "roc_comparison.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), constrained_layout=True)
    for ax, mode in zip(axes, negative_sets):
        mode_rows = [r for r in condition_rows if r["policy"] == mode]
        group_order = policy["positive_groups"] + (policy["negative_groups"] if mode == "all_nuisance_negatives" else policy["visible_negative_groups"])
        values = np.array([[next(r["flag_rate"] for r in mode_rows if r["group"] == group and r["metric"] == metric) for group in group_order] for metric in metrics])
        im = ax.imshow(values, vmin=0, vmax=1, cmap="Blues", aspect="auto")
        ax.set_yticks(range(len(metrics)), [policy["metrics"][m]["label"] for m in metrics])
        ax.set_xticks(range(len(group_order)), [g.replace("deform_", "D: ").replace("occlusion_", "O: ").replace("rigid_", "N: ").replace("_", " ") for g in group_order], rotation=20, ha="right")
        for row in range(len(metrics)):
            for col in range(len(group_order)):
                count = int(round(values[row, col] * 16))
                ax.text(col, row, f"{count}/16", ha="center", va="center", color="white" if values[row, col] > .6 else "black")
        ax.axvline(2.5, color="black", linewidth=1.3)
        ax.set_title("Thresholds from development: " + mode.replace("_", " "))
    fig.suptitle("Retrospective flag counts: deformation positives left; nuisance negatives right\nSame 16 poses across conditions; occlusion is a negative for geometry change", fontsize=11)
    fig.colorbar(im, ax=axes, fraction=.025, label="Fraction above frozen threshold")
    fig.savefig(output / "condition_tradeoffs.png", dpi=170)
    plt.close(fig)
    manifest.update({"finished_utc": datetime.now(timezone.utc).isoformat(), "rows": len(rows), "source_unchanged": sha256(source) == policy["input_sha256"],
        "policy_unchanged": sha256(policy_path) == manifest["policy_sha256"], "script_unchanged": sha256(Path(__file__)) == manifest["script_sha256"]})
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
    for row in summaries:
        print({key: row[key] for key in ("policy", "metric", "threshold", "auroc", "tpr", "fpr")})


if __name__ == "__main__":
    main()
