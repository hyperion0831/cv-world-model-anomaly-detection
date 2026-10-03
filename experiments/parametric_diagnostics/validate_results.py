"""Validate saved parameter diagnostics without rerendering or refitting."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).parent / "results"
DIMENSIONS = ("width", "height", "bar_height", "stem_width")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    manifest, summary, rows = [read(OUTPUT / name) for name in ("manifest.json", "summary.json", "measurements.json")]
    data = np.load(OUTPUT / "cases.npz")
    assert manifest["fresh_seed"] == summary["fresh_seed"] == 2026092206
    assert len(rows) == manifest["case_count"] == summary["case_count"] == 64
    assert len({row["pose_index"] for row in rows}) == 8
    assert [row["id"] for row in rows] == [case["id"] for case in manifest["cases"]] == list(data["ids"])
    assert datetime.fromisoformat(manifest["created_utc_before_rendering_or_fitting"]) < datetime.fromisoformat(summary["created_utc"])
    for name, expected in manifest["source_sha256"].items():
        assert digest(OUTPUT / "source_snapshot" / Path(name).name) == expected
        assert digest(ROOT / name) == expected
    assert digest(ROOT / manifest["development_only_noise"]["path"]) == manifest["development_only_noise"]["sha256"]
    old = read(ROOT / "experiments/native_shape_benchmark/results_verified/manifest.json")
    old_poses = {(case["cx"], case["cy"], case["angle_deg"]) for case in old["cases"]}
    assert not ({(case["cx"], case["cy"], case["angle_deg"]) for case in manifest["cases"]} & old_poses)
    baseline = {row["pose_index"]: row for row in rows if row["group"] == "rigid_pose"}
    for index, row in enumerate(rows):
        assert row["is_known_geometric_change"] == row["group"].startswith("deform_")
        observed = data["observed"][index]
        for mode in ("fixed", "flexible"):
            mask = data[mode][index]
            error = 1 - (mask & observed).sum() / (mask | observed).sum()
            assert abs(error - row[mode + "_shape_error"]) < 1e-12
        difference = np.array([row["estimated_" + name] - manifest["reference_dimensions"][name] for name in DIMENSIONS])
        paired = np.array([row["estimated_" + name] - baseline[row["pose_index"]]["estimated_" + name] for name in DIMENSIONS])
        assert abs(np.linalg.norm(difference) / 33. - row["dimension_l2_over_33"]) < 1e-12
        assert abs(np.linalg.norm(paired) / 33. - row["paired_dimension_l2_over_33"]) < 1e-12
        gap = row["fixed_shape_error"] - row["flexible_shape_error"]
        assert abs(gap - row["raw_fixed_minus_flexible_gap"]) < 1e-12
        assert row["rigid_model_gain"] == max(0, gap)
        assert row["flexible_fit_worse"] == (gap < -1e-12)
        for position, name in enumerate(DIMENSIONS):
            assert abs(row[name + "_signed_deviation_px"] - difference[position]) < 1e-12
            assert abs(row[name + "_absolute_deviation_over_33"] - abs(difference[position]) / 33.) < 1e-12
            assert abs(row[name + "_paired_signed_deviation_px"] - paired[position]) < 1e-12
        png = cv2.imdecode(np.fromfile(OUTPUT / "raw_images" / (row["id"] + ".png"), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(cv2.cvtColor(png, cv2.COLOR_BGR2RGB), data["rgb"][index])
    is_positive = np.array([row["is_known_geometric_change"] for row in rows])
    n_positive, n_negative = int(is_positive.sum()), int((~is_positive).sum())
    assert (n_positive, n_negative) == (24, 40)
    auc_checks = {}
    for key, expected in summary["descriptive_synthetic_auc"].items():
        ranks = rankdata([row[key] for row in rows], method="average")
        auc = float((ranks[is_positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))
        assert abs(auc - expected) < 1e-12
        auc_checks[key] = auc
    for group in summary["groups"]:
        selected = [row for row in rows if row["group"] == group["group"]]
        assert len(selected) == group["count"] == 8
        for key, value in group.items():
            if isinstance(value, dict):
                values = [row[key] for row in selected]
                assert abs(np.median(values) - value["median"]) < 1e-12
                assert min(values) == value["min"] and max(values) == value["max"]
    dev = read(OUTPUT / "development_nuisance_reference.json")
    assert len(dev) == 20 and all(not row["group"].startswith("deform_") for row in dev)
    image = cv2.imdecode(np.fromfile(OUTPUT / "parameter_diagnostics.png", np.uint8), cv2.IMREAD_COLOR)
    assert image is not None
    result = {"passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
              "fresh_cases": 64, "pose_groups": 8, "rgb_roundtrips": 64,
              "fixed_and_flexible_mask_scores_recomputed": 128,
              "derived_parameters_and_clamped_gain_recomputed": True,
              "auroc_independently_checked_by_average_ranks": auc_checks,
              "manifest_precedes_results_and_cases_match": True, "no_pose_reused_from_original_192": True,
              "source_and_development_hashes_match": True, "development_nuisance_images_only": len(dev),
              "chart_shape": list(image.shape), "validation_scope": "Artifact and arithmetic consistency; no world-model accuracy or domain-generalization claim."}
    (OUTPUT / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
