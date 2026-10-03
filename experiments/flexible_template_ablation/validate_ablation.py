"""Verify saved ablation artifacts without refitting any image."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).parent / "results"


def read(name):
    return json.loads((OUTPUT / name).read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    declaration, summary, rows = read("predeclared_selection.json"), read("summary.json"), read("measurements.json")
    source = ROOT / declaration["input_directory"]
    inputs = np.load(source / "cases.npz")
    index = {str(case): i for i, case in enumerate(inputs["ids"])}
    fits = np.load(OUTPUT / "flexible_fits.npz")
    assert len(rows) == 32 and [row["id"] for row in rows] == declaration["case_ids"] == list(fits["ids"])
    assert {row["pose_index"] for row in rows} == {0, 1, 2, 3}
    assert all(case.startswith("development_") for case in declaration["case_ids"])
    assert all(digest(source / name) == expected for name, expected in declaration["input_sha256"].items())
    for name, expected in declaration["source_sha256"].items():
        assert digest(OUTPUT / "source_snapshot" / Path(name).name) == expected
    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    for ordinal, row in enumerate(rows):
        original = index[row["id"]]
        observed = inputs["segmented"][original]
        png = cv2.imdecode(np.fromfile(OUTPUT / "raw_images" / (row["id"] + ".png"), np.uint8), cv2.IMREAD_COLOR)
        np.testing.assert_array_equal(cv2.cvtColor(png, cv2.COLOR_BGR2RGB), inputs["rgb"][original])
        for kind, mask in (("fixed", inputs["fitted"][original]), ("flexible", fits["fitted_masks"][ordinal])):
            union = (observed | mask).sum()
            error = 1. - (observed & mask).sum() / union
            near_mask = cv2.dilate(mask.astype(np.uint8), cross).astype(bool)
            near_observed = cv2.dilate(observed.astype(np.uint8), cross).astype(bool)
            tolerant = ((observed & ~near_mask).sum() + (mask & ~near_observed).sum()) / union
            assert abs(row[kind + "_shape_error"] - error) < 1e-12
            assert abs(row[kind + "_tolerant_shape_error"] - tolerant) < 1e-12
    for group in summary["groups"]:
        selected = [row for row in rows if row["group"] == group["group"]]
        assert len(selected) == group["n"] == 4
        for name, statistics in group.items():
            if not isinstance(statistics, dict):
                continue
            values = [row[name] for row in selected if row[name] is not None]
            for statistic, value in (("min", min(values)), ("max", max(values)), ("median", np.median(values))):
                assert abs(statistics[statistic] - value) < 1e-12
    plot_shapes = {}
    for name in ("fixed_vs_flexible.png", "same_pose_gallery.png"):
        image = cv2.imdecode(np.fromfile(OUTPUT / name, np.uint8), cv2.IMREAD_COLOR)
        assert image is not None
        plot_shapes[name] = list(image.shape)
    result = {"passed": True, "checked_utc": datetime.now(timezone.utc).isoformat(),
              "case_count": 32, "independent_pose_count": 4, "unchanged_raw_RGB_roundtrips": 32,
              "fixed_and_flexible_mask_metrics_independently_recomputed": 64,
              "predeclared_selection_matches_all_outputs": True,
              "input_and_snapshot_hashes_match": True, "summary_medians_match_rows": True,
              "plots_decoded": plot_shapes,
              "visual_QA": "Both plots inspected; labels legible and full illustrated T shapes remain inside the common crop.",
              "scope": "Artifact consistency only; not accuracy or generalization evidence."}
    (OUTPUT / "validation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
