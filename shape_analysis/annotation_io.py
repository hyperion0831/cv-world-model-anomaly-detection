"""Validate and combine genuine exports from the offline PushT review page.

Usage: python -m shape_analysis.annotation_io --manifest manifest.json
    --labels reviewer_a.json reviewer_b.json --output NEW_DIRECTORY

The output describes annotation coverage and agreement, never detector accuracy.
Only the Python standard library is required. ``--reviewer`` fills blank names;
it does not rename already identified reviewers.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
from typing import Any

SCHEMA = "pusht-human-review-v1"
AXES = {
    "shape": ("stable_visible", "suspected_deformation", "uncertain"),
    "visibility": ("clear", "partial_occlusion", "mostly_occluded", "absent_or_unclear"),
    "segmentation": ("good", "minor_error", "failed", "cannot_judge"),
}
SHA256 = re.compile(r"^[0-9a-f]{64}$")


class AnnotationValidationError(ValueError):
    """An input cannot be safely matched to this queue or merged unambiguously."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise AnnotationValidationError(message)


def _timestamp(value: Any, context: str) -> datetime:
    _require(isinstance(value, str), f"{context}: expected a timezone-aware ISO timestamp")
    try:
        stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise AnnotationValidationError(f"{context}: invalid ISO timestamp") from error
    _require(stamp.tzinfo is not None and stamp.utcoffset() is not None,
             f"{context}: timestamp must include a timezone")
    return stamp.astimezone(timezone.utc)


def _stamp_text(stamp: datetime) -> str:
    return stamp.isoformat(timespec="microseconds").replace("+00:00", "Z")


def _content_hash(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def validate_manifest(manifest: dict) -> tuple[dict, dict]:
    """Return case and source indexes after checking identity/range consistency."""
    _require(isinstance(manifest, dict), "manifest: expected an object")
    _require(manifest.get("schema") == SCHEMA, f"manifest: schema must be {SCHEMA}")
    _timestamp(manifest.get("created_utc"), "manifest.created_utc")
    _require(isinstance(manifest.get("sources"), list), "manifest.sources: expected a list")
    _require(isinstance(manifest.get("cases"), list), "manifest.cases: expected a list")
    sources, cases = {}, {}
    for index, source in enumerate(manifest["sources"]):
        context = f"manifest.sources[{index}]"
        _require(isinstance(source, dict), f"{context}: expected an object")
        source_id = source.get("source_id")
        _require(isinstance(source_id, str) and bool(source_id), f"{context}: missing source_id")
        _require(source_id not in sources, f"{context}: duplicate source_id {source_id}")
        digest = source.get("sha256")
        _require(isinstance(digest, str) and SHA256.fullmatch(digest) is not None,
                 f"{context}: invalid sha256")
        count = source.get("frame_count")
        _require(type(count) is int and count > 0, f"{context}: invalid frame_count")
        _require(isinstance(source.get("metadata", {}), dict), f"{context}: metadata must be an object")
        sources[source_id] = source
    for index, case in enumerate(manifest["cases"]):
        context = f"manifest.cases[{index}]"
        _require(isinstance(case, dict), f"{context}: expected an object")
        case_id = case.get("case_id")
        _require(isinstance(case_id, str) and bool(case_id), f"{context}: missing case_id")
        _require(case_id not in cases, f"{context}: duplicate case_id {case_id}")
        source_id = case.get("source_id")
        _require(isinstance(source_id, str) and source_id in sources, f"{context}: unknown source_id")
        source = sources[source_id]
        _require(case.get("source_sha256") == source["sha256"], f"{context}: source sha256 mismatch")
        frame = case.get("frame")
        _require(type(frame) is int and 0 <= frame < source["frame_count"], f"{context}: invalid frame")
        cases[case_id] = case
    _require(bool(cases), "manifest: no cases")
    return cases, sources


def _agreement(left: list[str], right: list[str], categories: tuple[str, ...]) -> dict:
    count = len(left)
    matches = sum(a == b for a, b in zip(left, right))
    result = {"n": count, "agree": matches, "raw_agreement_percent": None,
              "cohen_kappa": None, "kappa_status": "no_common_complete_cases"}
    if not count:
        return result
    observed = matches / count
    left_counts, right_counts = Counter(left), Counter(right)
    expected = sum(left_counts[c] * right_counts[c] for c in categories) / (count * count)
    result["raw_agreement_percent"] = 100.0 * observed
    if expected == 1.0:
        result["kappa_status"] = "undefined_single_category_marginals"
    else:
        result["cohen_kappa"] = (observed - expected) / (1.0 - expected)
        result["kappa_status"] = "computed"
    return result


def summarize_annotations(manifest: dict, exports: list[dict],
                          reviewer_override: str | None = None) -> dict:
    """Strictly validate all inputs, keep each reviewer's latest row, summarize.

    Missing label fields mean blank/incomplete; invalid values, identity or
    timestamp mismatches reject the entire import. Conflicting rows with equal
    timestamps reject even if both have a newer replacement. Timestamp order
    determines recency, never file order or filesystem modification time.
    """
    cases, sources = validate_manifest(manifest)
    _require(isinstance(exports, list) and bool(exports), "exports: expected at least one export")
    if reviewer_override is not None:
        _require(isinstance(reviewer_override, str) and 0 < len(reviewer_override.strip()) <= 80,
                 "reviewer override must contain 1 to 80 characters")
        reviewer_override = reviewer_override.strip()
    manifest_stamp = _timestamp(manifest["created_utc"], "manifest.created_utc")
    grouped = defaultdict(list)
    reviewers = set()
    export_counts = Counter()
    input_counts = Counter()
    blank_filled = 0
    provenance = []
    for export_index, data in enumerate(exports):
        context = f"exports[{export_index}]"
        _require(isinstance(data, dict), f"{context}: expected an object")
        _require(data.get("schema") == SCHEMA, f"{context}: schema must be {SCHEMA}")
        _require(_timestamp(data.get("manifest_created_utc"), f"{context}.manifest_created_utc") == manifest_stamp,
                 f"{context}: export belongs to a different manifest creation time")
        exported_stamp = _timestamp(data.get("exported_utc"), f"{context}.exported_utc")
        reviewer = data.get("reviewer", "")
        _require(isinstance(reviewer, str), f"{context}.reviewer: expected a string")
        reviewer = reviewer.strip()
        if not reviewer and reviewer_override is not None:
            reviewer = reviewer_override
            blank_filled += 1
        _require(0 < len(reviewer) <= 80,
                 f"{context}: reviewer is blank or too long; a blank name requires --reviewer")
        _require(isinstance(data.get("annotations"), list), f"{context}.annotations: expected a list")
        reviewers.add(reviewer)
        export_counts[reviewer] += 1
        export_hash = _content_hash(data)
        provenance.append({"canonical_json_sha256": export_hash, "reviewer": reviewer,
                           "exported_utc": _stamp_text(exported_stamp),
                           "annotation_count": len(data["annotations"])})
        for row_index, annotation in enumerate(data["annotations"]):
            row_context = f"{context}.annotations[{row_index}]"
            _require(isinstance(annotation, dict), f"{row_context}: expected an object")
            case_id = annotation.get("case_id")
            _require(isinstance(case_id, str) and case_id in cases, f"{row_context}: unknown case_id")
            case = cases[case_id]
            _require(annotation.get("source_sha256") == case["source_sha256"],
                     f"{row_context}: source_sha256 mismatch for {case_id}")
            _require(type(annotation.get("frame")) is int and annotation["frame"] == case["frame"],
                     f"{row_context}: frame mismatch for {case_id}")
            values = {}
            for axis, allowed in AXES.items():
                value = annotation.get(axis, "")
                _require(isinstance(value, str) and value in ("", *allowed),
                         f"{row_context}: invalid {axis} value {value!r}")
                values[axis] = value
            notes = annotation.get("notes", "")
            _require(isinstance(notes, str) and len(notes) <= 1000,
                     f"{row_context}: notes must be a string of at most 1000 characters")
            stamp = _timestamp(annotation.get("updated_utc"), f"{row_context}.updated_utc")
            row = {"reviewer": reviewer, "case_id": case_id,
                   "source_id": case["source_id"], "source_sha256": case["source_sha256"],
                   "frame": case["frame"], **values, "notes": notes,
                   "updated_utc": _stamp_text(stamp)}
            grouped[(reviewer, case_id)].append((stamp, row, export_hash))
            input_counts[reviewer] += 1

    retained = []
    dedup_audit = []
    older_counts, equal_counts = Counter(), Counter()
    for (reviewer, case_id), candidates in sorted(grouped.items()):
        by_stamp = defaultdict(list)
        for stamp, row, export_hash in candidates:
            by_stamp[stamp].append((row, export_hash))
        for stamp, same_time in by_stamp.items():
            fingerprints = {_content_hash(row) for row, _ in same_time}
            _require(len(fingerprints) == 1,
                     f"Conflicting equal-timestamp annotations: reviewer={reviewer!r}, "
                     f"case_id={case_id}, updated_utc={_stamp_text(stamp)}")
        latest = max(by_stamp)
        latest_rows = by_stamp[latest]
        row = dict(latest_rows[0][0])
        older = sum(len(rows) for stamp, rows in by_stamp.items() if stamp < latest)
        equal = len(latest_rows) - 1
        older_counts[reviewer] += older
        equal_counts[reviewer] += equal
        case = cases[case_id]
        source = sources[case["source_id"]]
        row.update({"episode": source.get("metadata", {}).get("episode"),
                    "source_type": case.get("source_type", source.get("source_type", "")),
                    "complete": all(row[axis] for axis in AXES),
                    "selected_export_canonical_sha256": sorted({digest for _, digest in latest_rows})})
        row["quality_eligible"] = (row["complete"] and row["visibility"] == "clear"
                                   and row["segmentation"] in ("good", "minor_error"))
        row["binary_shape_eligible"] = (row["quality_eligible"]
                                        and row["shape"] in ("stable_visible", "suspected_deformation"))
        retained.append(row)
        if len(candidates) > 1:
            dedup_audit.append({"reviewer": reviewer, "case_id": case_id,
                                "input_rows": len(candidates), "kept_updated_utc": row["updated_utc"],
                                "discarded_older_rows": older, "discarded_equal_identical_rows": equal})

    by_reviewer = {reviewer: {} for reviewer in sorted(reviewers)}
    for row in retained:
        by_reviewer[row["reviewer"]][row["case_id"]] = row
    reviewer_summaries = []
    for reviewer, rows in by_reviewer.items():
        missing = sorted(set(cases) - set(rows))
        incomplete = sorted(case_id for case_id, row in rows.items() if not row["complete"])
        reviewer_summaries.append({
            "reviewer": reviewer, "export_count": export_counts[reviewer],
            "input_rows": input_counts[reviewer], "retained_rows": len(rows),
            "complete_count": sum(row["complete"] for row in rows.values()),
            "missing_count": len(missing), "missing_case_ids": missing,
            "incomplete_count": len(incomplete), "incomplete_case_ids": incomplete,
            "quality_eligible_count": sum(row["quality_eligible"] for row in rows.values()),
            "binary_shape_eligible_count": sum(row["binary_shape_eligible"] for row in rows.values()),
            "discarded_older_rows": older_counts[reviewer],
            "discarded_equal_identical_rows": equal_counts[reviewer],
            "axes": {axis: {value: sum(row[axis] == value for row in rows.values())
                            for value in ("", *allowed)} for axis, allowed in AXES.items()},
        })
    pair_summaries = []
    for left_name, right_name in combinations(by_reviewer, 2):
        left, right = by_reviewer[left_name], by_reviewer[right_name]
        common = sorted(case_id for case_id in left.keys() & right.keys()
                        if left[case_id]["complete"] and right[case_id]["complete"])
        joint = sum(all(left[case_id][axis] == right[case_id][axis] for axis in AXES)
                    for case_id in common)
        pair_summaries.append({
            "reviewers": [left_name, right_name], "common_complete_count": len(common),
            "common_complete_case_ids": common,
            "joint_all_axes_agree": joint,
            "joint_all_axes_agreement_percent": 100.0 * joint / len(common) if common else None,
            "axes": {axis: _agreement([left[c][axis] for c in common],
                                       [right[c][axis] for c in common], allowed)
                     for axis, allowed in AXES.items()},
        })
    return {
        "schema": "pusht-human-review-summary-v1", "annotation_schema": SCHEMA,
        "manifest": {"created_utc": manifest["created_utc"], "case_count": len(cases),
                     "source_count": len(sources), "selection_policy": manifest.get("selection_policy", "")},
        "provenance": {"hash_method": "canonical UTF-8 JSON, sorted keys, compact separators",
                       "manifest_canonical_sha256": _content_hash(manifest),
                       "exports": sorted(provenance, key=lambda item: (item["reviewer"], item["canonical_json_sha256"]))},
        "audit": {"export_count": len(exports), "input_rows": sum(input_counts.values()),
                  "retained_rows": len(retained), "blank_reviewer_exports_filled": blank_filled,
                  "discarded_older_rows": sum(older_counts.values()),
                  "discarded_equal_identical_rows": sum(equal_counts.values()),
                  "deduplicated_cases": dedup_audit},
        "axes": {axis: {value: sum(row[axis] == value for row in retained)
                         for value in ("", *allowed)} for axis, allowed in AXES.items()},
        "reviewers": reviewer_summaries, "agreement": pair_summaries, "annotations": retained,
        "interpretation": {
            "coverage": "Missing means no row from this reviewer; incomplete means at least one blank axis. Notes are optional.",
            "counts": "Axis counts include all retained rows, including incomplete rows; blank strings are counted separately.",
            "agreement": "Pairs use only cases with all three axes complete for both reviewers; uncertainty is a valid category. Agreement is not accuracy.",
            "eligibility": "Potential later binary shape evaluation requires complete labels, clear visibility, good/minor segmentation, and a non-uncertain shape label.",
            "shape_evidence": "Suspected deformation is a visual human judgment, not proof of physical deformation. Stable visible does not certify hidden geometry.",
            "sampling": "Algorithm-selected candidates are not an unbiased test sample. No classifier accuracy is estimated here.",
            "deduplication": "Latest annotation updated_utc wins per reviewer/case. Equal-time disagreement is an error. Clock accuracy remains the reviewer's responsibility.",
        },
    }


def _csv_cell(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    # Preserve originals in JSON; prevent user notes/names becoming spreadsheet formulas.
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def write_summary(summary: dict, output: str | Path) -> tuple[Path, Path]:
    """Write JSON and normalized annotation CSV into an exclusively new directory."""
    output = Path(output)
    serialized = json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    output.mkdir(parents=True, exist_ok=False)
    json_path, csv_path = output / "summary.json", output / "annotations.csv"
    json_path.write_text(serialized, encoding="utf-8")
    columns = ["reviewer", "case_id", "source_id", "source_sha256", "frame", "episode",
               "source_type", *AXES, "notes", "updated_utc", "complete", "quality_eligible",
               "binary_shape_eligible", "selected_export_canonical_sha256"]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows({key: _csv_cell(row.get(key, "")) for key in columns}
                        for row in summary["annotations"])
    return json_path, csv_path


def _read_json(path: Path) -> tuple[dict, dict]:
    data = path.read_bytes()
    value = json.loads(data.decode("utf-8-sig"))
    return value, {"path": str(path.resolve()), "sha256": hashlib.sha256(data).hexdigest(),
                   "canonical_json_sha256": _content_hash(value), "bytes": len(data)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--labels", type=Path, nargs="+", required=True)
    parser.add_argument("--reviewer", help="Fill blank reviewer names only; existing names are preserved.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory; existing directories are rejected.")
    args = parser.parse_args()
    try:
        manifest, manifest_file = _read_json(args.manifest)
        loaded = [_read_json(path) for path in args.labels]
        summary = summarize_annotations(manifest, [value for value, _ in loaded], args.reviewer)
        summary["provenance"]["input_files"] = {"manifest": manifest_file,
                                               "labels": sorted((info for _, info in loaded),
                                                                key=lambda item: (item["sha256"], item["path"]))}
        paths = write_summary(summary, args.output)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Annotation import failed: {error}\n")
    print("\n".join(str(path.resolve()) for path in paths))


if __name__ == "__main__":
    main()
