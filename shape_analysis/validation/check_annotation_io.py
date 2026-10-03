"""Synthetic in-memory validation only: these fixtures are not human labels."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shape_analysis.annotation_io import (AnnotationValidationError, SCHEMA,
                                          summarize_annotations, validate_manifest, write_summary)


def fixture():
    sources = [{"source_id": name, "sha256": digit * 64, "frame_count": 10,
                "metadata": {"episode": episode}, "source_type": "synthetic_validation_fixture"}
               for name, digit, episode in (("source_a", "a", "episode_0"),
                                             ("source_b", "b", "episode_1"))]
    cases = [{"case_id": f"{source['source_id']}:{frame}", "source_id": source["source_id"],
              "source_sha256": source["sha256"], "frame": frame}
             for source in sources for frame in (0, 1)]
    return {"schema": SCHEMA, "created_utc": "2026-09-22T05:00:00Z",
            "sources": sources, "cases": cases,
            "selection_policy": "Synthetic in-memory validation fixture; not human labels."}


def annotation(manifest, index=0, shape="stable_visible", visibility="clear", segmentation="good",
               timestamp="2026-09-22T05:10:00Z", notes=""):
    case = manifest["cases"][index]
    return {"case_id": case["case_id"], "source_sha256": case["source_sha256"], "frame": case["frame"],
            "shape": shape, "visibility": visibility, "segmentation": segmentation,
            "updated_utc": timestamp, "notes": notes}


def export(manifest, reviewer="fixture_reviewer_a", annotations=None):
    return {"schema": SCHEMA, "reviewer": reviewer,
            "manifest_created_utc": manifest["created_utc"], "exported_utc": "2026-09-22T05:30:00Z",
            "annotations": annotations if annotations is not None else [annotation(manifest)]}


class AnnotationIOChecks(unittest.TestCase):
    def setUp(self):
        self.manifest = fixture()

    def test_cross_source_hash_rejected(self):
        data = export(self.manifest)
        data["annotations"][0]["source_sha256"] = "b" * 64
        with self.assertRaisesRegex(AnnotationValidationError, "source_sha256 mismatch"):
            summarize_annotations(self.manifest, [data])

    def test_frame_type_and_frame_mismatch_rejected(self):
        for frame in (1, False, 0.0, "0"):
            with self.subTest(frame=frame):
                data = export(self.manifest)
                data["annotations"][0]["frame"] = frame
                with self.assertRaisesRegex(AnnotationValidationError, "frame mismatch"):
                    summarize_annotations(self.manifest, [data])

    def test_invalid_schema_and_enum_rejected(self):
        data = export(self.manifest)
        data["schema"] = "wrong-schema"
        with self.assertRaisesRegex(AnnotationValidationError, "schema must"):
            summarize_annotations(self.manifest, [data])
        for axis, value in (("shape", "normal"), ("visibility", None), ("segmentation", 0)):
            with self.subTest(axis=axis):
                data = export(self.manifest)
                data["annotations"][0][axis] = value
                with self.assertRaisesRegex(AnnotationValidationError, "invalid " + axis):
                    summarize_annotations(self.manifest, [data])

    def test_blank_reviewer_requires_override_without_renaming_others(self):
        blank = export(self.manifest, reviewer=" ")
        named = export(self.manifest, reviewer="named_fixture")
        with self.assertRaisesRegex(AnnotationValidationError, "requires --reviewer"):
            summarize_annotations(self.manifest, [blank])
        summary = summarize_annotations(self.manifest, [blank, named], "filled_fixture")
        self.assertEqual([row["reviewer"] for row in summary["reviewers"]], ["filled_fixture", "named_fixture"])
        self.assertEqual(summary["audit"]["blank_reviewer_exports_filled"], 1)

    def test_stale_export_dedup_uses_annotation_time_and_is_order_independent(self):
        old = export(self.manifest, annotations=[annotation(self.manifest, timestamp="2026-09-22T05:01:00Z")])
        new = export(self.manifest, annotations=[annotation(self.manifest, shape="uncertain", timestamp="2026-09-22T05:20:00Z")])
        # An old annotation re-exported later must still lose to a newer annotation.
        old["exported_utc"] = "2026-09-22T06:00:00Z"
        forward = summarize_annotations(self.manifest, [old, new])
        reverse = summarize_annotations(self.manifest, [new, old])
        self.assertEqual(forward, reverse)
        self.assertEqual(forward["annotations"][0]["shape"], "uncertain")
        self.assertEqual(forward["audit"]["discarded_older_rows"], 1)
        self.assertEqual(forward["audit"]["input_rows"], 2)
        self.assertEqual(forward["audit"]["retained_rows"], 1)

    def test_identical_equal_timestamp_dedup(self):
        data = export(self.manifest)
        summary = summarize_annotations(self.manifest, [data, deepcopy(data)])
        self.assertEqual(summary["audit"]["discarded_equal_identical_rows"], 1)
        self.assertEqual(summary["audit"]["retained_rows"], 1)

    def test_conflicting_equal_timestamp_rejected_even_if_superseded(self):
        stable = export(self.manifest)
        conflict = deepcopy(stable)
        conflict["annotations"][0]["shape"] = "suspected_deformation"
        newest = export(self.manifest, annotations=[annotation(self.manifest, timestamp="2026-09-22T05:25:00Z")])
        with self.assertRaisesRegex(AnnotationValidationError, "Conflicting equal-timestamp"):
            summarize_annotations(self.manifest, [stable, conflict, newest])

    def test_equal_timestamp_notes_conflict_rejected(self):
        data = export(self.manifest)
        conflict = deepcopy(data)
        conflict["annotations"][0]["notes"] = "Different observation"
        with self.assertRaisesRegex(AnnotationValidationError, "Conflicting equal-timestamp"):
            summarize_annotations(self.manifest, [data, conflict])

    def test_timestamp_offsets_compare_as_same_instant(self):
        first = export(self.manifest)
        second = deepcopy(first)
        second["annotations"][0]["updated_utc"] = "2026-09-22T01:10:00-04:00"
        summary = summarize_annotations(self.manifest, [first, second])
        self.assertEqual(summary["audit"]["discarded_equal_identical_rows"], 1)

    def test_bad_or_naive_timestamps_and_other_manifest_rejected(self):
        for timestamp in ("bad", "2026-09-22T05:10:00", None):
            with self.subTest(timestamp=timestamp):
                data = export(self.manifest)
                data["annotations"][0]["updated_utc"] = timestamp
                with self.assertRaises(AnnotationValidationError):
                    summarize_annotations(self.manifest, [data])
        data = export(self.manifest)
        data["manifest_created_utc"] = "2026-09-21T05:00:00Z"
        with self.assertRaisesRegex(AnnotationValidationError, "different manifest"):
            summarize_annotations(self.manifest, [data])

    def test_missing_and_incomplete_are_separate(self):
        incomplete = annotation(self.manifest, 1, shape="", segmentation="")
        notes_only = annotation(self.manifest, 2, shape="", visibility="", segmentation="", notes="need another look")
        summary = summarize_annotations(self.manifest, [export(self.manifest, annotations=[annotation(self.manifest), incomplete, notes_only])])
        counts = summary["reviewers"][0]
        self.assertEqual((counts["complete_count"], counts["incomplete_count"], counts["missing_count"]), (1, 2, 1))
        self.assertEqual(counts["axes"]["shape"][""], 2)
        self.assertEqual(summary["annotations"][0]["episode"], "episode_0")

    def test_empty_export_has_coverage_but_no_performance(self):
        summary = summarize_annotations(self.manifest, [export(self.manifest, annotations=[]), export(self.manifest, "fixture_reviewer_b", [])])
        self.assertEqual(summary["audit"]["retained_rows"], 0)
        self.assertEqual(summary["reviewers"][0]["missing_count"], 4)
        self.assertEqual(summary["agreement"][0]["common_complete_count"], 0)
        self.assertIsNone(summary["agreement"][0]["axes"]["shape"]["raw_agreement_percent"])
        self.assertNotIn("accuracy", summary)

    def test_two_rater_disagreement_uses_only_common_complete_cases(self):
        a = [annotation(self.manifest, 0), annotation(self.manifest, 1, shape="suspected_deformation"),
             annotation(self.manifest, 2, shape="", visibility="", segmentation="")]
        b = [annotation(self.manifest, 0), annotation(self.manifest, 1), annotation(self.manifest, 2)]
        summary = summarize_annotations(self.manifest, [export(self.manifest, "a_fixture", a), export(self.manifest, "b_fixture", b)])
        pair = summary["agreement"][0]
        self.assertEqual(pair["common_complete_count"], 2)
        self.assertEqual(pair["axes"]["shape"]["raw_agreement_percent"], 50.0)
        self.assertEqual(pair["axes"]["shape"]["cohen_kappa"], 0.0)
        self.assertEqual(pair["joint_all_axes_agreement_percent"], 50.0)
        self.assertEqual(pair["axes"]["visibility"]["raw_agreement_percent"], 100.0)
        self.assertIsNone(pair["axes"]["visibility"]["cohen_kappa"])
        self.assertEqual(pair["axes"]["visibility"]["kappa_status"], "undefined_single_category_marginals")

    def test_quality_gate_keeps_uncertain_out_of_binary_pool(self):
        rows = [annotation(self.manifest, 0, shape="uncertain"),
                annotation(self.manifest, 1, visibility="partial_occlusion"),
                annotation(self.manifest, 2, segmentation="failed"),
                annotation(self.manifest, 3, shape="suspected_deformation", segmentation="minor_error")]
        summary = summarize_annotations(self.manifest, [export(self.manifest, annotations=rows)])
        counts = summary["reviewers"][0]
        self.assertEqual(counts["quality_eligible_count"], 2)
        self.assertEqual(counts["binary_shape_eligible_count"], 1)

    def test_manifest_internal_source_integrity_and_uniqueness(self):
        wrong = deepcopy(self.manifest)
        wrong["cases"][0]["source_sha256"] = "b" * 64
        with self.assertRaisesRegex(AnnotationValidationError, "source sha256 mismatch"):
            validate_manifest(wrong)
        duplicate = deepcopy(self.manifest)
        duplicate["cases"].append(deepcopy(duplicate["cases"][0]))
        with self.assertRaisesRegex(AnnotationValidationError, "duplicate case_id"):
            validate_manifest(duplicate)

    def test_output_is_new_only_and_empty_summary_csv_is_readable(self):
        summary = summarize_annotations(self.manifest, [export(self.manifest, annotations=[])])
        # Only an empty summary is written in this temporary directory, never a review export.
        with tempfile.TemporaryDirectory(prefix="pusht_annotation_io_validation_") as temporary:
            output = Path(temporary) / "new_summary"
            json_path, csv_path = write_summary(summary, output)
            before = {path.name: path.read_bytes() for path in output.iterdir()}
            self.assertEqual(json.loads(json_path.read_text(encoding="utf-8"))["annotations"], [])
            with csv_path.open(encoding="utf-8-sig", newline="") as handle:
                reader = csv.DictReader(handle)
                self.assertIn("source_sha256", reader.fieldnames)
                self.assertEqual(list(reader), [])
            with self.assertRaises(FileExistsError):
                write_summary(summary, output)
            self.assertEqual(before, {path.name: path.read_bytes() for path in output.iterdir()})


def main():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AnnotationIOChecks)
    names = [test.id().rsplit(".", 1)[-1] for test in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    payload = {"schema": "pusht-annotation-io-validation-v1", "passed": result.wasSuccessful(),
               "test_count": result.testsRun, "checks": names,
               "failures": [{"test": str(test), "traceback": trace} for test, trace in result.failures],
               "errors": [{"test": str(test), "traceback": trace} for test, trace in result.errors],
               "fixture_policy": "Synthetic annotation fixtures remain in memory. One empty summary is round-tripped in an automatically removed temporary directory. No human annotations or review exports were created.",
               "scope": "Strict import, provenance identity, deterministic recency merge, coverage and agreement mathematics; not a classifier evaluation."}
    output = Path(__file__).with_name("annotation_io_validation.json")
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(output)
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
