"""CPU contracts for true frame permutations and source-isolated mask features."""
from pathlib import Path
import json
import tempfile
import unittest

import cv2
import h5py
import numpy as np

from experiments.anomaly_v2.data import (
    FEATURE_NAMES, axis_wrap, build, classify_generated, describe_mask, permutation_for,
    validate_cache, validate_sources, window_features,
)


def t_mask(dx=0):
    mask = np.zeros((128, 128), np.uint8)
    mask[35:43, 42+dx:73+dx] = 1
    mask[43:65, 53+dx:62+dx] = 1
    return mask.astype(bool)


def cache_arrays(n=10):
    masks = np.stack([t_mask(i) for i in range(n)])
    rgb = np.zeros((n, 128, 128, 3), np.uint8)
    for i, mask in enumerate(masks):
        rgb[i, mask] = (100+i, 20, 110)
    return dict(rgb=rgb, masks=masks, valid=np.ones(n, bool),
                residuals=np.zeros(n), gains=np.zeros(n), frame_indices=np.arange(n),
                timestamps=np.arange(n, dtype=float)*0.1, reference_mask=t_mask())


def write_cache(path, values=None):
    np.savez_compressed(path, **(cache_arrays() if values is None else values))


def write_manifest(directory, rows):
    path = directory / "manifest.json"
    path.write_text(json.dumps(dict(sources=rows)), encoding="utf-8")
    return path


def write_collection(directory, source_hdf5="unused.hdf5"):
    directory.mkdir()
    (directory / "status.json").write_text(json.dumps(dict(status="complete")), encoding="utf-8")
    config = dict(source_hdf5=str(source_hdf5), source_end_frame=9, modes=["guided"], seeds=[3])
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    np.save(directory / "reference_mask.npy", t_mask())
    run = directory / "guided_s3"
    run.mkdir()
    values = cache_arrays()
    with h5py.File(run / "trajectory.hdf5", "x") as f:
        f.attrs["complete"] = True
        f.attrs["source_hdf5"] = str(source_hdf5)
        f.attrs["mode"] = "guided"
        f.attrs["seed"] = 3
        f.attrs["source_end_frame"] = 9
        f.attrs["action_alignment"] = "images[i] -- actions[i] --> images[i+1]"
        f.create_dataset("observations/images", data=values["rgb"])
        f.create_dataset("sam/masks", data=values["masks"])
        f.create_dataset("actions", data=np.zeros((9, 4), np.float32))
    scores = [dict(step=i, valid=True, gain=0.0 if i<5 else 0.2,
                   residual=0.0 if i<5 else 0.2) for i in range(10)]
    (run / "frame_scores.json").write_text(json.dumps(scores), encoding="utf-8")
    (run / "status.json").write_text(json.dumps(dict(status="complete")), encoding="utf-8")


def write_quality(root, collection, frames, source_id="a", name="quality.json"):
    row=dict(source_id=source_id,collection=str(collection),
             trajectory=str(collection/"guided_s3/trajectory.hdf5"),mode="guided",seed=3,
             frame_indices=frames,reason="SAM selected a different object",review_type="assistant_visual_quality_review")
    path=root/name
    path.write_text(json.dumps(dict(schema="anomaly-quality-exclusions-v1",
        review_type="assistant_visual_quality_review",purpose="exclude_wrong_target_masks_before_training",
        exclusions=[row])),encoding="utf-8")
    return path


class TestMaskFeatures(unittest.TestCase):
    def test_identical_reference_has_zero_relative_shape(self):
        features, states = window_features(np.stack([t_mask()]*5), t_mask())
        self.assertEqual(features.shape, (5, 18))
        self.assertEqual(states.shape, (5, 3))
        np.testing.assert_array_equal(features, 0)

    def test_translation_changes_motion_but_not_shape(self):
        features, states = window_features(np.stack([t_mask(i) for i in range(5)]), t_mask())
        np.testing.assert_allclose(features[:, 0], np.arange(5)/128)
        np.testing.assert_allclose(features[1:, 4], 1/128)
        np.testing.assert_allclose(features[:, 7:], 0, atol=1e-6)
        self.assertTrue(np.isfinite(features).all())
        np.testing.assert_allclose(np.diff(states[:, 0]), 1)

    def test_rigid_quarter_turn_does_not_change_shape_features(self):
        reference = t_mask()
        rotated = np.rot90(reference).copy()
        features, _ = window_features(np.stack([rotated]*5), reference)
        np.testing.assert_allclose(features[:, 7:], 0, atol=1e-6)

    def test_noncontiguous_masks_work_without_altering_pixels(self):
        reference = t_mask()
        rotated = np.rot90(reference)
        self.assertFalse(rotated.flags.c_contiguous)
        before = rotated.copy()
        _, actual = describe_mask(rotated)
        _, expected = describe_mask(rotated.copy())
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(rotated, before)

    def test_axis_wrap_does_not_make_180_degree_jump(self):
        value = axis_wrap(np.deg2rad(-179)-np.deg2rad(179))
        self.assertAlmostEqual(float(value), np.deg2rad(2), places=10)

    def test_shape_features_are_finite_for_holes_and_no_rule_inputs(self):
        hole = t_mask()
        hole[46:49, 56:59] = False
        features, _ = window_features(np.stack([t_mask(),hole,hole,hole,hole]), t_mask())
        self.assertTrue(np.isfinite(features).all())
        self.assertGreater(np.abs(features[-1, 7:]).max(), 0)
        for forbidden in ("residual", "gain", "reward", "confidence", "label", "source_id"):
            self.assertFalse(any(forbidden in name for name in FEATURE_NAMES))

    def test_empty_mask_is_rejected(self):
        with self.assertRaises(ValueError):
            describe_mask(np.zeros((128, 128), bool))

    def test_permutation_has_no_duplicates_and_is_not_monotone(self):
        masks = np.stack([t_mask(i) for i in range(5)])
        order = permutation_for(masks, np.random.default_rng(4))
        self.assertEqual(sorted(order.tolist()), list(range(5)))
        self.assertFalse(np.all(np.diff(order)>0))
        self.assertFalse(np.all(np.diff(order)<0))
        np.testing.assert_array_equal(masks[order], np.take(masks, order, axis=0))
        self.assertIsNone(permutation_for(np.stack([t_mask()]*5), np.random.default_rng(4)))


class TestDatasetConstruction(unittest.TestCase):
    def test_actual_rgb_mask_permutation_and_source_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rows = []
            for i, split in enumerate(("train", "validation", "test")):
                path = root/f"cache{i}.npz"
                write_cache(path)
                rows.append(dict(source_id=f"episode{i}", split=split, real_cache=path.name))
            manifest = write_manifest(root, rows)
            metadata = build(manifest, root/"dataset", real_stride=1)
            samples = json.loads((root/"dataset/samples.json").read_text())
            with np.load(root/"dataset/dataset.npz", allow_pickle=False) as archive:
                dataset = {key: archive[key] for key in archive.files}
            self.assertEqual(metadata["sample_count"], 36)
            self.assertEqual(set(dataset["labels"]), {0,1})
            self.assertEqual(dataset["features"].shape, (36,5,18))
            for group in np.unique(dataset["groups"]):
                self.assertEqual(len(set(dataset["split"][dataset["groups"]==group])),1)
            for row_index, sample in enumerate(samples):
                with np.load(sample["storage_path"],allow_pickle=False) as archive:
                    cache = {key: archive[key] for key in archive.files}
                index = sample["storage_indices"]
                masks = cache["masks"][index]
                rgb = cache["rgb"][index]
                # Recorded permutation reorders both images and masks identically.
                original = sample["original_frame_indices"]
                np.testing.assert_array_equal(rgb, cache["rgb"][original][sample["permutation"]])
                np.testing.assert_array_equal(masks, cache["masks"][original][sample["permutation"]])
                expected, _ = window_features(masks,cache["reference_mask"])
                np.testing.assert_array_equal(expected,dataset["features"][row_index])
                if sample["kind"]=="shuffle":
                    self.assertFalse(sample["action_transition_valid"])
                    self.assertIsNone(sample["action_indices"])
            with self.assertRaises(FileExistsError):
                build(manifest,root/"dataset")

    def test_duplicate_time_is_checked_before_shuffle(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            values=cache_arrays()
            values["timestamps"][3]=values["timestamps"][2]
            write_cache(root/"real.npz",values)
            manifest=write_manifest(root,[dict(source_id="a",split="train",real_cache="real.npz")])
            result=build(manifest,root/"out",real_stride=1)
            self.assertEqual(result["coverage"][0]["real_nonincreasing_time_windows"],3)
            self.assertEqual(result["counts"]["train"]["real_normal"],3)
            self.assertEqual(result["counts"]["train"]["shuffle"],3)

    def test_identical_masks_are_not_shuffle_negatives(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            values=cache_arrays()
            values["masks"][:]=t_mask()
            write_cache(root/"real.npz",values)
            manifest=write_manifest(root,[dict(source_id="a",split="train",real_cache="real.npz")])
            result=build(manifest,root/"out",real_stride=1)
            self.assertEqual(result["counts"]["train"]["real_normal"],6)
            self.assertEqual(result["counts"]["train"]["shuffle"],0)
            self.assertEqual(result["coverage"][0]["shuffle_unobservable_windows"],6)

    def test_same_episode_bytes_cannot_be_assigned_to_two_groups(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/"a.h5").write_bytes(b"same source")
            (root/"b.h5").write_bytes(b"same source")
            rows=[dict(source_id="a",split="train",real_cache="a.npz",source_hdf5="a.h5"),
                  dict(source_id="b",split="test",real_cache="b.npz",source_hdf5="b.h5")]
            with self.assertRaisesRegex(ValueError,"Same source bytes"):
                validate_sources(rows,root)

    def test_generated_rules_and_action_alignment(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_cache(root/"real.npz")
            write_collection(root/"generated")
            manifest=write_manifest(root,[dict(source_id="a",split="train",real_cache="real.npz",generated_runs=["generated"])])
            result=build(manifest,root/"out",real_stride=1)
            self.assertEqual(result["counts"]["train"]["generated_normal"],1)
            self.assertEqual(result["counts"]["train"]["deformation"],4)
            self.assertEqual(result["coverage"][0]["generated_ambiguous_windows"],1)
            samples=json.loads((root/"out/samples.json").read_text())
            for sample in samples:
                if sample["storage_format"]=="hdf5":
                    self.assertEqual(sample["action_indices"],sample["storage_indices"][:-1])
                    self.assertTrue(sample["action_transition_valid"])
                    with h5py.File(sample["storage_path"],"r") as f:
                        rgb=f[sample["rgb_key"]][:][sample["storage_indices"]]
                        masks=f[sample["mask_key"]][:][sample["storage_indices"]]
                        actions=f["actions"][:][sample["action_indices"]]
                    expected=cache_arrays()
                    np.testing.assert_array_equal(rgb,expected["rgb"][sample["storage_indices"]])
                    np.testing.assert_array_equal(masks,expected["masks"][sample["storage_indices"]])
                    self.assertEqual(actions.shape,(4,4))

    def test_generated_validity_and_threshold_boundaries(self):
        valid=np.ones(5,bool)
        self.assertEqual(classify_generated(valid,np.full(5,0.05)),"generated_normal")
        self.assertEqual(classify_generated(valid,np.full(5,np.nextafter(0.05,1))),"ambiguous")
        self.assertEqual(classify_generated(valid,np.array([0,0,0,0.1,0.1])),"deformation")
        self.assertEqual(classify_generated(valid,np.array([0,0,0.1,0,0.1])),"deformation")
        self.assertEqual(classify_generated(valid,np.array([0,0,0.1,0.1,0])),"ambiguous")
        self.assertEqual(classify_generated(valid,np.array([0,0,0,0,0.1])),"ambiguous")
        self.assertEqual(classify_generated(valid,np.array([0,0,0,0.1,np.nextafter(0.1,0)])),"ambiguous")
        valid[0]=False
        self.assertEqual(classify_generated(valid,np.full(5,0.3)),"invalid")

    def test_generated_collection_cannot_cross_source_episode(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_cache(root/"real.npz")
            (root/"source_a.hdf5").write_bytes(b"source A")
            (root/"source_b.hdf5").write_bytes(b"source B")
            write_collection(root/"generated",root/"source_b.hdf5")
            manifest=write_manifest(root,[dict(source_id="a",split="train",real_cache="real.npz",
                source_hdf5="source_a.hdf5",generated_runs=["generated"])])
            with self.assertRaisesRegex(ValueError,"different source episode"):
                build(manifest,root/"out",real_stride=1)

    def test_incomplete_collection_is_retained_as_failure_not_samples(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            write_cache(root/"real.npz")
            failed=root/"failed"
            failed.mkdir()
            (failed/"status.json").write_text(json.dumps(dict(status="failed")))
            manifest=write_manifest(root,[dict(source_id="a",split="train",real_cache="real.npz",generated_runs=["failed"])])
            result=build(manifest,root/"out",real_stride=1)
            self.assertEqual(result["counts"]["train"]["deformation"],0)
            self.assertEqual(result["sources"][0]["failed_collections"][0]["reason"],"collection_incomplete")

    def test_invalid_measured_frame_cannot_sneak_into_cache(self):
        values=cache_arrays()
        values["gains"][2]=np.nan
        with self.assertRaisesRegex(ValueError,"nonfinite"):
            validate_cache(values)

    def test_quality_exclusion_only_drops_matching_source_trajectory_rows(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            rows=[]
            for source_id in ("a","b"):
                write_cache(root/f"{source_id}.npz")
                write_collection(root/f"generated_{source_id}")
                rows.append(dict(source_id=source_id,split="train",real_cache=f"{source_id}.npz",
                                 generated_runs=[f"generated_{source_id}"]))
            manifest=write_manifest(root,rows)
            original=build(manifest,root/"rule_only",real_stride=1)
            quality=write_quality(root,root/"generated_a",[4])
            filtered=build(manifest,root/"filtered",real_stride=1,quality_exclusions=quality)
            coverage={row["source_id"]:row for row in filtered["coverage"]}
            self.assertEqual(coverage["a"]["generated_identity_excluded_windows"],5)
            self.assertEqual(coverage["b"]["generated_identity_excluded_windows"],0)
            with np.load(root/"rule_only/dataset.npz",allow_pickle=False) as f:
                first={key:f[key] for key in f.files}
            with np.load(root/"filtered/dataset.npz",allow_pickle=False) as f:
                second={key:f[key] for key in f.files}
            original_samples=json.loads((root/"rule_only/samples.json").read_text())
            removed=[i for i,s in enumerate(original_samples)
                     if s["source_id"]=="a" and s["storage_format"]=="hdf5" and 4 in s["storage_indices"]]
            # One normal and three deformation rows were accepted originally;
            # the fifth excluded all-valid window was already a grey window.
            self.assertEqual(len(removed),4)
            keep=[i for i in range(len(first["labels"])) if i not in removed]
            for key in first:
                np.testing.assert_array_equal(second[key],first[key][keep])
            self.assertEqual(filtered["quality_exclusions"]["frame_count"],1)
            self.assertEqual(original["sources"],filtered["sources"])

    def test_quality_checks_follow_original_invalid_checks_without_double_counting(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);write_cache(root/"real.npz");write_collection(root/"generated")
            score_path=root/"generated/guided_s3/frame_scores.json"
            rows=json.loads(score_path.read_text())
            rows[3]["gain"]=rows[4]["gain"]=.2
            rows[5]["valid"]=False
            score_path.write_text(json.dumps(rows))
            manifest=write_manifest(root,[dict(source_id="a",split="train",real_cache="real.npz",generated_runs=["generated"])])
            original=build(manifest,root/"rule_only",real_stride=1)
            quality=write_quality(root,root/"generated",[4,5])
            filtered=build(manifest,root/"filtered",real_stride=1,quality_exclusions=quality)
            self.assertEqual(original["coverage"][0]["generated_invalid_windows"],5)
            self.assertEqual(filtered["coverage"][0]["generated_invalid_windows"],5)
            self.assertEqual(filtered["coverage"][0]["generated_identity_excluded_windows"],1)
            self.assertEqual(original["counts"]["train"]["deformation"],1)
            self.assertEqual(filtered["counts"]["train"]["deformation"],0)

    def test_quality_exclusion_must_match_source_path_seed_and_frame(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);write_cache(root/"real.npz");write_collection(root/"generated")
            manifest=write_manifest(root,[dict(source_id="a",split="train",real_cache="real.npz",generated_runs=["generated"])])
            valid_path=write_quality(root,root/"generated",[4])
            valid=json.loads(valid_path.read_text())
            cases=[("unknown-source","source_id","other"),("wrong-mode","mode","hold"),
                   ("wrong-seed","seed",99),("out-of-range","frame_indices",[100]),
                   ("duplicate-frame","frame_indices",[4,4]),("wrong-path","trajectory",str(root/"other.hdf5")),
                   ("wrong-review-type","review_type","human_anomaly_label")]
            for name,field,value in cases:
                document=json.loads(json.dumps(valid));document["exclusions"][0][field]=value
                path=root/f"{name}.json";path.write_text(json.dumps(document))
                with self.subTest(name=name),self.assertRaises(ValueError):
                    build(manifest,root/f"out_{name}",quality_exclusions=path)


if __name__ == "__main__":
    unittest.main()
