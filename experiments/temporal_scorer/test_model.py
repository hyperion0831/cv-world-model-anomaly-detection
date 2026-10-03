"""Contract checks using explicit synthetic fixtures, never evaluation data."""

import tempfile
import unittest
import contextlib
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import torch

try:
    from .model import FEATURE_VERSION, TemporalScorer, features, score_windows
    from .train import SEED, auc_roc, choose_threshold, evaluate_saved, load_dataset, metrics, save_checkpoint
except ImportError:
    from model import FEATURE_VERSION, TemporalScorer, features, score_windows
    from train import SEED, auc_roc, choose_threshold, evaluate_saved, load_dataset, metrics, save_checkpoint


class FeatureContractTests(unittest.TestCase):
    def test_angle_crossing_and_feature_units(self):
        states = np.array([[20, 30, 179], [21, 30, -179], [22, 30, -177], [23, 30, -175], [24, 30, -173]])
        actual = features(states)
        self.assertEqual(actual.shape, (5, 7))
        np.testing.assert_allclose(actual[0], np.zeros(7), atol=1e-7)
        np.testing.assert_allclose(actual[1:, 6], 2 / 180.0, atol=1e-7)
        np.testing.assert_allclose(actual[1:, 4], 1 / 128.0, atol=1e-7)
        np.testing.assert_allclose(actual[-1, 2:4], [np.sin(np.deg2rad(8)), np.cos(np.deg2rad(8)) - 1], atol=1e-7)

    def test_global_translation_and_angle_offset_do_not_change_features(self):
        rng = np.random.default_rng(109)
        states = rng.normal(size=(4, 5, 3)) * [20, 20, 80]
        shifted = states + [400, -900, 237]
        np.testing.assert_allclose(features(states), features(shifted), atol=1e-6)

    def test_missing_and_nonfinite_states_are_rejected(self):
        for value in (np.nan, np.inf, -np.inf):
            states = np.zeros((5, 3))
            states[3, 1] = value
            with self.assertRaisesRegex(ValueError, "non-finite"):
                features(states)
        with self.assertRaisesRegex(ValueError, "shape"):
            features(np.zeros((4, 3)))

    def test_checkpoint_predictions_equal_direct_model(self):
        torch.manual_seed(51)
        torch.set_num_threads(2)
        model = TemporalScorer().eval()
        states = np.random.default_rng(18).normal(size=(3, 5, 3)).astype(np.float32)
        with torch.inference_mode():
            expected = torch.sigmoid(model(torch.from_numpy(features(states)))).numpy()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fixture.pt"
            torch.save({"feature_version": FEATURE_VERSION, "model_config": {"input_size": 7, "window_length": 5, "hidden_size": 32}, "state_dict": model.state_dict()}, path)
            np.testing.assert_allclose(score_windows(path, states), expected, atol=1e-7)
            self.assertAlmostEqual(score_windows(path, states[0]), float(expected[0]), places=6)


class MetricAndSplitTests(unittest.TestCase):
    def test_numpy_string_metadata_remains_weights_only_loadable(self):
        model = TemporalScorer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "numpy_metadata_fixture.pt"
            save_checkpoint(path, {"state_dict": model.state_dict(), "training_config": {"splits": {"train": {"groups": [np.str_("episode_a")]}}}})
            loaded = torch.load(path, map_location="cpu", weights_only=True)
            group = loaded["training_config"]["splits"]["train"]["groups"][0]
            self.assertIs(type(group), str)

    def test_evaluate_saved_preserves_weights_and_history_then_refuses_repeat(self):
        arrays = {}
        for split in ("train", "validation", "test"):
            states = np.zeros((4, 5, 3), dtype=np.float32)
            states[2:, 2, 0] = 15
            arrays.update({
                f"{split}_states": states,
                f"{split}_labels": np.array([1, 1, 0, 0], dtype=np.float32),
                f"{split}_groups": np.array([split + "_fixture"] * 4),
                f"{split}_kinds": np.array(["positive", "positive", "single_position", "noise"]),
            })
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "synthetic_contract_fixture.npz"
            np.savez(dataset, **arrays)
            config = {"dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(), "feature_version": FEATURE_VERSION, "seed": SEED, "model_config": {"input_size": 7, "window_length": 5, "hidden_size": 32}}
            (root / "training_config.json").write_text(json.dumps(config), encoding="utf-8")
            history_bytes = b"epoch,train_bce,validation_bce\n1,0.6,0.5\n"
            (root / "history.csv").write_bytes(history_bytes)
            state = {key: value.detach().clone() for key, value in TemporalScorer().state_dict().items()}
            save_checkpoint(root / "best.pt", {"state_dict": state, **config, "training_config": config, "epoch": 1, "validation_bce": 0.5})
            with contextlib.redirect_stdout(io.StringIO()):
                evaluation = evaluate_saved(dataset, root, "cpu")
            self.assertEqual(evaluation["best_epoch"], 1)
            self.assertEqual((root / "history.csv").read_bytes(), history_bytes)
            loaded = torch.load(root / "best.pt", map_location="cpu", weights_only=True)
            for name, tensor in state.items():
                self.assertTrue(torch.equal(tensor, loaded["state_dict"][name]))
            with self.assertRaisesRegex(FileExistsError, "refusing"):
                evaluate_saved(dataset, root, "cpu")

    def test_auc_ties_and_direction(self):
        labels = np.array([0, 0, 1, 1])
        self.assertEqual(auc_roc(labels, np.array([0.1, 0.2, 0.8, 0.9])), 1.0)
        self.assertEqual(auc_roc(labels, np.ones(4)), 0.5)
        self.assertEqual(auc_roc(labels, np.array([0.9, 0.8, 0.2, 0.1])), 0.0)

    def test_validation_threshold_matches_exhaustive_search(self):
        rng = np.random.default_rng(9)
        for _ in range(8):
            labels = np.r_[np.zeros(9), np.ones(7)]
            scores = np.round(rng.uniform(size=16), 1)
            threshold, selected = choose_threshold(labels, scores)
            candidates = np.r_[np.unique(scores), np.nextafter(scores.max(), np.inf)]
            best = max(metrics(labels, scores, float(t))["balanced_accuracy"] for t in candidates)
            self.assertAlmostEqual(selected["balanced_accuracy"], best)
            self.assertAlmostEqual(metrics(labels, scores, threshold)["balanced_accuracy"], best)

    def test_episode_leakage_is_rejected(self):
        arrays = {}
        for split in ("train", "validation", "test"):
            arrays.update({
                f"{split}_states": np.zeros((2, 5, 3), dtype=np.float32),
                f"{split}_labels": np.array([1, 0], dtype=np.float32),
                f"{split}_groups": np.array(["same_episode", "same_episode"]),
                f"{split}_kinds": np.array(["positive", "noise"]),
            })
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic_contract_fixture.npz"
            np.savez(path, **arrays)
            with self.assertRaisesRegex(ValueError, "leak"):
                load_dataset(path)


if __name__ == "__main__":
    unittest.main()
