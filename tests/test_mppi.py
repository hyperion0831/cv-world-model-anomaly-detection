"""CPU contract checks for MPPI and its image/action interfaces.

Run from the repository root: python -m unittest discover -s tests -p test_mppi.py -v
These synthetic fixtures check software behavior, not anomaly-detection accuracy.
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mppi.planner import MPPI
from mppi import pose


def fixed_pose(cx, cy, theta):
    radians = np.deg2rad(theta)
    return pose.Pose(True, cx, cy, theta, np.sin(radians), np.cos(radians))


class PlannerTests(unittest.TestCase):
    def make_planner(self, evaluate, **kwargs):
        settings = dict(A=4, N=16, H=6, K=2, n_iter=3, seed=19)
        settings.update(kwargs)
        return MPPI(evaluate, "cpu", **settings)

    def test_constant_knots_preserve_stationary_action(self):
        planner = self.make_planner(lambda actions: torch.zeros(len(actions)))
        anchor = torch.tensor([0.2, -0.4, 0.7, -0.1])
        knots = anchor.expand(3, planner.K, planner.A).clone()
        actions = planner.spline(anchor, knots)
        self.assertEqual(tuple(actions.shape), (3, planner.H, planner.A))
        self.assertEqual(actions.device.type, "cpu")
        torch.testing.assert_close(actions, anchor.expand_as(actions), rtol=0, atol=0)

    def test_sampled_knots_respect_action_cube_and_increment_limit(self):
        planner = self.make_planner(lambda actions: torch.zeros(len(actions)), sigma=2.0)
        anchor = torch.tensor([0.95, -0.95, 0.2, -0.2])
        mean = torch.tensor([[-0.9, 0.9, -0.8, 0.8], [0.9, -0.9, 0.8, -0.8]])
        knots = planner.sample(mean, anchor)
        self.assertEqual(tuple(knots.shape), (planner.N, planner.K, planner.A))
        self.assertTrue(torch.isfinite(knots).all().item())
        self.assertLessEqual(float(knots.abs().max()), 1.0)
        path = torch.cat([anchor.expand(planner.N, 1, planner.A), knots], dim=1)
        self.assertLessEqual(float(torch.diff(path, dim=1).abs().max()), planner.lim + 1e-6)
        actions = planner.spline(anchor, knots)
        self.assertTrue(torch.isfinite(actions).all().item())
        self.assertLessEqual(float(actions.abs().max()), 1.0)

    def test_all_failed_candidate_reads_preserve_warm_start(self):
        calls = []

        def failed(actions):
            calls.append(tuple(actions.shape))
            return torch.full((len(actions),), pose.FAIL_REWARD)

        planner = self.make_planner(failed)
        anchor = torch.zeros(4)
        mean = torch.tensor([[0.02, 0.03, -0.02, -0.03], [0.04, 0.05, -0.04, -0.05]])
        original = mean.clone()
        expected_actions = planner.spline(anchor, original[None])[0]
        actions, updated = planner.plan(anchor, mean)
        self.assertEqual(calls, [(planner.N, planner.H, planner.A)] * planner.n_iter)
        torch.testing.assert_close(updated, original, rtol=0, atol=0)
        torch.testing.assert_close(mean, original, rtol=0, atol=0)
        torch.testing.assert_close(actions, expected_actions, rtol=0, atol=0)

    def test_seed_reproduces_plan_despite_unrelated_global_random_draws(self):
        target = torch.tensor([0.2, -0.2, 0.1, -0.1])

        def evaluate(actions):
            return -((actions[:, -1] - target) ** 2).sum(dim=1)

        anchor = torch.zeros(4)
        mean = torch.zeros(2, 4)
        first = self.make_planner(evaluate)
        second = self.make_planner(evaluate)
        plan_a, knots_a = first.plan(anchor, mean.clone())
        torch.rand(37)  # The planner owns its own seeded CPU generator.
        plan_b, knots_b = second.plan(anchor, mean.clone())
        torch.testing.assert_close(plan_a, plan_b, rtol=0, atol=0)
        torch.testing.assert_close(knots_a, knots_b, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(plan_a).all().item())


class PoseAndRewardTests(unittest.TestCase):
    def test_goal_has_zero_reward_and_position_error_uses_image_diagonal(self):
        goal = (64.0, 59.0, 25.0)
        values = pose.reward([
            fixed_pose(*goal),
            fixed_pose(goal[0] + pose.DIAG, goal[1], goal[2]),
            fixed_pose(goal[0], goal[1], goal[2] + 180),
        ], goal)
        np.testing.assert_allclose(values, [0.0, -1.0, -2.0], atol=2e-7, rtol=0)
        self.assertEqual(values.dtype, np.float32)

    def test_angle_wrap_does_not_create_a_large_error(self):
        values = pose.reward([fixed_pose(60, 50, -179), fixed_pose(60, 50, 179)], (60, 50, 181))
        self.assertAlmostEqual(float(values[0]), 0.0, places=6)
        self.assertAlmostEqual(float(values[1]), -(1.0 - np.cos(np.deg2rad(2))), places=6)
        self.assertEqual(pose.normalize_angle_deg(-180), 180)
        self.assertEqual(pose.normalize_angle_deg(540), 180)

    def test_missing_pose_keeps_failure_reward_and_never_nan(self):
        missing = pose.Pose(False, *([float("nan")] * 5))
        value = pose.reward([missing], (64, 59, 25))
        np.testing.assert_array_equal(value, [pose.FAIL_REWARD])
        self.assertTrue(np.isfinite(value).all())

    def test_center_crop_preserves_rgb_pixels_for_wide_and_tall_images(self):
        center = np.zeros((128, 128, 3), dtype=np.uint8)
        center[:] = [13, 41, 197]
        center[17, 29] = [251, 2, 71]
        wide = np.full((128, 256, 3), 255, dtype=np.uint8)
        wide[:, 64:192] = center
        tall = np.full((256, 128, 3), 255, dtype=np.uint8)
        tall[64:192] = center
        for raw in (wide, tall, center):
            with self.subTest(shape=raw.shape):
                np.testing.assert_array_equal(pose.crop_resize(raw), center)

    def test_blank_frame_is_missing_not_a_valid_zero_pose(self):
        result = pose.label(np.zeros((128, 128, 3), dtype=np.uint8))
        self.assertFalse(result.ok)
        self.assertTrue(np.isnan(result[1:]).all())

    def test_pose_reader_rejects_wrong_image_shape_or_dtype(self):
        for raw in (np.zeros((128, 128, 3), np.float32), np.zeros((64, 128, 3), np.uint8)):
            with self.subTest(shape=raw.shape, dtype=raw.dtype):
                with self.assertRaisesRegex(ValueError, "expected"):
                    pose.label(raw)


class ActionMappingTests(unittest.TestCase):
    def test_both_end_effectors_use_left_base_transform(self):
        # Importing the adapter must not load a checkpoint or require CUDA.
        from mppi.wm import world_xy

        ee = np.zeros(14, dtype=np.float64)
        ee[:3] = [1, 2, 3]
        ee[7:10] = [4, 5, 6]
        bases = np.repeat(np.eye(4)[None], 2, axis=0)
        bases[0, :3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        bases[0, :3, 3] = [11, -7, 10]
        bases[1, :3, 3] = [1000, 2000, 3000]  # Right-base misuse would be obvious.
        result = world_xy(ee, bases)
        np.testing.assert_array_equal(result, [9, -6, 6, -3])
        self.assertEqual(result.dtype, np.float32)


if __name__ == "__main__":
    unittest.main()
