"""Synthetic mask contracts for shape feedback; these are not human labels."""
import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mppi.shape_feedback import ShapeFeedback, ShapeFeedbackConfig


def silhouette():
    mask = np.zeros((128, 128), bool)
    mask[43:53, 43:79] = True
    mask[53:79, 56:66] = True
    return mask


def image(mask):
    rgb = np.full((*mask.shape, 3), 195, np.uint8)
    rgb[mask] = [215, 75, 150]
    return rgb


def transformed(mask, angle=0, dx=0, dy=0):
    matrix = cv2.getRotationMatrix2D((60.5, 60.5), -angle, 1)
    matrix[:, 2] += [dx, dy]
    return cv2.warpAffine(mask.astype(np.uint8), matrix, (128, 128), flags=cv2.INTER_NEAREST).astype(bool)


class ShapeFeedbackTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference = silhouette()
        cls.feedback = ShapeFeedback(cls.reference)

    def measure(self, mask, **kwargs):
        return self.feedback.measure(image(mask), mask, kwargs.pop("score", .95), **kwargs)[0]

    def test_identity_translation_and_right_angle_rotation(self):
        for angle, dx, dy in [(0, 0, 0), (0, 16, -8), (90, 13, 9), (-90, -11, 5), (180, 5, -12)]:
            with self.subTest(angle=angle, dx=dx, dy=dy):
                result = self.measure(transformed(self.reference, angle, dx, dy))
                self.assertTrue(result["valid"], result)
                self.assertLess(result["residual"], 1e-6)

    def test_oblique_rotations_do_not_create_large_reward(self):
        for angle in [23, 47, 117, -68]:
            with self.subTest(angle=angle):
                result = self.measure(transformed(self.reference, angle, 5, -3))
                self.assertTrue(result["valid"], result)
                self.assertLess(result["residual"], .08)

    def test_arbitrary_non_t_reference_is_supported(self):
        reference = np.zeros((128, 128), bool)
        reference[47:72, 48:57] = True
        reference[64:73, 57:78] = True
        observed = transformed(reference, 90, 8, -5)
        result, _ = ShapeFeedback(reference).measure(image(observed), observed, .9)
        self.assertTrue(result["valid"], result)
        self.assertLess(result["residual"], 1e-6)

    def test_l_and_rectangle_deformations_raise_residual(self):
        lshape = self.reference.copy()
        lshape[43:53, 66:79] = False
        rectangle = np.zeros_like(lshape)
        rectangle[43:79, 53:70] = True
        for mask in [lshape, rectangle]:
            result = self.measure(mask)
            self.assertTrue(result["valid"], result)
            self.assertGreater(result["residual"], .1)
            self.assertGreater(result["reward"], .1)

    def test_blank_is_failure_not_maximal_shape_error(self):
        result = self.measure(np.zeros_like(self.reference))
        self.assertFalse(result["valid"])
        self.assertEqual(result["reward"], -10)
        self.assertIsNone(result["residual"])
        self.assertIsNone(result["gain"])

    def test_cross_tile_invalidates_even_clean_mask(self):
        result = self.measure(self.reference, cross_tile=True)
        self.assertIn("selected_cross_tile", result["reasons"])
        self.assertEqual(result["reward"], -10)
        self.assertEqual(result["residual"], 0)

    def test_confidence_boundary_and_json(self):
        self.assertTrue(self.measure(self.reference, score=.5)["valid"])
        self.assertFalse(self.measure(self.reference, score=.4999)["valid"])
        result = self.measure(self.reference, score=np.nan)
        self.assertIn("invalid_confidence", result["reasons"])
        json.dumps(result, allow_nan=False)

    def test_mask_border_and_bad_reference_are_gated(self):
        at_border = np.zeros_like(self.reference)
        at_border[:36, 43:53] = True
        result = self.measure(at_border)
        self.assertIn("observed_touches_boundary", result["reasons"])
        feedback = ShapeFeedback(at_border)
        result, _ = feedback.measure(image(at_border), at_border, .9)
        self.assertIn("reference_touches_boundary", result["reasons"])

    def test_fragmentation_and_area_controls(self):
        fragmented = self.reference.copy()
        fragmented[89:101, 90:102] = True
        result = self.measure(fragmented)
        self.assertIn("fragmented_mask", result["reasons"])
        huge = np.zeros_like(self.reference)
        huge[30:95, 30:95] = True
        self.assertIn("area_ratio_out_of_range", self.measure(huge)["reasons"])

    def test_area_and_component_thresholds_are_inclusive(self):
        reference = np.zeros((128, 128), bool)
        reference[50:60, 50:70] = True  # 200 pixels
        feedback = ShapeFeedback(reference)
        for count, rejected in [(89, True), (90, False), (360, False), (361, True)]:
            observed = np.zeros_like(reference)
            rows, remainder = divmod(count, 20)
            observed[45:45 + rows, 45:65] = True
            observed[45 + rows, 45:45 + remainder] = True
            result, _ = feedback.measure(image(observed), observed, .95)
            self.assertEqual("area_ratio_out_of_range" in result["reasons"], rejected)
        for small_count, rejected in [(10, False), (11, True)]:
            observed = np.zeros_like(reference)
            observed[50:59, 50:60] = True  # 90 pixels in the dominant component
            observed[80, 80:80 + small_count] = True
            result, _ = feedback.measure(image(observed), observed, .95)
            self.assertEqual("fragmented_mask" in result["reasons"], rejected)

    def test_dark_occluder_cannot_earn_shape_reward(self):
        observed = self.reference.copy()
        observed[43:53, 66:79] = False
        rgb = image(observed)
        rgb[40:57, 66:83] = [25, 25, 25]
        result, _ = self.feedback.measure(rgb, observed, .95)
        self.assertGreater(result["residual"], .1)
        self.assertTrue(result["occlusion"]["possible_occlusion"])
        self.assertEqual(result["reward"], -10)

    def test_baseline_and_reward_cap(self):
        mask = self.reference.copy()
        mask[43:53, 66:79] = False
        first = self.measure(mask)
        adjusted, _ = ShapeFeedback(self.reference, baseline_residual=first["residual"] / 2).measure(image(mask), mask, .95)
        self.assertAlmostEqual(adjusted["reward"], first["residual"] / 2)
        capped, _ = ShapeFeedback(self.reference, config={"reward_cap": .05}).measure(image(mask), mask, .95)
        self.assertEqual(capped["reward"], .05)

    def test_configuration_and_empty_reference_rejected(self):
        with self.assertRaises(ValueError):
            ShapeFeedback(np.zeros((128, 128), bool))
        with self.assertRaises(ValueError):
            ShapeFeedback(self.reference, baseline_residual=np.nan)
        with self.assertRaises(ValueError):
            ShapeFeedbackConfig(area_ratio_min=2)

    def test_reference_color_detects_missed_branch_without_filling_mask(self):
        # The full object remains visible, while SAM returns only its top bar.
        observed = self.reference.copy()
        observed[53:79] = False
        rgb = image(self.reference)
        before = observed.copy()
        feedback = ShapeFeedback(self.reference, reference_rgb=rgb)
        result, _ = feedback.measure(rgb, observed, .95)
        self.assertIn("possible_undersegmentation", result["reasons"])
        self.assertGreater(result["appearance"]["uncovered_fraction"], .25)
        self.assertGreater(result["residual"], .1)
        self.assertEqual(result["reward"], -10)
        np.testing.assert_array_equal(before, observed)
        json.dumps(result, allow_nan=False)

    def test_real_rectangle_shape_without_hidden_pixels_keeps_reward(self):
        # Same mask as the preceding missing-branch test, but the RGB object
        # itself is now a rectangle: there are no uncovered same-color pixels.
        observed = self.reference.copy()
        observed[53:79] = False
        feedback = ShapeFeedback(self.reference, reference_rgb=image(self.reference))
        result, _ = feedback.measure(image(observed), observed, .95)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["appearance"]["uncovered_fraction"], 0)
        self.assertGreater(result["reward"], .1)

    def test_reference_color_is_adaptive_and_full_mask_stays_valid(self):
        rgb = image(self.reference)
        rgb[self.reference] = [45, 180, 100]  # A different chromatic object.
        feedback = ShapeFeedback(self.reference, reference_rgb=rgb)
        result, _ = feedback.measure(rgb, self.reference, .95)
        self.assertTrue(result["valid"], result)
        self.assertEqual(result["appearance"]["coverage_fraction"], 1)
        self.assertEqual(result["reward"], 0)
        observed = self.reference.copy()
        observed[53:79] = False
        missing, _ = feedback.measure(rgb, observed, .95)
        self.assertIn("possible_undersegmentation", missing["reasons"])

    def test_no_reference_rgb_explicitly_disables_appearance_gate(self):
        result = self.measure(self.reference)
        self.assertFalse(result["appearance"]["enabled"])
        self.assertIsNone(result["appearance"]["coverage_fraction"])
        self.assertFalse(result["appearance_model"]["enabled"])


if __name__ == "__main__":
    unittest.main()
