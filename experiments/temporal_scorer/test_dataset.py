"""Safety contracts: no bridging, no shape-as-truth label, deterministic negatives."""
import unittest
import numpy as np
from dataset import corrupt, shape_penalty, source_windows, state_quality


class DatasetContracts(unittest.TestCase):
    def rows(self, n=6):
        return [dict(frame=i, timestamp_unix=100 + .1 * i, cx_px=50+i, cy_px=64, angle_deg=179 if i < 3 else -179,
                     shape_error=.05, area=480, component_fraction=1, possible_occlusion=False,
                     touches_border=False, segmentation_valid=True) for i in range(n)]

    def test_quality_does_not_turn_shape_penalty_into_pose_truth(self):
        row = self.rows(1)[0]
        row['shape_error'] = .15
        self.assertEqual(shape_penalty(row['shape_error']), 1)
        self.assertTrue(state_quality(row)[0])
        row['shape_error'] = .4
        self.assertFalse(state_quality(row)[0])
        self.assertEqual(shape_penalty(row['shape_error']), 1)
        self.assertEqual(shape_penalty(.1), 0)
        self.assertIsNone(shape_penalty(''))

    def test_windows_preserve_gaps_and_repeated_timestamps(self):
        rows = self.rows()
        self.assertEqual(len(source_windows(rows)[0]), 2)
        rows[2]['timestamp_unix'] = rows[1]['timestamp_unix']
        self.assertEqual(len(source_windows(rows)[0]), 0)
        rows = self.rows()
        rows[2]['shape_error'] = .4
        self.assertEqual(len(source_windows(rows)[0]), 0)
        rows = self.rows()
        del rows[2]
        self.assertEqual(len(source_windows(rows)[0]), 0)

    def test_negatives_are_reproducible_and_source_unmodified(self):
        original = source_windows(self.rows())[0][0]['states']
        before = original.copy()
        for kind in ['single_position', 'single_angle', 'noise']:
            for level in ['moderate', 'large', 'mild_sensitivity_only']:
                value, _ = corrupt(original, kind, level, np.random.default_rng(13))
                repeated, _ = corrupt(original, kind, level, np.random.default_rng(13))
                np.testing.assert_array_equal(value, repeated)
                self.assertTrue((value[:, :2] >= 0).all() and (value[:, :2] <= 127).all())
                self.assertTrue((value[:, 2] >= -180).all() and (value[:, 2] < 180).all())
                self.assertFalse(np.array_equal(value, original))
        np.testing.assert_array_equal(original, before)


if __name__ == '__main__':
    unittest.main()
