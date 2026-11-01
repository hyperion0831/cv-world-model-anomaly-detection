"""Selection, leakage and portable-inference contracts for anomaly-v2."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.anomaly_v2.models import CheckpointScorer, fit_scaler, transform
from experiments.anomaly_v2.train import (auc_roc, average_precision, choose_threshold, load_dataset,
                                        metrics, sample_weights, train_one, motion_components)


class TrainingContracts(unittest.TestCase):
    def test_tied_metrics_and_missing_classes(self):
        y = np.array([0, 1, 0, 1])
        scores = np.full(4, .5)
        self.assertEqual(auc_roc(y, scores), .5)
        self.assertEqual(average_precision(y, scores), .5)
        missing = metrics(np.zeros(3), np.arange(3) / 3, .5)
        self.assertIsNone(missing['auroc'])
        self.assertIsNone(missing['recall'])
        self.assertIsNone(missing['balanced_accuracy'])
        self.assertEqual(missing['false_positive_rate'], 1/3)
        self.assertIsNone(metrics(np.array([]), np.array([]), .5)['accuracy'])

    def test_threshold_is_validation_maximum_with_ties(self):
        y = np.array([0, 0, 1, 1])
        scores = np.array([.1, .3, .3, .8])
        threshold = choose_threshold(y, scores)
        best = max(metrics(y, scores, t)['balanced_accuracy'] for t in [0, .1, .3, .8, 1])
        self.assertEqual(metrics(y, scores, threshold)['balanced_accuracy'], best)
        with self.assertRaises(ValueError):
            choose_threshold(np.zeros(4), scores)

    def test_label_kind_source_balancing(self):
        labels = np.array([0, 0, 0, 0, 1, 1, 1])
        kinds = np.array(['real_normal']*3 + ['generated_normal', 'shuffle', 'deformation', 'deformation'])
        groups = np.array(['a', 'a', 'b', 'a', 'a', 'a', 'b'])
        weights = sample_weights(labels, kinds, groups)
        self.assertAlmostEqual(float(weights.mean()), 1.)
        self.assertAlmostEqual(float(weights[labels == 0].sum()), float(weights[labels == 1].sum()))
        self.assertAlmostEqual(float(weights[:2].sum()), float(weights[2]))
        self.assertAlmostEqual(float(weights[:3].sum()), float(weights[3]))
        self.assertAlmostEqual(float(weights[4]), float(weights[5:].sum()))

    def test_scaler_fits_only_supplied_training_data(self):
        train = np.zeros((2, 5, 18), np.float32)
        scaler = fit_scaler(train)
        test = np.ones_like(train) * 50
        transformed = transform(test, scaler)
        self.assertEqual(scaler['mean'], [0.]*18)
        self.assertTrue((transformed == 50000).all())

    def test_loader_rejects_cross_split_source(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'dataset.npz'
            np.savez(path, features=np.zeros((6,5,18),np.float32), labels=[0,1,0,1,0,1],
                     split=['train','train','validation','validation','test','test'],
                     groups=['shared']*6, kinds=['real_normal','shuffle']*3,
                     sample_ids=[str(i) for i in range(6)])
            with self.assertRaisesRegex(ValueError, 'leaks'):
                load_dataset(path)

    def test_angle_second_difference_wrap(self):
        x = np.zeros((1,5,18))
        x[0,1:,6] = [.99,-.99,.99,-.99]
        self.assertAlmostEqual(motion_components(x)[0,3], .02)

    def test_test_labels_do_not_select_weights_and_checkpoint_roundtrip(self):
        rng = np.random.default_rng(2)
        data = {}
        for split in ('train', 'validation', 'test'):
            x = rng.normal(size=(8,5,18)).astype(np.float32)
            data[split] = dict(features=x, labels=np.array([0,1]*4),
                               kinds=np.array(['real_normal','shuffle']*4),
                               groups=np.array([split]*8), sample_ids=np.array([split+str(i) for i in range(8)]))
        hyper = dict(hidden_size=4, learning_rate=.001, weight_decay=.0001,
                     max_epochs=2, patience=2, batch_size=4)
        info = dict(dataset_sha256='synthetic-unit-test', feature_names=None)
        with tempfile.TemporaryDirectory() as folder:
            a = Path(folder)/'a'; b = Path(folder)/'b'
            first = train_one(data,a,list(range(7)),5,torch.device('cpu'),hyper,info)
            data['test']['labels'] = 1 - data['test']['labels']
            second = train_one(data,b,list(range(7)),5,torch.device('cpu'),hyper,info)
            saved_a = torch.load(a/'best.pt',weights_only=True)
            saved_b = torch.load(b/'best.pt',weights_only=True)
            for key in saved_a['state_dict']:
                self.assertTrue(torch.equal(saved_a['state_dict'][key],saved_b['state_dict'][key]))
            self.assertEqual(first['threshold'], second['threshold'])
            scorer = CheckpointScorer(a/'best.pt')
            batch = scorer(data['test']['features'])
            self.assertEqual(batch.shape, (8,))
            self.assertAlmostEqual(float(batch[0]),scorer(data['test']['features'][0]),places=6)


if __name__ == '__main__':
    unittest.main()
