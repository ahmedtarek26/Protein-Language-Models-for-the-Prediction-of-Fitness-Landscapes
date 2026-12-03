"""Regression checks for the split and interaction errors in the draft."""

import importlib.util
import unittest

import numpy as np

from .data import TEMPLATE_PDB, make_splits, read_assay
from .embeddings import Deltas
from .evaluation import distance_residual_predictions, metrics
from .pair_prior import fit_pair_prior
from .structure import aligned_backbone, pair_distance


class AvGFPEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame, reference = read_assay()
        cls.coords, cls.mismatches = aligned_backbone(TEMPLATE_PDB, reference)
        cls.splits = make_splits(cls.frame, cls.coords, 2500, 42)

    def test_depth_keeps_all_singles_out_of_test(self):
        split = self.splits["mutation_depth"]
        development = self.frame.loc[np.r_[split.train, split.validation], "depth"]
        self.assertEqual(len(development), 1084)
        self.assertTrue(development.eq(1).all())
        self.assertTrue(self.frame.loc[split.test, "depth"].ge(2).all())

    def test_positional_fold_tests_every_single_once(self):
        test_ids = []
        for fold in range(5):
            tested = self.splits[f"positional_{fold}"].test
            self.assertTrue(self.frame.loc[tested, "positions"].map(lambda p: p[0] % 5 == fold).all())
            test_ids.extend(tested.tolist())
        self.assertCountEqual(test_ids, self.frame.index[self.frame.depth == 1])

    def test_geometry_uses_complete_observed_double_mutants(self):
        split = self.splits["held_out_pairs"]
        groups = [set(self.frame.loc[ids, "positions"]) for ids in split.partitions().values()]
        self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
        for pair in set.union(*groups):
            self.assertTrue(np.isfinite(pair_distance(pair, self.coords)))
        self.assertEqual(self.mismatches, {64: ("L", "F"), 80: ("Q", "R")})
        self.assertTrue(np.isnan(self.coords[np.array([64, 65, 66, 67, 80]) - 1]).all())

    def test_doubles_keep_two_distinct_vectors_and_reject_singles(self):
        deltas = Deltas(np.array([[6, 2], [1, 3], [3, 5]]), np.array([0, 1, 3]))
        np.testing.assert_array_equal(deltas.mean(), [[6, 2], [2, 4]])
        np.testing.assert_array_equal(deltas.doubles(np.array([1])), [[[1, 3], [3, 5]]])
        with self.assertRaises(ValueError):
            deltas.doubles(np.array([0]))

    def test_measured_singles_calibration_ignores_test_double_scores(self):
        split = self.splits["held_out_pairs"]
        original = fit_pair_prior(self.frame, split, 3.72)
        changed = self.frame.copy()
        changed.loc[split.test, "score"] += 100
        recalibrated = fit_pair_prior(changed, split, 3.72)
        self.assertEqual(original.calibration_weight, recalibrated.calibration_weight)
        np.testing.assert_array_equal(original.calibrated, recalibrated.calibrated)
        np.testing.assert_array_equal(
            distance_residual_predictions(self.frame, split, self.coords, original),
            distance_residual_predictions(changed, split, self.coords, recalibrated),
        )

    def test_metrics_keep_negative_and_undefined_correlations(self):
        y = np.array([1.0, 2.0, 3.0])
        self.assertAlmostEqual(metrics(y, y[::-1])["spearman"], -1.0)
        self.assertTrue(np.isnan(metrics(y, np.ones(3))["spearman"]))
        self.assertAlmostEqual(metrics(y, y)["ndcg_at_10pct"], 1.0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "optional PyTorch dependency is unavailable")
    def test_pair_head_is_symmetric_and_receives_a_training_gradient(self):
        import torch
        from .geoepinet import GeoEpiNet

        model = GeoEpiNet(4).eval()
        vectors = torch.randn(4, 2, 4, generator=torch.Generator().manual_seed(7))
        weights = torch.full((4,), 0.5)
        pred = model(vectors, weights)
        torch.testing.assert_close(pred, model(vectors.flip(1), weights))
        pred.square().sum().backward()
        self.assertGreater(model.projection[0].weight.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
