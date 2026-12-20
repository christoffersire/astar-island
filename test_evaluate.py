import unittest
from unittest.mock import patch

import numpy as np

import evaluate_v6 as ev
from solve_v6 import NUM_CLASSES, predict_round


class TestEvaluation(unittest.TestCase):
    def test_rejects_target_round_in_training(self):
        with self.assertRaisesRegex(ValueError, "other rounds"):
            predict_round("target", [], [], [{"round_id": "target"}])

    def test_samples_only_requested_cells(self):
        gt = np.eye(NUM_CLASSES)[np.arange(12).reshape(3, 4) % NUM_CLASSES]
        samples = ev.sample_windows(gt, [(1, 1, 2, 2)], np.random.default_rng(0))
        self.assertEqual(samples, [dict(vx=1, vy=1, vw=2, vh=2, grid=[[5, 0], [3, 4]])])

    def test_fold_excludes_target_from_planning_and_fitting(self):
        # Use two complete rounds from the checked-in cache to keep this test quick.
        seeds = ev.extract_seeds(ev.load_cache())[:10]
        target = seeds[0]["round_id"]
        with (patch("requests.Session.request", side_effect=AssertionError("network disabled")),
              patch.object(ev, "build_feature_lookup_v2", wraps=ev.build_feature_lookup_v2) as lookup,
              patch.object(ev, "build_terrain_baseline", wraps=ev.build_terrain_baseline) as baseline,
              patch.object(ev, "predict_round", wraps=predict_round) as predict):
            score = ev.evaluate_fold(seeds, target, np.random.default_rng(42))

        self.assertTrue(0 < score <= 100)
        predict.assert_called_once()
        rid, states, observations, training = predict.call_args.args
        self.assertEqual(rid, target)
        self.assertEqual(len(training), 5)
        self.assertTrue(all(s["round_id"] != target for s in training))
        lookup.assert_called_once_with(training)
        baseline.assert_called_once_with(training)
        self.assertTrue(predict.call_args.kwargs["require_xgb"])
        self.assertEqual(len(states), 5)
        self.assertTrue(all(set(s) == {"grid"} for s in states))
        self.assertEqual(len(observations), 5)
        self.assertTrue(all(0 < len(o) <= 10 for o in observations))

    def test_rejects_nonfinite_probabilities_before_scoring(self):
        seeds = ev.extract_seeds(ev.load_cache())[:10]
        broken = np.full_like(seeds[0]["ground_truth"], np.nan)
        with (patch.object(ev, "predict_round", return_value=([broken] * 5, {})),
              self.assertRaisesRegex(ValueError, "probability distributions")):
            ev.evaluate_fold(seeds, seeds[0]["round_id"], np.random.default_rng(42))

    def test_missing_model_cannot_silently_score_lookup_only(self):
        seeds = ev.extract_seeds(ev.load_cache())[:6]
        states = [{"grid": seeds[-1]["initial_grid"]}]
        with (patch("xgboost.XGBRegressor.fit", side_effect=RuntimeError("failed fit")),
              self.assertRaisesRegex(RuntimeError, "failed fit")):
            predict_round(seeds[-1]["round_id"], states, [[]], seeds[:5], require_xgb=True)
