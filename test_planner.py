import unittest

import numpy as np

from planner_demo import example
from solve_v6 import H, W, NUM_CLASSES, SETTLEMENT, TERRAIN_TO_CLASS, plan_viewports


class TestPlanner(unittest.TestCase):
    def test_first_window_follows_the_signal(self):
        terrain, prior = example()
        (x, y, w, h), = plan_viewports(terrain, 1)
        self.assertEqual(np.count_nonzero(terrain[y:y + h, x:x + w] == SETTLEMENT), 9)
        (x, y, w, h), = plan_viewports(terrain, 1, prior)
        self.assertEqual(np.count_nonzero(prior[y:y + h, x:x + w].max(axis=-1) < 1), 144)

    def test_budget_bounds_and_fresh_coverage(self):
        rng = np.random.default_rng(42)
        for island in range(20):
            terrain = rng.choice(list(TERRAIN_TO_CLASS), size=(H, W))
            prior = rng.dirichlet(np.ones(NUM_CLASSES), size=(H, W))
            for budget in (0, 1, 5, 10):
                for prediction in (None, prior):
                    with self.subTest(island=island, budget=budget, model=prediction is not None):
                        windows = plan_viewports(terrain, budget, prediction)
                        self.assertLessEqual(len(windows), budget)
                        if budget:
                            self.assertTrue(windows)
                        seen = np.zeros((H, W), dtype=bool)
                        for x, y, w, h in windows:
                            self.assertTrue(5 <= w <= 15 and 5 <= h <= 15)
                            self.assertTrue(0 <= x <= W - w and 0 <= y <= H - h)
                            region = seen[y:y + h, x:x + w]
                            self.assertGreaterEqual((~region).mean(), 0.25)
                            region[:] = True
