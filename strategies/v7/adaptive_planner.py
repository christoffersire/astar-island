"""Adaptive viewport planner for v7 pipeline.

Two modes:
1. Calibration: maximize scenario disagreement (discriminate between scenarios)
2. Correction: maximize entropy coverage (observe high-uncertainty cells)
"""
import numpy as np
from scipy.signal import fftconvolve

from core.types import NUM_CLASSES, OCEAN, MOUNTAIN, TERRAIN_TO_CLASS
from core.grid import is_dynamic
from strategies.v7.scenario_scorer import Scenario


class AdaptiveViewportPlanner:
    def __init__(self, initial_grid, vp_size=15):
        self.grid = np.asarray(initial_grid)
        self.vp_size = vp_size
        self.h, self.w = self.grid.shape
        self.dynamic_mask = np.zeros((self.h, self.w), dtype=bool)
        for y in range(self.h):
            for x in range(self.w):
                if is_dynamic(int(self.grid[y, x])):
                    self.dynamic_mask[y, x] = True

    def plan_calibration_viewport(self, scenarios, weights, observed_mask):
        preds = np.stack([s.prediction for s in scenarios])
        w = np.asarray(weights).reshape(-1, 1, 1, 1)
        mean_pred = (w * preds).sum(axis=0)
        variance = (w * (preds - mean_pred[None]) ** 2).sum(axis=0)
        cell_score = variance.sum(axis=-1)
        cell_score *= self.dynamic_mask
        cell_score *= ~observed_mask
        return self._best_viewport(cell_score)

    def plan_correction_viewport(self, ensemble_pred, observed_mask):
        p = np.clip(ensemble_pred, 1e-10, 1.0)
        entropy = -np.sum(p * np.log(p), axis=-1)
        entropy *= self.dynamic_mask
        entropy *= ~observed_mask
        return self._best_viewport(entropy)

    def _best_viewport(self, cell_score):
        vp = self.vp_size
        max_vy = self.h - vp
        max_vx = self.w - vp
        if max_vy < 0 or max_vx < 0:
            return 0, 0, min(vp, self.w), min(vp, self.h)
        kernel = np.ones((vp, vp))
        score_map = fftconvolve(cell_score, kernel, mode='valid')
        idx = np.unravel_index(np.argmax(score_map), score_map.shape)
        vy, vx = int(idx[0]), int(idx[1])
        vw = min(vp, self.w - vx)
        vh = min(vp, self.h - vy)
        return vx, vy, vw, vh
