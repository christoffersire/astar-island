"""
Beta-Binomial continuous regime estimator for Astar Island pipeline v5.

Maintains a Beta(alpha, beta) posterior on the observed settlement survival
rate. Rescales the raw survival rate to a blend weight between survival and
collapse endpoint models using a gamma-powered transform.

See: docs/superpowers/specs/2026-03-20-beta-regime-detection-design.md
"""

import math
import numpy as np

SETTLEMENT = 1
PORT = 2


class BetaRegimeEstimator:
    """Shared Beta posterior on settlement survival rate.

    The raw survival rate theta is rescaled linearly between the training-set
    survival and collapse means, then raised to gamma power to sharpen extremes:

        raw_w = clip((theta - mu_coll) / (mu_surv - mu_coll), 0, 1)
        blend_weight = raw_w ** gamma

    gamma > 1 compresses small blend weights toward 0 (better collapse commitment)
    while keeping values near 1 relatively unchanged.

    Args:
        mu_surv: Mean survival rate of survival training rounds (~0.40).
        mu_coll: Mean survival rate of collapse training rounds (~0.04).
        alpha: Initial Beta alpha parameter (default 2.0).
        beta: Initial Beta beta parameter (default 2.0).
        gamma: Power scaling for blend weight (default 1.3).
    """

    def __init__(self, mu_surv, mu_coll, alpha=2.0, beta=2.0, gamma=1.3):
        self.mu_surv = mu_surv
        self.mu_coll = mu_coll
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.gamma = gamma

    def update(self, n_survived, n_collapsed, n_in_viewport):
        """Update Beta posterior from one viewport's settlement outcomes.

        Applies sqrt-discount for spatial correlation within a viewport.
        """
        if n_in_viewport <= 0:
            return
        discount = 1.0 / math.sqrt(n_in_viewport)
        self.alpha += n_survived * discount
        self.beta += n_collapsed * discount

    def mean(self):
        """E[theta] = alpha / (alpha + beta)."""
        return self.alpha / (self.alpha + self.beta)

    def blend_weight(self):
        """Gamma-scaled blend weight in [0, 1]."""
        theta = self.mean()
        denom = self.mu_surv - self.mu_coll
        if denom <= 0:
            return 0.5
        raw_w = (theta - self.mu_coll) / denom
        raw_w = max(0.0, min(1.0, raw_w))
        return raw_w ** self.gamma

    def update_from_viewport(self, obs_grid, initial_grid, vx, vy, vw, vh):
        """Update from a raw viewport observation.

        Scans for initial settlement/port cells and checks year-50 outcome.
        """
        grid = np.asarray(initial_grid)
        n_survived = 0
        n_collapsed = 0

        for dy in range(len(obs_grid)):
            for dx in range(len(obs_grid[0])):
                gy = vy + dy
                gx = vx + dx
                if gy >= grid.shape[0] or gx >= grid.shape[1]:
                    continue
                init_terrain = grid[gy, gx]
                if init_terrain not in (SETTLEMENT, PORT):
                    continue
                obs_terrain = obs_grid[dy][dx]
                if obs_terrain in (SETTLEMENT, PORT):
                    n_survived += 1
                else:
                    n_collapsed += 1

        n_total = n_survived + n_collapsed
        self.update(n_survived, n_collapsed, n_total)

    def __repr__(self):
        return (f"BetaRegimeEstimator(alpha={self.alpha:.2f}, beta={self.beta:.2f}, "
                f"theta={self.mean():.3f}, blend={self.blend_weight():.3f})")
