"""Bayesian scenario scoring via observation log-likelihood.

Computes posterior weights over scenarios given viewport observations.
Pure math — no API calls, no file I/O.
"""
import numpy as np

from shared_types import (
    Scenario, Observation, ScoredEnsemble,
    TERRAIN_TO_CLASS, OCEAN, MOUNTAIN, H, W,
    is_dynamic,
)

EPSILON = 1e-8


class ScenarioScorer:
    """Score scenarios against observations using Bayesian log-likelihood."""

    def __init__(self, scenarios: list, tau: float = 1.0):
        self.scenarios = scenarios
        self.tau = tau
        self.n = len(scenarios)
        raw_weights = np.array([s.prior_weight for s in scenarios], dtype=np.float64)
        self.log_prior = np.log(raw_weights) - np.log(raw_weights.sum())
        self.log_likelihood = np.zeros(self.n, dtype=np.float64)

    def update(self, observation: Observation, initial_grid) -> None:
        """Update log-likelihoods from a viewport observation. Only scores dynamic cells."""
        grid = np.asarray(initial_grid)
        for dy in range(observation.vh):
            for dx in range(observation.vw):
                y = observation.vy + dy
                x = observation.vx + dx
                if y >= grid.shape[0] or x >= grid.shape[1]:
                    continue
                terrain = int(grid[y, x])
                if not is_dynamic(terrain):
                    continue
                observed_class = TERRAIN_TO_CLASS.get(observation.grid[dy][dx], 0)
                for k in range(self.n):
                    p = self.scenarios[k].prediction[y, x, observed_class]
                    self.log_likelihood[k] += np.log(max(p, EPSILON))

    def get_weights(self) -> np.ndarray:
        """Compute posterior weights (normalized, sum to 1)."""
        log_posterior = self.log_prior + self.log_likelihood / self.tau
        log_posterior -= log_posterior.max()
        weights = np.exp(log_posterior)
        total = weights.sum()
        if total > 0:
            return weights / total
        return np.ones(self.n) / self.n

    def effective_count(self) -> float:
        """Effective number of plausible scenarios: 1/sum(w_k^2)."""
        w = self.get_weights()
        return 1.0 / np.sum(w ** 2)

    def best_scenario(self) -> tuple:
        """Return (index, weight) of highest-posterior scenario."""
        w = self.get_weights()
        idx = int(np.argmax(w))
        return idx, float(w[idx])

    def to_scored_ensemble(self) -> ScoredEnsemble:
        w = self.get_weights()
        idx, weight = self.best_scenario()
        return ScoredEnsemble(
            scenarios=self.scenarios, weights=w,
            effective_count=self.effective_count(),
            best_idx=idx, best_weight=weight,
        )
