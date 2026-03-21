"""Birth-death stochastic simulator for settlement dynamics.

Captures core dynamics discovered from replay analysis:
- Settlements die at a global rate (driven by winter severity)
- Dead settlements become ruins for exactly 1 year
- Ruins resolve based on proximity to thriving settlements
- Settlements expand to adjacent empty/plains/forest cells
- Coastal settlements die slightly faster (1.3x modifier)
"""
from __future__ import annotations

import numpy as np
from numpy.random import Generator

from core.types import (
    OCEAN, MOUNTAIN, SETTLEMENT, PORT, FOREST, PLAINS, EMPTY, RUIN,
    TERRAIN_TO_CLASS, NUM_CLASSES, DIRS8,
)

# Ruin resolution probabilities
# Near thriving settlements (any settlement/port within 4 tiles Chebyshev)
RUIN_NEAR = {SETTLEMENT: 0.48, PLAINS: 0.34, FOREST: 0.17, PORT: 0.01}
# Isolated (no settlement/port within 4 tiles)
RUIN_ISOLATED = {SETTLEMENT: 0.10, PLAINS: 0.55, FOREST: 0.34, PORT: 0.01}

# Static terrain codes that never change
STATIC_TERRAINS = {OCEAN, MOUNTAIN}

# Coastal death rate multiplier
COASTAL_DEATH_MULTIPLIER = 1.3

# Forest colonization rate multiplier
FOREST_COLONIZATION_MULTIPLIER = 0.5


class BirthDeathSimulator:
    """Monte Carlo birth-death simulator for settlement dynamics."""

    def __init__(self, death_rate: float, expansion_rate: float):
        """
        Args:
            death_rate: Annual probability that a settlement dies (becomes ruin).
            expansion_rate: Annual probability that a settlement expands into
                an adjacent plains/empty cell.
        """
        self.death_rate = death_rate
        self.expansion_rate = expansion_rate

    def run(
        self,
        initial_grid: np.ndarray,
        n_years: int = 50,
        n_simulations: int = 1000,
        seed: int | None = None,
    ) -> np.ndarray:
        """Run multiple simulations, return averaged probability distribution.

        Args:
            initial_grid: (H, W) terrain grid with integer terrain codes.
            n_years: Number of years to simulate.
            n_simulations: Number of Monte Carlo simulations.
            seed: Random seed for reproducibility.

        Returns:
            (H, W, NUM_CLASSES) probability distribution over terrain classes.
        """
        h, w = initial_grid.shape
        rng = np.random.default_rng(seed)

        # Precompute static mask — these cells never change
        static_mask = np.isin(initial_grid, list(STATIC_TERRAINS))

        # Precompute ocean adjacency for each cell (for port validation and
        # coastal death rate)
        ocean_adj = self._compute_ocean_adjacency(initial_grid, h, w)

        # Accumulator for class counts
        counts = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)

        for _ in range(n_simulations):
            final_grid = self._simulate_one(
                initial_grid.copy(), n_years, h, w, rng, static_mask, ocean_adj
            )
            # Convert terrain codes to class indices and accumulate
            for r in range(h):
                for c in range(w):
                    cls = TERRAIN_TO_CLASS.get(final_grid[r, c], 0)
                    counts[r, c, cls] += 1.0

        # Normalize to probabilities
        result = counts / n_simulations
        return result

    def _simulate_one(
        self,
        grid: np.ndarray,
        n_years: int,
        h: int,
        w: int,
        rng: Generator,
        static_mask: np.ndarray,
        ocean_adj: np.ndarray,
    ) -> np.ndarray:
        """Run one simulation for n_years.

        Args:
            grid: Mutable (H, W) terrain grid.
            n_years: Number of years to simulate.
            h, w: Grid dimensions.
            rng: Numpy random generator.
            static_mask: Boolean mask of static cells (ocean, mountain).
            ocean_adj: Boolean mask of cells adjacent to ocean.

        Returns:
            Final (H, W) terrain grid after n_years.
        """
        # Track ruin ages: -1 means not a ruin
        ruin_age = np.full((h, w), -1, dtype=np.int8)

        # Initialize ruin_age for any existing ruins in the initial grid
        ruin_cells = grid == RUIN
        ruin_age[ruin_cells] = 0

        for _ in range(n_years):
            grid, ruin_age = self._step(grid, ruin_age, h, w, rng, static_mask, ocean_adj)

        return grid

    def _step(
        self,
        grid: np.ndarray,
        ruin_age: np.ndarray,
        h: int,
        w: int,
        rng: Generator,
        static_mask: np.ndarray,
        ocean_adj: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance the grid by one year."""
        new_grid = grid.copy()
        new_ruin_age = ruin_age.copy()

        # Phase 1: Resolve ruins that have aged 1 year
        self._resolve_ruins(new_grid, new_ruin_age, h, w, rng, ocean_adj, grid)

        # Phase 2: Kill settlements (they become ruins)
        self._kill_settlements(new_grid, new_ruin_age, h, w, rng, ocean_adj)

        # Phase 3: Expand settlements into adjacent cells
        self._expand_settlements(new_grid, h, w, rng, static_mask, ocean_adj, grid)

        return new_grid, new_ruin_age

    def _resolve_ruins(
        self,
        grid: np.ndarray,
        ruin_age: np.ndarray,
        h: int,
        w: int,
        rng: Generator,
        ocean_adj: np.ndarray,
        old_grid: np.ndarray,
    ) -> None:
        """Resolve ruins that have been around for 1 year."""
        for r in range(h):
            for c in range(w):
                if ruin_age[r, c] < 0:
                    continue
                # Ruin was created last step (age 0) — now resolve it
                if ruin_age[r, c] >= 0:
                    # Check proximity to thriving settlements
                    near_thriving = self._has_settlement_nearby(old_grid, r, c, h, w, radius=4)
                    probs = RUIN_NEAR if near_thriving else RUIN_ISOLATED

                    terrain_options = list(probs.keys())
                    terrain_probs = list(probs.values())

                    # Check ocean adjacency for port validity
                    if not ocean_adj[r, c]:
                        # Cannot be a port — redistribute port probability
                        port_idx = terrain_options.index(PORT)
                        port_prob = terrain_probs[port_idx]
                        terrain_probs[port_idx] = 0.0
                        # Redistribute proportionally to remaining
                        remaining_sum = sum(terrain_probs)
                        if remaining_sum > 0:
                            terrain_probs = [p / remaining_sum for p in terrain_probs]

                    chosen = rng.choice(terrain_options, p=terrain_probs)
                    grid[r, c] = chosen
                    ruin_age[r, c] = -1

    def _kill_settlements(
        self,
        grid: np.ndarray,
        ruin_age: np.ndarray,
        h: int,
        w: int,
        rng: Generator,
        ocean_adj: np.ndarray,
    ) -> None:
        """Kill settlements with probability death_rate (higher for coastal)."""
        for r in range(h):
            for c in range(w):
                if grid[r, c] not in (SETTLEMENT, PORT):
                    continue
                rate = self.death_rate
                if ocean_adj[r, c]:
                    rate *= COASTAL_DEATH_MULTIPLIER
                rate = min(rate, 1.0)
                if rng.random() < rate:
                    grid[r, c] = RUIN
                    ruin_age[r, c] = 0

    def _expand_settlements(
        self,
        grid: np.ndarray,
        h: int,
        w: int,
        rng: Generator,
        static_mask: np.ndarray,
        ocean_adj: np.ndarray,
        old_grid: np.ndarray,
    ) -> None:
        """Expand settlements into adjacent colonizable cells."""
        # Find all current settlements/ports in the old grid (before this step's changes)
        # to avoid expanding from newly created settlements
        expansion_sources = []
        for r in range(h):
            for c in range(w):
                if old_grid[r, c] in (SETTLEMENT, PORT):
                    expansion_sources.append((r, c))

        for r, c in expansion_sources:
            for dr, dc in DIRS8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    target = grid[nr, nc]
                    if target in (PLAINS, EMPTY):
                        if rng.random() < self.expansion_rate:
                            grid[nr, nc] = SETTLEMENT
                    elif target == FOREST:
                        if rng.random() < self.expansion_rate * FOREST_COLONIZATION_MULTIPLIER:
                            grid[nr, nc] = SETTLEMENT

    def _has_settlement_nearby(
        self,
        grid: np.ndarray,
        r: int,
        c: int,
        h: int,
        w: int,
        radius: int = 4,
    ) -> bool:
        """Check if any settlement or port exists within Chebyshev distance."""
        r_min = max(0, r - radius)
        r_max = min(h, r + radius + 1)
        c_min = max(0, c - radius)
        c_max = min(w, c + radius + 1)
        patch = grid[r_min:r_max, c_min:c_max]
        return bool(np.any((patch == SETTLEMENT) | (patch == PORT)))

    @staticmethod
    def _compute_ocean_adjacency(grid: np.ndarray, h: int, w: int) -> np.ndarray:
        """Precompute boolean mask: True if cell has at least one ocean neighbor."""
        ocean_adj = np.zeros((h, w), dtype=bool)
        for r in range(h):
            for c in range(w):
                for dr, dc in DIRS8:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == OCEAN:
                        ocean_adj[r, c] = True
                        break
        return ocean_adj


def calibrate(
    initial_grid: np.ndarray,
    observed_stats: dict,
    n_sims_per_combo: int = 50,
    grid_size: int = 15,
    n_years: int = 50,
    seed: int = 42,
) -> tuple[float, float]:
    """Grid search for best (death_rate, expansion_rate) matching observed stats.

    Args:
        initial_grid: (H, W) initial terrain grid.
        observed_stats: Dict with 'death_rate' and 'expansion_rate' targets.
        n_sims_per_combo: Number of simulations per parameter combination.
        grid_size: Number of points in each parameter dimension.
        n_years: Number of years per simulation.
        seed: Random seed.

    Returns:
        (best_death_rate, best_expansion_rate) tuple.
    """
    death_rates = np.linspace(0.02, 0.20, grid_size)
    expansion_rates = np.linspace(0.001, 0.05, grid_size)

    target_death = observed_stats["death_rate"]
    target_expansion = observed_stats["expansion_rate"]

    h, w = initial_grid.shape

    # Count initial settlements
    initial_settlements = np.sum(
        (initial_grid == SETTLEMENT) | (initial_grid == PORT)
    )

    best_score = float("inf")
    best_params = (death_rates[0], expansion_rates[0])
    rng = np.random.default_rng(seed)

    for d_rate in death_rates:
        for g_rate in expansion_rates:
            sim = BirthDeathSimulator(death_rate=d_rate, expansion_rate=g_rate)
            total_deaths = 0
            total_expansions = 0

            for _ in range(n_sims_per_combo):
                grid = initial_grid.copy()
                ocean_adj = BirthDeathSimulator._compute_ocean_adjacency(grid, h, w)
                static_mask = np.isin(grid, list(STATIC_TERRAINS))

                # Run one year to measure rates
                old_settlements = set()
                for r in range(h):
                    for c in range(w):
                        if grid[r, c] in (SETTLEMENT, PORT):
                            old_settlements.add((r, c))

                sim_obj = BirthDeathSimulator(death_rate=d_rate, expansion_rate=g_rate)
                new_grid = sim_obj._simulate_one(
                    grid.copy(), 1, h, w, rng, static_mask, ocean_adj
                )

                # Count deaths (cells that were settlement/port and are no longer)
                deaths = 0
                expansions = 0
                for r in range(h):
                    for c in range(w):
                        old_is_settlement = grid[r, c] in (SETTLEMENT, PORT)
                        new_is_settlement = new_grid[r, c] in (SETTLEMENT, PORT)
                        if old_is_settlement and not new_is_settlement:
                            deaths += 1
                        if not old_is_settlement and new_is_settlement:
                            expansions += 1

                if initial_settlements > 0:
                    total_deaths += deaths / initial_settlements
                # Count colonizable cells for expansion rate
                colonizable = np.sum(
                    (grid == PLAINS) | (grid == EMPTY) | (grid == FOREST)
                )
                if colonizable > 0:
                    total_expansions += expansions / max(1, len(old_settlements))

            avg_death_rate = total_deaths / n_sims_per_combo
            avg_expansion_rate = total_expansions / n_sims_per_combo

            # Score: sum of squared relative errors
            score = (
                (avg_death_rate - target_death) ** 2
                + (avg_expansion_rate - target_expansion) ** 2
            )

            if score < best_score:
                best_score = score
                best_params = (d_rate, g_rate)

    return best_params
