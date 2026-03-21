import numpy as np
from simulation.birth_death_sim import BirthDeathSimulator, calibrate


def _make_simple_grid():
    """5x5 grid with 2 settlements, 1 forest, rest ocean."""
    grid = np.full((5, 5), 10, dtype=int)  # ocean
    grid[2, 2] = 1   # settlement
    grid[2, 3] = 1   # settlement
    grid[2, 1] = 4   # forest
    grid[1, 2] = 11  # plains
    grid[3, 2] = 11  # plains
    return grid


def test_simulator_returns_correct_shape():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.10, expansion_rate=0.01)
    result = sim.run(grid, n_years=50, n_simulations=100)
    assert result.shape == (5, 5, 6), f"Expected (5,5,6), got {result.shape}"


def test_distributions_sum_to_one():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.10, expansion_rate=0.01)
    result = sim.run(grid, n_years=50, n_simulations=100)
    sums = result.sum(axis=-1)
    np.testing.assert_allclose(sums, 1.0, atol=0.01)


def test_static_cells_are_deterministic():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.10, expansion_rate=0.01)
    result = sim.run(grid, n_years=50, n_simulations=100)
    assert result[0, 0, 0] == 1.0, "Ocean should be 100% class 0"
    assert result[4, 4, 0] == 1.0


def test_high_death_rate_kills_settlements():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.50, expansion_rate=0.001)
    result = sim.run(grid, n_years=50, n_simulations=200)
    settlement_prob = result[2, 2, 1]
    assert settlement_prob < 0.3, f"High death rate should kill settlements, got {settlement_prob}"


def test_low_death_rate_preserves_settlements():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.01, expansion_rate=0.02)
    result = sim.run(grid, n_years=50, n_simulations=200)
    settlement_prob = result[2, 2, 1]
    assert settlement_prob > 0.3, f"Low death rate should preserve some settlements, got {settlement_prob}"


def test_calibrate_returns_best_params():
    grid = _make_simple_grid()
    observed_stats = {"death_rate": 0.10, "expansion_rate": 0.005}
    best_d, best_g = calibrate(grid, observed_stats, n_sims_per_combo=20, grid_size=5)
    assert 0.02 <= best_d <= 0.20
    assert 0.001 <= best_g <= 0.05
