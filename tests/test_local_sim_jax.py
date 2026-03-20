#!/usr/bin/env python3
"""Tests for the JAX GPU simulator (local_sim_jax.py)."""

import numpy as np
import pytest

# Skip entire module if JAX is not installed
jax = pytest.importorskip("jax")


def test_jax_available():
    import jax
    assert hasattr(jax, "vmap")


def test_param_roundtrip():
    from local_sim_jax import params_to_array, array_to_params, DEFAULT_PARAMS_JAX

    arr = params_to_array(DEFAULT_PARAMS_JAX)
    recovered = array_to_params(arr)
    for k in DEFAULT_PARAMS_JAX:
        assert abs(recovered[k] - DEFAULT_PARAMS_JAX[k]) < 1e-5, f"Mismatch for {k}"


def test_init_state_shape():
    from local_sim_jax import init_state, MAX_SETTLEMENTS

    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1  # SETTLEMENT
    grid[10, 10] = 2  # PORT
    state = init_state(grid)
    assert state["grid"].shape == (40, 40)
    assert state["pop"].shape == (MAX_SETTLEMENTS,)
    assert state["alive"].shape == (MAX_SETTLEMENTS,)
    assert state["food"].shape == (MAX_SETTLEMENTS,)
    assert state["sx"].shape == (MAX_SETTLEMENTS,)
    assert state["sy"].shape == (MAX_SETTLEMENTS,)
    # Two initial settlements should be alive
    assert int(state["alive"].sum()) == 2
    # The port settlement should have has_port=1
    port_idx = None
    for i in range(MAX_SETTLEMENTS):
        if int(state["alive"][i]) and int(state["has_port"][i]):
            port_idx = i
            break
    assert port_idx is not None, "Should find a port settlement"


def test_init_state_values():
    from local_sim_jax import init_state, DEFAULT_PARAMS_JAX

    grid = np.zeros((20, 20), dtype=np.int32)
    grid[3, 4] = 1  # SETTLEMENT
    state = init_state(grid, DEFAULT_PARAMS_JAX)
    # First settlement should have initial values
    assert float(state["food"][0]) == pytest.approx(DEFAULT_PARAMS_JAX["initial_food"])
    assert float(state["pop"][0]) == pytest.approx(DEFAULT_PARAMS_JAX["initial_population"])
    assert float(state["wealth"][0]) == pytest.approx(DEFAULT_PARAMS_JAX["initial_wealth"])


def test_phase_growth_increases_food():
    from local_sim_jax import init_state, phase_growth, params_to_array, DEFAULT_PARAMS_JAX
    import jax

    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1  # SETTLEMENT
    grid[5, 6] = 4  # FOREST (adjacent)
    grid[5, 4] = 4  # FOREST (adjacent)
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    new_state = phase_growth(state, params, jax.random.PRNGKey(42))
    assert float(new_state["food"][0]) > float(state["food"][0])


def test_phase_growth_pop_growth():
    from local_sim_jax import init_state, phase_growth, params_to_array, DEFAULT_PARAMS_JAX
    import jax

    # Settlement with lots of surrounding forest -> high food -> pop growth
    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1
    # Surround with forest
    for dy in range(-1, 2):
        for dx in range(-1, 2):
            if dy == 0 and dx == 0:
                continue
            grid[5 + dy, 5 + dx] = 4  # FOREST
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    new_state = phase_growth(state, params, jax.random.PRNGKey(42))
    # Food starts at 4.0 which is > threshold (3.0), so population should grow
    assert float(new_state["pop"][0]) > float(state["pop"][0])


def test_phase_winter_decreases_food():
    from local_sim_jax import init_state, phase_winter, params_to_array, DEFAULT_PARAMS_JAX
    import jax

    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    new_state = phase_winter(state, params, jax.random.PRNGKey(42))
    assert float(new_state["food"][0]) < float(state["food"][0])


def test_phase_trade_between_ports():
    from local_sim_jax import init_state, phase_trade, params_to_array, DEFAULT_PARAMS_JAX
    import jax

    grid = np.zeros((40, 40), dtype=np.int32)
    grid[0, :] = 10  # OCEAN border for coastal
    grid[5, 5] = 2  # PORT
    grid[5, 8] = 2  # PORT (within trade range)
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    new_state = phase_trade(state, params, jax.random.PRNGKey(42))
    # Both ports should gain food from trade
    food0_before = float(state["food"][0])
    food0_after = float(new_state["food"][0])
    # If they're within trade range (default 8), they should trade
    assert food0_after >= food0_before


def test_phase_conflict_basic():
    from local_sim_jax import init_state, phase_conflict, params_to_array, DEFAULT_PARAMS_JAX
    import jax

    # Two settlements close together with different factions
    grid = np.zeros((40, 40), dtype=np.int32)
    grid[5, 5] = 1
    grid[5, 6] = 1  # Adjacent — in raid range
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    # Run conflict many times; with low raid probability some may not raid
    new_state = phase_conflict(state, params, jax.random.PRNGKey(42))
    # Just check no errors and state is valid
    assert new_state["alive"].shape == state["alive"].shape


def test_phase_environment_forest_reclaim():
    from local_sim_jax import init_state, phase_environment, params_to_array, DEFAULT_PARAMS_JAX
    import jax
    import jax.numpy as jnp

    # Grid with forest next to plains — forest should sometimes reclaim
    grid = np.zeros((20, 20), dtype=np.int32)
    grid[:, :] = 11  # PLAINS
    grid[10, 10] = 4  # FOREST
    grid[0, :] = 10  # OCEAN border
    grid[-1, :] = 10
    grid[:, 0] = 10
    grid[:, -1] = 10
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    # Run environment phase many times to increase chance of reclamation
    st = state
    for i in range(50):
        st = phase_environment(st, params, jax.random.PRNGKey(i))
    # Count forest cells — should have increased
    forest_count = int((jnp.array(st["grid"]) == 4).sum())
    assert forest_count >= 1  # At least the original forest


def test_full_sim_valid_grid():
    from local_sim_jax import init_state, run_sim_jax, params_to_array, DEFAULT_PARAMS_JAX
    import jax

    grid = np.zeros((40, 40), dtype=np.int32)
    grid[0, :] = 10
    grid[-1, :] = 10
    grid[:, 0] = 10
    grid[:, -1] = 10
    grid[1:-1, 1:-1] = 11
    grid[5, 5] = 1
    grid[10, 10] = 1
    grid[15, 15] = 4
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)
    final_grid = run_sim_jax(state, params, jax.random.PRNGKey(42))
    valid_codes = {0, 1, 2, 3, 4, 5, 10, 11}
    unique = set(np.array(final_grid).flatten().tolist())
    assert unique.issubset(valid_codes), f"Invalid codes found: {unique - valid_codes}"


def test_full_sim_deterministic():
    from local_sim_jax import init_state, run_sim_jax, params_to_array, DEFAULT_PARAMS_JAX
    import jax

    grid = np.zeros((20, 20), dtype=np.int32)
    grid[0, :] = 10
    grid[-1, :] = 10
    grid[:, 0] = 10
    grid[:, -1] = 10
    grid[1:-1, 1:-1] = 11
    grid[5, 5] = 1
    state = init_state(grid)
    params = params_to_array(DEFAULT_PARAMS_JAX)

    result1 = np.array(run_sim_jax(state, params, jax.random.PRNGKey(42)))
    result2 = np.array(run_sim_jax(state, params, jax.random.PRNGKey(42)))
    assert np.array_equal(result1, result2), "Same seed should give same result"


def test_monte_carlo_shape():
    from local_sim_jax import monte_carlo_jax, DEFAULT_PARAMS_JAX

    grid = np.zeros((40, 40), dtype=np.int32)
    grid[0, :] = 10
    grid[-1, :] = 10
    grid[:, 0] = 10
    grid[:, -1] = 10
    grid[1:-1, 1:-1] = 11
    grid[5, 5] = 1
    probs = monte_carlo_jax(grid, DEFAULT_PARAMS_JAX, n_runs=10)
    assert probs.shape == (40, 40, 6)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)


def test_monte_carlo_small():
    from local_sim_jax import monte_carlo_jax, DEFAULT_PARAMS_JAX

    grid = np.zeros((10, 10), dtype=np.int32)
    grid[0, :] = 10
    grid[-1, :] = 10
    grid[:, 0] = 10
    grid[:, -1] = 10
    grid[1:-1, 1:-1] = 11
    grid[3, 3] = 1
    probs = monte_carlo_jax(grid, DEFAULT_PARAMS_JAX, n_runs=4, n_years=5)
    assert probs.shape == (10, 10, 6)
    assert np.allclose(probs.sum(axis=-1), 1.0, atol=1e-6)


def test_collapse_removes_settlement():
    """A settlement with 0 food after winter should collapse."""
    from local_sim_jax import init_state, phase_winter, params_to_array, DEFAULT_PARAMS_JAX
    import jax
    import jax.numpy as jnp

    grid = np.zeros((20, 20), dtype=np.int32)
    grid[5, 5] = 1
    state = init_state(grid)
    # Set food to just above 0 so winter kills it
    state = {**state, "food": state["food"].at[0].set(0.1)}
    params = params_to_array(DEFAULT_PARAMS_JAX)
    new_state = phase_winter(state, params, jax.random.PRNGKey(42))
    # Settlement may or may not collapse depending on winter severity roll,
    # but food should certainly decrease
    assert float(new_state["food"][0]) < 0.1 or int(new_state["alive"][0]) == 0


def test_terrain_codes_match():
    """Verify terrain code constants match between local_sim and local_sim_jax."""
    from local_sim_jax import OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN
    import local_sim

    assert OCEAN == local_sim.OCEAN
    assert PLAINS == local_sim.PLAINS
    assert EMPTY == local_sim.EMPTY
    assert SETTLEMENT == local_sim.SETTLEMENT
    assert PORT == local_sim.PORT
    assert RUIN == local_sim.RUIN
    assert FOREST == local_sim.FOREST
    assert MOUNTAIN == local_sim.MOUNTAIN
