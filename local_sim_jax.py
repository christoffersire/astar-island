#!/usr/bin/env python3
"""JAX-accelerated Norse civilization simulator.

A port of local_sim.py that uses static-shape arrays so that
jax.vmap can run 10 000+ simulations in parallel on GPU.
"""

import numpy as np

try:
    import jax
    import jax.numpy as jnp
    from jax import lax, random
    JAX_AVAILABLE = True
except ImportError:
    JAX_AVAILABLE = False

# ── Terrain codes (must match local_sim.py) ──────────────────────────────────
OCEAN      = 10
PLAINS     = 11
EMPTY      = 0
SETTLEMENT = 1
PORT       = 2
RUIN       = 3
FOREST     = 4
MOUNTAIN   = 5

MAX_SETTLEMENTS = 200

# ── Default parameters (identical to local_sim.py) ───────────────────────────
DEFAULT_PARAMS_JAX = {
    "food_per_forest": 0.8,
    "food_per_plains": 0.3,
    "initial_food": 4.0,
    "initial_wealth": 2.0,
    "initial_population": 10.0,
    "initial_defense": 1.0,
    "initial_tech": 0.0,
    "population_growth_food_threshold": 3.0,
    "population_growth_rate": 0.05,
    "expansion_food_threshold": 4.0,
    "expansion_prob": 0.10,
    "port_wealth_threshold": 3.0,
    "longship_wealth_threshold": 6.0,
    "longship_range": 4,
    "raid_prob_base": 0.05,
    "raid_food_threshold": 1.5,
    "raid_desperation_bonus": 0.08,
    "raid_loot_fraction": 0.15,
    "collapse_threshold": 0.0,
    "dispersal_fraction": 0.5,
    "trade_range": 8,
    "trade_food_gain": 0.5,
    "trade_wealth_gain": 0.3,
    "tech_diffusion_rate": 0.05,
    "winter_food_loss_base": 0.7,
    "winter_severity_std": 0.2,
    "reclaim_prob": 0.06,
    "rebuild_prob": 0.08,
    "rebuild_food_threshold": 3.0,
    "port_restore_prob": 0.05,
    "ruin_decay_prob": 0.08,
    "collapse_to_plains_prob": 0.30,
    "collapse_to_forest_prob": 0.15,
    "expansion_range": 2,
    "base_population": 10.0,
    "global_stress_prob": 0.0,
    "global_stress_severity": 0.5,
}

# Ordered list of parameter names — defines the index for the flat array
_PARAM_NAMES = sorted(DEFAULT_PARAMS_JAX.keys())
_PARAM_INDEX = {name: i for i, name in enumerate(_PARAM_NAMES)}


# ── Parameter conversion ─────────────────────────────────────────────────────
def params_to_array(d):
    """Convert a parameter dict to a flat JAX array (sorted by key name)."""
    arr = np.array([float(d[k]) for k in _PARAM_NAMES], dtype=np.float32)
    if JAX_AVAILABLE:
        return jnp.array(arr)
    return arr


def array_to_params(arr):
    """Convert a flat parameter array back to a dict."""
    if JAX_AVAILABLE:
        arr = np.array(arr)
    return {k: float(arr[i]) for i, k in enumerate(_PARAM_NAMES)}


def _p(params, name):
    """Look up a named parameter from the flat array."""
    return params[_PARAM_INDEX[name]]


# ── 8-direction offsets for neighbor operations ──────────────────────────────
# (dy, dx) for all 8 neighbors
_OFFSETS_8 = np.array([
    [-1, -1], [-1, 0], [-1, 1],
    [0, -1],           [0, 1],
    [1, -1],  [1, 0],  [1, 1],
], dtype=np.int32)


# ── State initialization ─────────────────────────────────────────────────────
def init_state(grid_np, params_dict=None):
    """Convert a numpy grid into a JAX state dict with fixed-size settlement arrays.

    Parameters
    ----------
    grid_np : ndarray of shape (H, W) with integer terrain codes
    params_dict : optional parameter dict; defaults to DEFAULT_PARAMS_JAX

    Returns
    -------
    dict of JAX arrays representing the full simulation state
    """
    if not JAX_AVAILABLE:
        raise ImportError("JAX is not installed")

    if params_dict is None:
        params_dict = DEFAULT_PARAMS_JAX

    grid_np = np.asarray(grid_np, dtype=np.int32)
    H, W = grid_np.shape

    # Find initial settlements/ports
    mask = (grid_np == SETTLEMENT) | (grid_np == PORT)
    ys, xs = np.where(mask)
    n_initial = len(xs)
    assert n_initial <= MAX_SETTLEMENTS, (
        f"Initial grid has {n_initial} settlements, exceeds MAX_SETTLEMENTS={MAX_SETTLEMENTS}"
    )

    # Fixed-size settlement arrays (MAX_SETTLEMENTS,)
    sx = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    sy = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    pop = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    food = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    wealth = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    defense = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    tech = np.zeros(MAX_SETTLEMENTS, dtype=np.float32)
    has_port = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    has_longship = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    faction = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)
    alive = np.zeros(MAX_SETTLEMENTS, dtype=np.int32)

    for i in range(n_initial):
        sx[i] = xs[i]
        sy[i] = ys[i]
        pop[i] = params_dict["initial_population"]
        food[i] = params_dict["initial_food"]
        wealth[i] = params_dict["initial_wealth"]
        defense[i] = params_dict["initial_defense"]
        tech[i] = params_dict["initial_tech"]
        has_port[i] = int(grid_np[ys[i], xs[i]] == PORT)
        has_longship[i] = 0
        faction[i] = i
        alive[i] = 1

    state = {
        "grid": jnp.array(grid_np),
        "sx": jnp.array(sx),
        "sy": jnp.array(sy),
        "pop": jnp.array(pop),
        "food": jnp.array(food),
        "wealth": jnp.array(wealth),
        "defense": jnp.array(defense),
        "tech": jnp.array(tech),
        "has_port": jnp.array(has_port),
        "has_longship": jnp.array(has_longship),
        "faction": jnp.array(faction),
        "alive": jnp.array(alive),
        "n_settlements": jnp.int32(n_initial),
        "offsets": jnp.array(_OFFSETS_8),
    }
    return state


# ── Helper: count adjacent terrain of a given type ───────────────────────────
def _count_adjacent(grid, sx, sy, terrain_code, offsets):
    """For each settlement, count how many of its 8 neighbors match terrain_code."""
    H, W = grid.shape
    # sx, sy shape: (N,)
    # offsets shape: (8, 2)  — (dy, dx)
    # Compute neighbor positions for all settlements: (N, 8)
    ny = sy[:, None] + offsets[None, :, 0]  # (N, 8)
    nx = sx[:, None] + offsets[None, :, 1]  # (N, 8)

    # Clamp to grid bounds (out-of-bounds neighbors will be clamped and won't
    # match non-border terrain in practice since borders are typically ocean)
    ny = jnp.clip(ny, 0, H - 1)
    nx = jnp.clip(nx, 0, W - 1)

    # Look up terrain at each neighbor
    neighbor_terrain = grid[ny, nx]  # (N, 8)
    return (neighbor_terrain == terrain_code).sum(axis=1).astype(jnp.float32)


def _is_coastal_vec(grid, sx, sy, offsets):
    """Vectorised: returns (N,) bool — True if any 8-neighbor is OCEAN."""
    H, W = grid.shape
    ny = sy[:, None] + offsets[None, :, 0]
    nx = sx[:, None] + offsets[None, :, 1]
    ny = jnp.clip(ny, 0, H - 1)
    nx = jnp.clip(nx, 0, W - 1)
    neighbor_terrain = grid[ny, nx]
    return (neighbor_terrain == OCEAN).any(axis=1)


# ── Collapse helper ──────────────────────────────────────────────────────────
def _collapse_settlement(state, params, idx, key):
    """Mark settlement idx as dead and update grid cell.

    Returns updated state dict.
    """
    key1, key2 = random.split(key)

    grid = state["grid"]
    sx = state["sx"][idx]
    sy = state["sy"][idx]
    offsets = state["offsets"]

    # Count adjacent forest for forest_boost
    H, W = grid.shape
    ny = sy + offsets[:, 0]
    nx = sx + offsets[:, 1]
    ny = jnp.clip(ny, 0, H - 1)
    nx = jnp.clip(nx, 0, W - 1)
    adj_forest = (grid[ny, nx] == FOREST).sum().astype(jnp.float32)
    forest_boost = adj_forest * 0.05

    collapse_to_forest_prob = _p(params, "collapse_to_forest_prob")
    collapse_to_plains_prob = _p(params, "collapse_to_plains_prob")

    roll = random.uniform(key1)
    new_cell = jnp.where(
        roll < collapse_to_forest_prob + forest_boost,
        FOREST,
        jnp.where(
            roll < collapse_to_forest_prob + forest_boost + collapse_to_plains_prob,
            PLAINS,
            RUIN,
        ),
    )

    grid = grid.at[sy, sx].set(new_cell)

    # Dispersal: distribute population fraction to same-faction alive settlements
    dispersal_frac = _p(params, "dispersal_fraction")
    my_faction = state["faction"][idx]
    my_pop = state["pop"][idx]
    same_faction_alive = (
        (state["faction"] == my_faction)
        & (state["alive"].astype(jnp.bool_))
        & (jnp.arange(MAX_SETTLEMENTS) != idx)
    )
    n_friendly = same_faction_alive.sum().astype(jnp.float32)
    per_friendly = jnp.where(
        n_friendly > 0,
        my_pop * dispersal_frac / n_friendly,
        0.0,
    )
    pop = state["pop"] + same_faction_alive.astype(jnp.float32) * per_friendly

    # Mark dead
    alive = state["alive"].at[idx].set(0)
    pop = pop.at[idx].set(0.0)
    food = state["food"].at[idx].set(0.0)
    wealth = state["wealth"].at[idx].set(0.0)

    return {
        **state,
        "grid": grid,
        "alive": alive,
        "pop": pop,
        "food": food,
        "wealth": wealth,
    }


# ── Phase 1: Growth ─────────────────────────────────────────────────────────
def phase_growth(state, params, key):
    """Produce food, grow population, develop ports/longships, found new settlements."""
    key_exp, key_slot = random.split(key)
    grid = state["grid"]
    offsets = state["offsets"]
    alive_mask = state["alive"].astype(jnp.bool_)
    alive_f = state["alive"].astype(jnp.float32)

    # Food from adjacent terrain (vectorised over all settlement slots)
    forest_count = _count_adjacent(grid, state["sx"], state["sy"], FOREST, offsets)
    # For plains: count PLAINS and EMPTY
    plains_count = _count_adjacent(grid, state["sx"], state["sy"], PLAINS, offsets)
    empty_count = _count_adjacent(grid, state["sx"], state["sy"], EMPTY, offsets)
    buildable_count = plains_count + empty_count

    food_gain = (
        forest_count * _p(params, "food_per_forest")
        + buildable_count * _p(params, "food_per_plains")
    )
    # Only alive settlements gain food
    food = state["food"] + food_gain * alive_f

    # Population growth
    pop_threshold = _p(params, "population_growth_food_threshold")
    growth_rate = _p(params, "population_growth_rate")
    growing = alive_mask & (food > pop_threshold)
    pop = jnp.where(growing, state["pop"] * (1 + growth_rate), state["pop"])

    # Wealth from tech
    wealth = state["wealth"] + 0.05 * state["tech"] * alive_f

    # Port development: coastal + wealthy enough + not already port
    coastal = _is_coastal_vec(grid, state["sx"], state["sy"], offsets)
    port_thresh = _p(params, "port_wealth_threshold")
    new_port_mask = (
        alive_mask
        & (~state["has_port"].astype(jnp.bool_))
        & (wealth >= port_thresh)
        & coastal
    )
    has_port = jnp.where(new_port_mask, 1, state["has_port"])

    # Update grid for new ports
    # We need to set grid cells for newly ported settlements
    def _set_port_cell(grid_acc, i):
        should_set = new_port_mask[i]
        new_grid = grid_acc.at[state["sy"][i], state["sx"][i]].set(
            jnp.where(should_set, PORT, grid_acc[state["sy"][i], state["sx"][i]])
        )
        return new_grid, None

    grid, _ = lax.scan(_set_port_cell, grid, jnp.arange(MAX_SETTLEMENTS))

    # Longship development
    longship_thresh = _p(params, "longship_wealth_threshold")
    new_longship_mask = alive_mask & (~state["has_longship"].astype(jnp.bool_)) & (wealth >= longship_thresh)
    has_longship = jnp.where(new_longship_mask, 1, state["has_longship"])

    # -- Expansion: found a new settlement --
    # For each alive settlement, check if it can expand
    exp_food_thresh = _p(params, "expansion_food_threshold")
    exp_prob = _p(params, "expansion_prob")
    exp_range = _p(params, "expansion_range").astype(jnp.int32)

    # Generate random keys for each settlement
    keys_exp = random.split(key_exp, MAX_SETTLEMENTS)

    # Process expansions sequentially via lax.scan to handle grid mutations
    # and new settlement slot allocation
    init_carry = {
        "grid": grid,
        "sx": state["sx"],
        "sy": state["sy"],
        "pop": pop,
        "food": food,
        "wealth": wealth,
        "defense": state["defense"],
        "tech": state["tech"],
        "has_port": has_port,
        "has_longship": has_longship,
        "faction": state["faction"],
        "alive": state["alive"],
        "n_settlements": state["n_settlements"],
    }

    def _try_expand(carry, idx):
        """Try to expand settlement at index idx."""
        k = keys_exp[idx]
        k1, k2, k3 = random.split(k, 3)

        is_alive = carry["alive"][idx].astype(jnp.bool_)
        has_enough_food = carry["food"][idx] > exp_food_thresh
        roll = random.uniform(k1)
        wants_expand = roll < exp_prob

        should_expand = is_alive & has_enough_food & wants_expand

        # Find candidate cells in expansion_range
        # Build a flat list of all offsets in range (max (2*R+1)^2 - 1 = 24 for R=2)
        # We precompute for max range and mask out
        cx = carry["sx"][idx]
        cy = carry["sy"][idx]
        H, W = carry["grid"].shape

        # Generate all candidate offsets up to range 4 (max possible)
        max_r = 4
        size = (2 * max_r + 1) ** 2
        dy_all = jnp.repeat(jnp.arange(-max_r, max_r + 1), 2 * max_r + 1)
        dx_all = jnp.tile(jnp.arange(-max_r, max_r + 1), 2 * max_r + 1)

        # Filter: within exp_range, not (0,0), and within grid bounds
        in_range = (jnp.abs(dy_all) <= exp_range) & (jnp.abs(dx_all) <= exp_range)
        not_center = (dy_all != 0) | (dx_all != 0)

        ny_all = cy + dy_all
        nx_all = cx + dx_all
        in_bounds = (ny_all >= 0) & (ny_all < H) & (nx_all >= 0) & (nx_all < W)

        # Clamp for safe indexing
        ny_safe = jnp.clip(ny_all, 0, H - 1)
        nx_safe = jnp.clip(nx_all, 0, W - 1)
        terrain = carry["grid"][ny_safe, nx_safe]

        # Buildable: PLAINS, EMPTY, or FOREST
        is_buildable = (terrain == PLAINS) | (terrain == EMPTY) | (terrain == FOREST)
        valid = in_range & not_center & in_bounds & is_buildable

        n_candidates = valid.sum()

        # Pick a random candidate using k2
        # Use Gumbel trick: assign -inf to invalid, random to valid, take argmax
        noise = random.uniform(k2, shape=(size,))
        score = jnp.where(valid, noise, -1.0)
        chosen_idx = jnp.argmax(score)

        target_y = ny_safe[chosen_idx]
        target_x = nx_safe[chosen_idx]

        # Find first dead slot for new settlement
        # n_settlements points to next available; but also search for dead slots
        dead_slots = (carry["alive"] == 0)
        # Use argmax to find first True (first dead slot)
        first_dead = jnp.argmax(dead_slots)
        has_slot = dead_slots.any()

        do_expand = should_expand & (n_candidates > 0) & has_slot

        # New settlement properties
        parent_pop = carry["pop"][idx]
        parent_food = carry["food"][idx]
        parent_wealth = carry["wealth"][idx]
        parent_tech = carry["tech"][idx]
        parent_faction = carry["faction"][idx]

        new_pop = parent_pop * 0.3
        new_food = parent_food * 0.3
        new_wealth = parent_wealth * 0.2
        new_defense = _p(params, "initial_defense")
        new_tech = parent_tech * 0.8

        # Conditionally update
        slot = first_dead

        new_grid = jnp.where(
            do_expand,
            carry["grid"].at[target_y, target_x].set(SETTLEMENT),
            carry["grid"],
        )

        new_sx = jnp.where(do_expand, carry["sx"].at[slot].set(target_x), carry["sx"])
        new_sy = jnp.where(do_expand, carry["sy"].at[slot].set(target_y), carry["sy"])
        new_alive = jnp.where(do_expand, carry["alive"].at[slot].set(1), carry["alive"])
        new_faction_arr = jnp.where(do_expand, carry["faction"].at[slot].set(parent_faction), carry["faction"])

        new_pop_arr = jnp.where(
            do_expand,
            carry["pop"].at[slot].set(new_pop).at[idx].set(parent_pop * 0.7),  # parent keeps 70%
            carry["pop"],
        )
        # Fix: if expanding, parent pop was updated to *0.7 in new_pop_arr but we
        # set the child to 0.3*original. However we need parent_pop*0.7 not
        # the already-modified array. Since we set it directly, this is fine.

        new_food_arr = jnp.where(
            do_expand,
            carry["food"].at[slot].set(new_food).at[idx].set(parent_food * 0.7),
            carry["food"],
        )
        new_wealth_arr = jnp.where(
            do_expand,
            carry["wealth"].at[slot].set(new_wealth).at[idx].set(parent_wealth * 0.8),
            carry["wealth"],
        )
        new_defense_arr = jnp.where(
            do_expand,
            carry["defense"].at[slot].set(new_defense),
            carry["defense"],
        )
        new_tech_arr = jnp.where(
            do_expand,
            carry["tech"].at[slot].set(new_tech),
            carry["tech"],
        )
        new_has_port_arr = jnp.where(
            do_expand,
            carry["has_port"].at[slot].set(0),
            carry["has_port"],
        )
        new_has_longship_arr = jnp.where(
            do_expand,
            carry["has_longship"].at[slot].set(0),
            carry["has_longship"],
        )

        new_n = jnp.where(do_expand, carry["n_settlements"] + 1, carry["n_settlements"])

        new_carry = {
            "grid": new_grid,
            "sx": new_sx,
            "sy": new_sy,
            "pop": new_pop_arr,
            "food": new_food_arr,
            "wealth": new_wealth_arr,
            "defense": new_defense_arr,
            "tech": new_tech_arr,
            "has_port": new_has_port_arr,
            "has_longship": new_has_longship_arr,
            "faction": new_faction_arr,
            "alive": new_alive,
            "n_settlements": new_n,
        }
        return new_carry, None

    final_carry, _ = lax.scan(_try_expand, init_carry, jnp.arange(MAX_SETTLEMENTS))

    return {
        **state,
        "grid": final_carry["grid"],
        "sx": final_carry["sx"],
        "sy": final_carry["sy"],
        "pop": final_carry["pop"],
        "food": final_carry["food"],
        "wealth": final_carry["wealth"],
        "defense": final_carry["defense"],
        "tech": final_carry["tech"],
        "has_port": final_carry["has_port"],
        "has_longship": final_carry["has_longship"],
        "faction": final_carry["faction"],
        "alive": final_carry["alive"],
        "n_settlements": final_carry["n_settlements"],
    }


# ── Phase 2: Conflict ───────────────────────────────────────────────────────
def phase_conflict(state, params, key):
    """Raids between settlements. Each alive settlement may raid a neighbor."""
    keys = random.split(key, MAX_SETTLEMENTS + 1)
    key_collapse = keys[0]
    keys_raid = keys[1:]

    alive_mask = state["alive"].astype(jnp.bool_)
    sx = state["sx"]
    sy = state["sy"]

    # Chebyshev distance matrix (MAX_SETTLEMENTS x MAX_SETTLEMENTS)
    dist = jnp.maximum(
        jnp.abs(sx[:, None] - sx[None, :]),
        jnp.abs(sy[:, None] - sy[None, :]),
    )  # (N, N)

    raid_range_base = 1.0
    longship_range = _p(params, "longship_range")
    # Per-settlement raid range
    per_range = raid_range_base + state["has_longship"].astype(jnp.float32) * longship_range  # (N,)

    # Raid probability
    raid_prob_base = _p(params, "raid_prob_base")
    raid_food_thresh = _p(params, "raid_food_threshold")
    desperation_bonus = _p(params, "raid_desperation_bonus")
    desperate = state["food"] < raid_food_thresh
    raid_prob = raid_prob_base + desperate.astype(jnp.float32) * desperation_bonus  # (N,)

    loot_frac = _p(params, "raid_loot_fraction")
    collapse_thresh = _p(params, "collapse_threshold")

    # Process raids sequentially to handle food/wealth mutations correctly
    def _do_raid(carry, idx):
        food_c, wealth_c, alive_c, grid_c, pop_c = carry
        k = keys_raid[idx]
        k1, k2, k3 = random.split(k, 3)

        is_alive = alive_c[idx].astype(jnp.bool_)
        roll = random.uniform(k1)
        wants_raid = roll < raid_prob[idx]

        my_range = per_range[idx]

        # Potential targets: alive, in range, different index
        in_range_mask = dist[idx] <= my_range
        diff_idx = jnp.arange(MAX_SETTLEMENTS) != idx
        target_mask = alive_c.astype(jnp.bool_) & in_range_mask & diff_idx

        # Prefer different faction
        diff_faction = state["faction"] != state["faction"][idx]
        enemy_mask = target_mask & diff_faction
        # Fall back to any target if no enemies
        has_enemies = enemy_mask.any()
        final_mask = jnp.where(has_enemies, enemy_mask, target_mask)

        has_target = final_mask.any()

        # Pick random target using Gumbel trick
        noise = random.uniform(k2, shape=(MAX_SETTLEMENTS,))
        score = jnp.where(final_mask, noise, -1.0)
        target_idx = jnp.argmax(score)

        do_raid = is_alive & wants_raid & has_target

        # Compute loot
        target_food = food_c[target_idx]
        target_wealth = wealth_c[target_idx]
        loot_food = target_food * loot_frac
        loot_wealth = target_wealth * loot_frac

        # Apply loot
        new_food = jnp.where(do_raid, food_c.at[idx].add(loot_food).at[target_idx].add(-loot_food), food_c)
        new_wealth = jnp.where(do_raid, wealth_c.at[idx].add(loot_wealth).at[target_idx].add(-loot_wealth), wealth_c)

        # Check collapse of target
        target_food_after = new_food[target_idx]
        target_alive = alive_c[target_idx].astype(jnp.bool_)
        should_collapse = do_raid & target_alive & (target_food_after < collapse_thresh)

        # Collapse: mark dead, update grid
        # Simplified collapse: becomes RUIN (full collapse logic in a helper would
        # require another key split, so we inline a simplified version)
        k4, k5 = random.split(k3)
        collapse_roll = random.uniform(k4)

        # Count adjacent forest to target
        offsets = state["offsets"]
        H, W = grid_c.shape
        tny = jnp.clip(sy[target_idx] + offsets[:, 0], 0, H - 1)
        tnx = jnp.clip(sx[target_idx] + offsets[:, 1], 0, W - 1)
        adj_forest = (grid_c[tny, tnx] == FOREST).sum().astype(jnp.float32)
        forest_boost = adj_forest * 0.05

        collapse_to_forest_p = _p(params, "collapse_to_forest_prob")
        collapse_to_plains_p = _p(params, "collapse_to_plains_prob")

        new_cell = jnp.where(
            collapse_roll < collapse_to_forest_p + forest_boost,
            FOREST,
            jnp.where(
                collapse_roll < collapse_to_forest_p + forest_boost + collapse_to_plains_p,
                PLAINS,
                RUIN,
            ),
        ).astype(jnp.int32)

        new_grid = jnp.where(
            should_collapse,
            grid_c.at[sy[target_idx], sx[target_idx]].set(new_cell),
            grid_c,
        )

        # Dispersal of collapsed settlement
        dispersal_frac = _p(params, "dispersal_fraction")
        target_faction = state["faction"][target_idx]
        target_pop = pop_c[target_idx]
        same_faction = (state["faction"] == target_faction) & alive_c.astype(jnp.bool_) & (jnp.arange(MAX_SETTLEMENTS) != target_idx)
        n_friendly = same_faction.sum().astype(jnp.float32)
        per_friendly = jnp.where(n_friendly > 0, target_pop * dispersal_frac / n_friendly, 0.0)
        new_pop = jnp.where(
            should_collapse,
            pop_c + same_faction.astype(jnp.float32) * per_friendly,
            pop_c,
        )
        new_pop = jnp.where(should_collapse, new_pop.at[target_idx].set(0.0), new_pop)

        new_alive = jnp.where(should_collapse, alive_c.at[target_idx].set(0), alive_c)
        new_food2 = jnp.where(should_collapse, new_food.at[target_idx].set(0.0), new_food)
        new_wealth2 = jnp.where(should_collapse, new_wealth.at[target_idx].set(0.0), new_wealth)

        return (new_food2, new_wealth2, new_alive, new_grid, new_pop), None

    (food_f, wealth_f, alive_f, grid_f, pop_f), _ = lax.scan(
        _do_raid,
        (state["food"], state["wealth"], state["alive"], state["grid"], state["pop"]),
        jnp.arange(MAX_SETTLEMENTS),
    )

    return {
        **state,
        "food": food_f,
        "wealth": wealth_f,
        "alive": alive_f,
        "grid": grid_f,
        "pop": pop_f,
    }


# ── Phase 3: Trade ──────────────────────────────────────────────────────────
def phase_trade(state, params, key):
    """Port-to-port trade: generate wealth/food and diffuse tech."""
    alive_mask = state["alive"].astype(jnp.bool_)
    port_mask = state["has_port"].astype(jnp.bool_) & alive_mask  # (N,)

    sx = state["sx"]
    sy = state["sy"]

    # Chebyshev distance
    dist = jnp.maximum(
        jnp.abs(sx[:, None] - sx[None, :]),
        jnp.abs(sy[:, None] - sy[None, :]),
    )

    trade_range = _p(params, "trade_range")
    trade_food = _p(params, "trade_food_gain")
    trade_wealth = _p(params, "trade_wealth_gain")
    tech_diff_rate = _p(params, "tech_diffusion_rate")

    # Trade pairs: both are ports, within range, and i < j to avoid double counting
    i_idx = jnp.arange(MAX_SETTLEMENTS)
    pair_mask = (
        port_mask[:, None] & port_mask[None, :]
        & (dist <= trade_range)
        & (i_idx[:, None] < i_idx[None, :])
    )  # (N, N), True where (i,j) is a valid trade pair

    # Count how many trade partners each settlement has
    # Each pair (i,j) contributes to both i and j
    n_partners_as_lower = pair_mask.sum(axis=1).astype(jnp.float32)  # times i is the lower index
    n_partners_as_upper = pair_mask.sum(axis=0).astype(jnp.float32)  # times i is the upper index
    n_partners = n_partners_as_lower + n_partners_as_upper

    # Food and wealth gains
    food = state["food"] + n_partners * trade_food
    wealth = state["wealth"] + n_partners * trade_wealth

    # Tech diffusion: for each pair, tech moves toward the max
    # We process tech diffusion across all pairs
    # For each settlement, the effective tech gain depends on max tech among partners
    # Approximate: use the max tech across all trade partners
    tech = state["tech"]

    # For tech diffusion, we iterate pairs. Since pair_mask is a matrix,
    # we can compute it as a matrix operation:
    # For each settlement i, find max tech among its trade partners
    # trade partner of i: pair_mask[i, j] (j > i) or pair_mask[j, i] (j < i)
    partner_of = pair_mask | pair_mask.T  # symmetric partner mask
    # Set non-partner tech to -inf for max computation
    partner_tech = jnp.where(partner_of, tech[None, :], -jnp.inf)
    max_partner_tech = partner_tech.max(axis=1)  # (N,)
    has_partner = partner_of.any(axis=1)

    # Tech diffusion: move toward max partner tech
    tech_gain = jnp.where(
        has_partner,
        (max_partner_tech - tech) * tech_diff_rate,
        0.0,
    )
    tech = tech + tech_gain

    return {
        **state,
        "food": food,
        "wealth": wealth,
        "tech": tech,
    }


# ── Phase 4: Winter ─────────────────────────────────────────────────────────
def phase_winter(state, params, key):
    """Winter food loss and starvation collapse."""
    key_sev, key_collapse = random.split(key)
    alive_mask = state["alive"].astype(jnp.bool_)

    # Random winter severity per settlement
    severity_raw = 1.0 + random.normal(key_sev, shape=(MAX_SETTLEMENTS,)) * _p(params, "winter_severity_std")
    severity = jnp.maximum(severity_raw, 0.0)

    # Population-scaled food consumption
    base_pop = _p(params, "base_population")
    pop_factor = jnp.maximum(1.0, state["pop"] / base_pop)
    food_consumed = _p(params, "winter_food_loss_base") * severity * pop_factor

    food = state["food"] - food_consumed * alive_mask.astype(jnp.float32)

    # Collapse settlements that are below threshold
    collapse_thresh = _p(params, "collapse_threshold")
    should_collapse = alive_mask & (food < collapse_thresh)

    # Process collapses sequentially
    keys_col = random.split(key_collapse, MAX_SETTLEMENTS)

    def _do_collapse(carry, idx):
        food_c, alive_c, grid_c, pop_c, wealth_c = carry
        k = keys_col[idx]
        k1, k2 = random.split(k)

        do_collapse = should_collapse[idx]

        # Collapse cell update
        offsets = state["offsets"]
        H, W = grid_c.shape
        tny = jnp.clip(state["sy"][idx] + offsets[:, 0], 0, H - 1)
        tnx = jnp.clip(state["sx"][idx] + offsets[:, 1], 0, W - 1)
        adj_forest = (grid_c[tny, tnx] == FOREST).sum().astype(jnp.float32)
        forest_boost = adj_forest * 0.05

        collapse_to_forest_p = _p(params, "collapse_to_forest_prob")
        collapse_to_plains_p = _p(params, "collapse_to_plains_prob")
        roll = random.uniform(k1)

        new_cell = jnp.where(
            roll < collapse_to_forest_p + forest_boost,
            FOREST,
            jnp.where(
                roll < collapse_to_forest_p + forest_boost + collapse_to_plains_p,
                PLAINS,
                RUIN,
            ),
        ).astype(jnp.int32)

        new_grid = jnp.where(
            do_collapse,
            grid_c.at[state["sy"][idx], state["sx"][idx]].set(new_cell),
            grid_c,
        )

        # Dispersal
        dispersal_frac = _p(params, "dispersal_fraction")
        my_faction = state["faction"][idx]
        my_pop = pop_c[idx]
        same_faction = (
            (state["faction"] == my_faction)
            & alive_c.astype(jnp.bool_)
            & (jnp.arange(MAX_SETTLEMENTS) != idx)
        )
        n_friendly = same_faction.sum().astype(jnp.float32)
        per_friendly = jnp.where(n_friendly > 0, my_pop * dispersal_frac / n_friendly, 0.0)

        new_pop = jnp.where(
            do_collapse,
            pop_c + same_faction.astype(jnp.float32) * per_friendly,
            pop_c,
        )
        new_pop = jnp.where(do_collapse, new_pop.at[idx].set(0.0), new_pop)
        new_alive = jnp.where(do_collapse, alive_c.at[idx].set(0), alive_c)
        new_food = jnp.where(do_collapse, food_c.at[idx].set(0.0), food_c)
        new_wealth = jnp.where(do_collapse, wealth_c.at[idx].set(0.0), wealth_c)

        return (new_food, new_alive, new_grid, new_pop, new_wealth), None

    (food_f, alive_f, grid_f, pop_f, wealth_f), _ = lax.scan(
        _do_collapse,
        (food, state["alive"], state["grid"], state["pop"], state["wealth"]),
        jnp.arange(MAX_SETTLEMENTS),
    )

    return {
        **state,
        "food": food_f,
        "alive": alive_f,
        "grid": grid_f,
        "pop": pop_f,
        "wealth": wealth_f,
    }


# ── Phase 5: Environment ────────────────────────────────────────────────────
def phase_environment(state, params, key):
    """Forest reclamation, ruin decay, ruin rebuilding, coastal port restoration.

    Uses vectorised grid operations rather than per-cell Python loops.
    """
    key_reclaim, key_rebuild, key_port, key_ruin, key_forest, key_collapse_env = random.split(key, 6)

    grid = state["grid"]
    H, W = grid.shape
    offsets = state["offsets"]  # (8, 2)
    alive_mask = state["alive"].astype(jnp.bool_)

    # ── Precompute neighbor info for the entire grid ──
    # For each cell (y, x), check if any of its 8 neighbors is FOREST
    # Use shifted grids
    def _has_neighbor_type(grid, terrain_code):
        """Returns (H, W) bool: True if any 8-neighbor equals terrain_code."""
        result = jnp.zeros((H, W), dtype=jnp.bool_)
        for d in range(8):
            dy, dx = int(_OFFSETS_8[d, 0]), int(_OFFSETS_8[d, 1])
            shifted = jnp.roll(jnp.roll(grid, -dy, axis=0), -dx, axis=1)
            match = shifted == terrain_code
            # Mask out wrapped edges
            if dy == -1:
                match = match.at[H - 1, :].set(False)
            elif dy == 1:
                match = match.at[0, :].set(False)
            if dx == -1:
                match = match.at[:, W - 1].set(False)
            elif dx == 1:
                match = match.at[:, 0].set(False)
            result = result | match
        return result

    def _has_neighbor_ocean(grid):
        """Returns (H, W) bool: True if any 8-neighbor is OCEAN."""
        return _has_neighbor_type(grid, OCEAN)

    # Check if any 8-neighbor has a thriving alive settlement
    # Build a grid of "has thriving neighbor settlement"
    # First, create a grid marking alive settlement positions with food > rebuild threshold
    alive_food = state["food"] * alive_mask.astype(jnp.float32)
    rebuild_food_thresh = _p(params, "rebuild_food_threshold")
    thriving = alive_mask & (state["food"] > rebuild_food_thresh)

    # Mark thriving positions on grid
    thriving_grid = jnp.zeros((H, W), dtype=jnp.bool_)
    # Scatter thriving settlements onto grid
    thriving_grid = thriving_grid.at[state["sy"], state["sx"]].set(
        thriving_grid[state["sy"], state["sx"]] | thriving
    )

    def _has_thriving_neighbor(thriving_grid):
        """Returns (H, W) bool: True if any 8-neighbor is a thriving settlement."""
        result = jnp.zeros((H, W), dtype=jnp.bool_)
        for d in range(8):
            dy, dx = int(_OFFSETS_8[d, 0]), int(_OFFSETS_8[d, 1])
            shifted = jnp.roll(jnp.roll(thriving_grid, -dy, axis=0), -dx, axis=1)
            if dy == -1:
                shifted = shifted.at[H - 1, :].set(False)
            elif dy == 1:
                shifted = shifted.at[0, :].set(False)
            if dx == -1:
                shifted = shifted.at[:, W - 1].set(False)
            elif dx == 1:
                shifted = shifted.at[:, 0].set(False)
            result = result | shifted
        return result

    has_adj_forest = _has_neighbor_type(grid, FOREST)
    has_adj_ocean = _has_neighbor_ocean(grid)
    has_thriving_nbr = _has_thriving_neighbor(thriving_grid)

    # Random rolls for all cells
    roll_rebuild = random.uniform(key_rebuild, shape=(H, W))
    roll_port = random.uniform(key_port, shape=(H, W))
    roll_reclaim = random.uniform(key_reclaim, shape=(H, W))
    roll_ruin_decay = random.uniform(key_ruin, shape=(H, W))
    roll_forest = random.uniform(key_forest, shape=(H, W))

    rebuild_prob = _p(params, "rebuild_prob")
    port_restore_prob = _p(params, "port_restore_prob")
    reclaim_prob = _p(params, "reclaim_prob")
    ruin_decay_prob = _p(params, "ruin_decay_prob")

    is_ruin = grid == RUIN
    is_buildable = (grid == PLAINS) | (grid == EMPTY)

    # ── Ruin processing (priority: rebuild > port restore > forest reclaim > decay)
    ruin_rebuild = is_ruin & has_thriving_nbr & (roll_rebuild < rebuild_prob)
    ruin_remaining = is_ruin & ~ruin_rebuild

    ruin_to_port = ruin_remaining & has_adj_ocean & (roll_port < port_restore_prob)
    ruin_remaining2 = ruin_remaining & ~ruin_to_port

    ruin_to_forest = ruin_remaining2 & has_adj_forest & (roll_reclaim < reclaim_prob)
    ruin_remaining3 = ruin_remaining2 & ~ruin_to_forest

    ruin_to_plains = ruin_remaining3 & (roll_ruin_decay < ruin_decay_prob)

    # ── Buildable processing: forest reclamation
    buildable_to_forest = is_buildable & has_adj_forest & (roll_forest < reclaim_prob)

    # Apply grid changes (priority encoded in order)
    new_grid = grid
    new_grid = jnp.where(ruin_rebuild, SETTLEMENT, new_grid)
    new_grid = jnp.where(ruin_to_port, PORT, new_grid)
    new_grid = jnp.where(ruin_to_forest, FOREST, new_grid)
    new_grid = jnp.where(ruin_to_plains, PLAINS, new_grid)
    new_grid = jnp.where(buildable_to_forest, FOREST, new_grid)

    # ── Create new settlements from rebuilt ruins and restored ports ──
    # We need to add settlement entries for rebuilt ruins and port restorations
    # Gather positions of rebuilt ruins
    rebuild_ys, rebuild_xs = jnp.where(ruin_rebuild, size=MAX_SETTLEMENTS, fill_value=-1)
    port_ys, port_xs = jnp.where(ruin_to_port, size=MAX_SETTLEMENTS, fill_value=-1)

    # For rebuilt settlements, find the faction of the nearest thriving neighbor
    # Simplified: assign new unique factions
    def _add_new_settlements(carry, idx):
        """Add rebuilt ruin settlements."""
        (sx, sy, pop, food, wealth, defense, tech,
         has_port_arr, has_longship_arr, faction_arr, alive_arr, n_set, grid_c) = carry

        ry = rebuild_ys[idx]
        rx = rebuild_xs[idx]
        valid = (ry >= 0) & (rx >= 0)

        # Find first dead slot
        dead_mask = alive_arr == 0
        slot = jnp.argmax(dead_mask)
        has_slot = dead_mask.any()

        do_add = valid & has_slot

        # Find a neighboring thriving settlement for faction assignment
        # Check all alive settlements to find one that's thriving and adjacent
        dist_to_rebuild = jnp.maximum(jnp.abs(sx - rx), jnp.abs(sy - ry))
        thriving_near = thriving & (dist_to_rebuild <= 1)
        # Pick first thriving neighbor
        neighbor_idx = jnp.argmax(thriving_near.astype(jnp.int32))
        has_neighbor = thriving_near.any()
        parent_faction = jnp.where(has_neighbor, faction_arr[neighbor_idx], n_set)
        parent_tech = jnp.where(has_neighbor, tech[neighbor_idx], 0.0)

        new_sx = jnp.where(do_add, sx.at[slot].set(rx), sx)
        new_sy = jnp.where(do_add, sy.at[slot].set(ry), sy)
        new_pop = jnp.where(do_add, pop.at[slot].set(_p(params, "initial_population") * 0.3), pop)
        new_food = jnp.where(do_add, food.at[slot].set(_p(params, "initial_food")), food)
        new_wealth = jnp.where(do_add, wealth.at[slot].set(_p(params, "initial_wealth") * 0.5), wealth)
        new_defense = jnp.where(do_add, defense.at[slot].set(_p(params, "initial_defense")), defense)
        new_tech = jnp.where(do_add, tech.at[slot].set(parent_tech * 0.5), tech)
        new_has_port = jnp.where(do_add, has_port_arr.at[slot].set(0), has_port_arr)
        new_has_longship = jnp.where(do_add, has_longship_arr.at[slot].set(0), has_longship_arr)
        new_faction = jnp.where(do_add, faction_arr.at[slot].set(parent_faction), faction_arr)
        new_alive = jnp.where(do_add, alive_arr.at[slot].set(1), alive_arr)
        new_n = jnp.where(do_add, n_set + 1, n_set)

        return (new_sx, new_sy, new_pop, new_food, new_wealth, new_defense, new_tech,
                new_has_port, new_has_longship, new_faction, new_alive, new_n, grid_c), None

    init_carry_rebuild = (
        state["sx"], state["sy"], state["pop"], state["food"], state["wealth"],
        state["defense"], state["tech"], state["has_port"], state["has_longship"],
        state["faction"], state["alive"], state["n_settlements"], new_grid,
    )

    (sx_r, sy_r, pop_r, food_r, wealth_r, defense_r, tech_r,
     has_port_r, has_longship_r, faction_r, alive_r, n_r, grid_r), _ = lax.scan(
        _add_new_settlements, init_carry_rebuild, jnp.arange(MAX_SETTLEMENTS),
    )

    # Add port restorations
    def _add_port_settlements(carry, idx):
        """Add settlements from coastal ruin -> port restoration."""
        (sx, sy, pop, food, wealth, defense, tech,
         has_port_arr, has_longship_arr, faction_arr, alive_arr, n_set, grid_c) = carry

        py = port_ys[idx]
        px = port_xs[idx]
        valid = (py >= 0) & (px >= 0)

        dead_mask = alive_arr == 0
        slot = jnp.argmax(dead_mask)
        has_slot = dead_mask.any()

        do_add = valid & has_slot

        new_sx = jnp.where(do_add, sx.at[slot].set(px), sx)
        new_sy = jnp.where(do_add, sy.at[slot].set(py), sy)
        new_pop = jnp.where(do_add, pop.at[slot].set(_p(params, "initial_population") * 0.5), pop)
        new_food = jnp.where(do_add, food.at[slot].set(_p(params, "initial_food")), food)
        new_wealth = jnp.where(do_add, wealth.at[slot].set(_p(params, "initial_wealth")), wealth)
        new_defense = jnp.where(do_add, defense.at[slot].set(_p(params, "initial_defense")), defense)
        new_tech = jnp.where(do_add, tech.at[slot].set(0.0), tech)
        new_has_port = jnp.where(do_add, has_port_arr.at[slot].set(1), has_port_arr)
        new_has_longship = jnp.where(do_add, has_longship_arr.at[slot].set(0), has_longship_arr)
        new_faction = jnp.where(do_add, faction_arr.at[slot].set(n_set), faction_arr)
        new_alive = jnp.where(do_add, alive_arr.at[slot].set(1), alive_arr)
        new_n = jnp.where(do_add, n_set + 1, n_set)

        return (new_sx, new_sy, new_pop, new_food, new_wealth, new_defense, new_tech,
                new_has_port, new_has_longship, new_faction, new_alive, new_n, grid_c), None

    init_carry_port = (
        sx_r, sy_r, pop_r, food_r, wealth_r, defense_r, tech_r,
        has_port_r, has_longship_r, faction_r, alive_r, n_r, grid_r,
    )

    (sx_f, sy_f, pop_f, food_f, wealth_f, defense_f, tech_f,
     has_port_f, has_longship_f, faction_f, alive_f, n_f, grid_f), _ = lax.scan(
        _add_port_settlements, init_carry_port, jnp.arange(MAX_SETTLEMENTS),
    )

    return {
        **state,
        "grid": grid_f,
        "sx": sx_f,
        "sy": sy_f,
        "pop": pop_f,
        "food": food_f,
        "wealth": wealth_f,
        "defense": defense_f,
        "tech": tech_f,
        "has_port": has_port_f,
        "has_longship": has_longship_f,
        "faction": faction_f,
        "alive": alive_f,
        "n_settlements": n_f,
    }


# ── Global stress event ─────────────────────────────────────────────────────
def _apply_global_stress(state, params, key):
    """Apply a global stress event (disease, famine) to all alive settlements."""
    key1, key2 = random.split(key)
    alive_mask = state["alive"].astype(jnp.bool_)
    stress_prob = _p(params, "global_stress_prob")
    stress_sev = _p(params, "global_stress_severity")

    roll = random.uniform(key1)
    do_stress = (stress_prob > 0) & (roll < stress_prob)

    food = jnp.where(
        do_stress & alive_mask,
        state["food"] * (1.0 - stress_sev),
        state["food"],
    )
    pop = jnp.where(
        do_stress & alive_mask,
        state["pop"] * (1.0 - stress_sev * 0.5),
        state["pop"],
    )

    # Check for collapses after stress
    collapse_thresh = _p(params, "collapse_threshold")
    should_collapse = do_stress & alive_mask & (food < collapse_thresh)

    keys_col = random.split(key2, MAX_SETTLEMENTS)

    def _do_stress_collapse(carry, idx):
        food_c, alive_c, grid_c, pop_c, wealth_c = carry
        k = keys_col[idx]
        k1, _ = random.split(k)

        do_collapse = should_collapse[idx]

        offsets = state["offsets"]
        H, W = grid_c.shape
        tny = jnp.clip(state["sy"][idx] + offsets[:, 0], 0, H - 1)
        tnx = jnp.clip(state["sx"][idx] + offsets[:, 1], 0, W - 1)
        adj_forest = (grid_c[tny, tnx] == FOREST).sum().astype(jnp.float32)
        forest_boost = adj_forest * 0.05

        collapse_to_forest_p = _p(params, "collapse_to_forest_prob")
        collapse_to_plains_p = _p(params, "collapse_to_plains_prob")
        collapse_roll = random.uniform(k1)

        new_cell = jnp.where(
            collapse_roll < collapse_to_forest_p + forest_boost,
            FOREST,
            jnp.where(
                collapse_roll < collapse_to_forest_p + forest_boost + collapse_to_plains_p,
                PLAINS,
                RUIN,
            ),
        ).astype(jnp.int32)

        new_grid = jnp.where(
            do_collapse,
            grid_c.at[state["sy"][idx], state["sx"][idx]].set(new_cell),
            grid_c,
        )

        dispersal_frac = _p(params, "dispersal_fraction")
        my_faction = state["faction"][idx]
        my_pop = pop_c[idx]
        same_faction = (
            (state["faction"] == my_faction)
            & alive_c.astype(jnp.bool_)
            & (jnp.arange(MAX_SETTLEMENTS) != idx)
        )
        n_friendly = same_faction.sum().astype(jnp.float32)
        per_friendly = jnp.where(n_friendly > 0, my_pop * dispersal_frac / n_friendly, 0.0)

        new_pop = jnp.where(do_collapse, pop_c + same_faction.astype(jnp.float32) * per_friendly, pop_c)
        new_pop = jnp.where(do_collapse, new_pop.at[idx].set(0.0), new_pop)
        new_alive = jnp.where(do_collapse, alive_c.at[idx].set(0), alive_c)
        new_food = jnp.where(do_collapse, food_c.at[idx].set(0.0), food_c)
        new_wealth = jnp.where(do_collapse, wealth_c.at[idx].set(0.0), wealth_c)

        return (new_food, new_alive, new_grid, new_pop, new_wealth), None

    (food_f, alive_f, grid_f, pop_f, wealth_f), _ = lax.scan(
        _do_stress_collapse,
        (food, state["alive"], state["grid"], pop, state["wealth"]),
        jnp.arange(MAX_SETTLEMENTS),
    )

    return {
        **state,
        "food": food_f,
        "pop": pop_f,
        "alive": alive_f,
        "grid": grid_f,
        "wealth": wealth_f,
    }


# ── Simulation runner ────────────────────────────────────────────────────────
def run_sim_jax(state, params, key, n_years=50):
    """Run one full simulation (50 years x 5 phases). Returns final grid.

    Uses jax.lax.scan for the year loop to keep everything JIT-compilable.
    """
    def _one_year(carry, year_key):
        st = carry
        k1, k2, k3, k4, k5, k6 = random.split(year_key, 6)

        st = phase_growth(st, params, k1)
        st = phase_conflict(st, params, k2)
        st = phase_trade(st, params, k3)
        st = phase_winter(st, params, k4)
        st = _apply_global_stress(st, params, k5)
        st = phase_environment(st, params, k6)

        # Prune dead settlements: we don't actually remove them from the array,
        # they just have alive=0. This is fine for fixed-size arrays.
        return st, None

    keys = random.split(key, n_years)
    final_state, _ = lax.scan(_one_year, state, keys)
    return final_state["grid"]


# ── Map cell value to 6-class index (vectorised) ────────────────────────────
def _map_to_class_grid(grid):
    """Map terrain codes to 6-class indices:
    0 = EMPTY/OCEAN/PLAINS, 1 = SETTLEMENT, 2 = PORT, 3 = RUIN, 4 = FOREST, 5 = MOUNTAIN
    """
    cls = jnp.zeros_like(grid)
    cls = jnp.where(grid == SETTLEMENT, 1, cls)
    cls = jnp.where(grid == PORT, 2, cls)
    cls = jnp.where(grid == RUIN, 3, cls)
    cls = jnp.where(grid == FOREST, 4, cls)
    cls = jnp.where(grid == MOUNTAIN, 5, cls)
    return cls


# ── Batched Monte Carlo ─────────────────────────────────────────────────────
def monte_carlo_jax(grid_np, params_dict=None, n_runs=10000, key=None, n_years=50):
    """Run n_runs simulations in parallel using vmap. Returns probability tensor (H, W, 6).

    Parameters
    ----------
    grid_np : ndarray of shape (H, W) with terrain codes
    params_dict : parameter dict; defaults to DEFAULT_PARAMS_JAX
    n_runs : number of parallel simulations
    key : JAX PRNGKey; if None, uses key(0)
    n_years : simulation length in years

    Returns
    -------
    probs : ndarray of shape (H, W, 6) — probability of each cell class
    """
    if not JAX_AVAILABLE:
        raise ImportError("JAX is not installed")

    if params_dict is None:
        params_dict = DEFAULT_PARAMS_JAX
    if key is None:
        key = random.PRNGKey(0)

    params = params_to_array(params_dict)
    state = init_state(grid_np, params_dict)

    keys = random.split(key, n_runs)

    # vmap over random keys — state and params are shared (broadcasted)
    def _single_run(run_key):
        return run_sim_jax(state, params, run_key, n_years=n_years)

    # Run batched simulations
    all_grids = jax.vmap(_single_run)(keys)  # (n_runs, H, W)

    # Convert to class indices
    all_classes = jax.vmap(_map_to_class_grid)(all_grids)  # (n_runs, H, W)

    # Count occurrences of each class
    H, W = grid_np.shape
    counts = jnp.zeros((H, W, 6), dtype=jnp.float32)
    for c in range(6):
        counts = counts.at[:, :, c].set((all_classes == c).sum(axis=0).astype(jnp.float32))

    # Normalize to probabilities
    total = counts.sum(axis=-1, keepdims=True)
    probs = jnp.where(total > 0, counts / total, 1.0 / 6.0)

    return np.array(probs)


# ── Smoke test ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if not JAX_AVAILABLE:
        print("JAX not installed — cannot run smoke test")
    else:
        print("Running JAX smoke test...")
        grid = np.zeros((40, 40), dtype=np.int32)
        grid[0, :] = OCEAN
        grid[-1, :] = OCEAN
        grid[:, 0] = OCEAN
        grid[:, -1] = OCEAN
        grid[1:-1, 1:-1] = PLAINS
        grid[5, 5] = SETTLEMENT
        grid[10, 10] = SETTLEMENT
        grid[3, 5] = FOREST
        grid[4, 5] = FOREST

        params = params_to_array(DEFAULT_PARAMS_JAX)
        state = init_state(grid, DEFAULT_PARAMS_JAX)
        final_grid = run_sim_jax(state, params, random.PRNGKey(42))
        final_np = np.array(final_grid)
        n_sett = (final_np == SETTLEMENT).sum()
        n_port = (final_np == PORT).sum()
        n_ruin = (final_np == RUIN).sum()
        print(f"Final grid: {n_sett} settlements, {n_port} ports, {n_ruin} ruins")
        print("Smoke test passed.")
