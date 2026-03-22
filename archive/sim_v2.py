#!/usr/bin/env python3
"""
Simulator v2 — rebuilt from replay-extracted mechanics.

Key findings from analyze_mechanics.py (2M+ observations):
- food_per_forest ≈ 0.011 (NOT 0.8)
- food_per_plains ≈ 0.009
- food_consumption ≈ 0.09 per population unit
- base_food_income ≈ 0.106
- food range is 0.0 to 1.0 (NOT 0 to 10+)
- collapse is STOCHASTIC across entire food range
- expansion: 44% plains, 40% ruins, 16% forest
- expansion: 48% dist=1, 30% dist=2, 16% dist=3, 6% dist=4
- expansion accelerates over time
- conquest is rare (4800 events vs 268k expansions)
- defense grows ~0.021/year, ranges 0.02 to 1.0
"""

from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
import numpy as np

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5

IMPASSABLE = frozenset({OCEAN, MOUNTAIN})
EXPANDABLE = frozenset({PLAINS, EMPTY, RUIN, FOREST})  # ruins are major expansion targets!

W, H = 40, 40
NUM_CLASSES = 6

_DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

# ── Extracted parameters ─────────────────────────────────────────────────────
# These come directly from regression on 2M+ observations
PARAMS = {
    # Food dynamics (from linear regression)
    "food_per_forest": 0.011,
    "food_per_plains": 0.009,
    "food_base_income": 0.106,
    "food_pop_consumption": 0.090,

    # Initial settlement stats (from frame 0 observations)
    "initial_pop_mean": 0.58,
    "initial_pop_std": 0.15,
    "initial_food_mean": 0.71,
    "initial_food_std": 0.15,
    "initial_wealth_mean": 0.33,
    "initial_wealth_std": 0.10,
    "initial_defense_mean": 0.23,
    "initial_defense_std": 0.05,

    # Collapse (stochastic — from survival analysis)
    # P(death) increases as food decreases
    # 48% of deaths at food ≤ 0.5, 100% at food ≤ 1.0
    "collapse_food_scale": 1.0,  # food at which P(death) = ~0.5

    # Expansion (from 268k expansion events)
    # Distance distribution: d1=48%, d2=30%, d3=16%, d4=6%
    # Terrain preference: plains=44%, ruin=40%, forest=16%
    "expansion_rate": 0.05,  # per settlement per year (calibrate)
    "expansion_dist_weights": [0.48, 0.30, 0.16, 0.06],  # dist 1-4
    "expansion_terrain_weights": {PLAINS: 0.44, RUIN: 0.40, FOREST: 0.16},

    # Conquest (from 4800 events)
    "conquest_rate": 0.002,  # per settlement pair per year (rare)

    # Defense
    "defense_growth_rate": 0.021,  # per year
    "defense_max": 1.0,

    # Port development
    "port_develop_prob": 0.01,

    # Death rate (THE hidden parameter that changes between rounds)
    # survival rounds: ~0.02, collapse rounds: ~0.08
    "base_death_rate": 0.03,

    # Environment
    "forest_reclaim_prob": 0.02,
    "ruin_decay_prob": 0.05,
}


@dataclass
class Settlement:
    x: int
    y: int
    population: float
    food: float
    wealth: float
    defense: float
    has_port: bool
    owner_id: int
    alive: bool = True


def _neighbors8(x, y, w=W, h=H):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def _is_coastal(x, y, grid, w=W, h=H):
    return any(grid[ny][nx] == OCEAN for nx, ny in _neighbors8(x, y, w, h))


def _chebyshev(x1, y1, x2, y2):
    return max(abs(x1 - x2), abs(y1 - y2))


# ── Settlement initialization ────────────────────────────────────────────────

def extract_settlements(grid, params, rng):
    settlements = []
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if cell in (SETTLEMENT, PORT):
                settlements.append(Settlement(
                    x=x, y=y,
                    population=max(0.1, rng.normal(params["initial_pop_mean"], params["initial_pop_std"])),
                    food=max(0.01, rng.normal(params["initial_food_mean"], params["initial_food_std"])),
                    wealth=max(0.01, rng.normal(params["initial_wealth_mean"], params["initial_wealth_std"])),
                    defense=max(0.01, rng.normal(params["initial_defense_mean"], params["initial_defense_std"])),
                    has_port=(cell == PORT),
                    owner_id=len(settlements),
                ))
    return settlements


# ── Phase 1: Growth ──────────────────────────────────────────────────────────

def phase_growth(grid, settlements, params, rng, w, h):
    new_settlements = []

    for s in settlements:
        if not s.alive:
            continue

        # Net food change per year (from regression on 2M observations):
        # food_change = 0.011*forests + 0.009*plains - 0.09*pop + 0.106
        # This already includes production, consumption, trade, and winter effects
        n_forests = sum(1 for nx, ny in _neighbors8(s.x, s.y, w, h) if grid[ny][nx] == FOREST)
        n_plains = sum(1 for nx, ny in _neighbors8(s.x, s.y, w, h) if grid[ny][nx] in (PLAINS, EMPTY))
        food_change = (params["food_per_forest"] * n_forests
                      + params["food_per_plains"] * n_plains
                      - params["food_pop_consumption"] * s.population
                      + params["food_base_income"])
        # Add stochasticity (from std ≈ 0.15 in the data)
        food_change += rng.normal(0, 0.05)
        s.food = max(0.0, min(1.0, s.food + food_change))

        # Population growth
        if s.food > 0.5:
            s.population *= 1.02
        elif s.food < 0.3:
            s.population *= 0.98

        # Defense grows over time
        s.defense = min(params["defense_max"],
                       s.defense + params["defense_growth_rate"])

        # Port development
        if not s.has_port and _is_coastal(s.x, s.y, grid, w, h):
            if rng.random() < params["port_develop_prob"]:
                s.has_port = True
                grid[s.y][s.x] = PORT

        # Expansion
        if rng.random() < params["expansion_rate"]:
            new_s = _try_expand(s, grid, settlements + new_settlements, params, rng, w, h)
            if new_s:
                new_settlements.append(new_s)

    settlements.extend(new_settlements)


def _try_expand(parent, grid, all_settlements, params, rng, w, h):
    """Attempt to found a new settlement near parent."""
    # Choose distance (weighted by observed distribution)
    dist_weights = params["expansion_dist_weights"]
    dist = rng.choice([1, 2, 3, 4], p=dist_weights)

    # Find candidate cells at this distance
    candidates = []
    weights = []
    terrain_w = params["expansion_terrain_weights"]
    occupied = {(s.x, s.y) for s in all_settlements if s.alive}

    for dy in range(-dist, dist + 1):
        for dx in range(-dist, dist + 1):
            if max(abs(dx), abs(dy)) != dist:
                continue  # not at the right distance
            nx, ny = parent.x + dx, parent.y + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if (nx, ny) in occupied:
                continue
            cell = grid[ny][nx]
            if cell in terrain_w:
                candidates.append((nx, ny))
                weights.append(terrain_w[cell])

    if not candidates:
        # Try closer distances
        for d in range(1, dist):
            for dy in range(-d, d + 1):
                for dx in range(-d, d + 1):
                    if max(abs(dx), abs(dy)) != d:
                        continue
                    nx, ny = parent.x + dx, parent.y + dy
                    if not (0 <= nx < w and 0 <= ny < h):
                        continue
                    if (nx, ny) in occupied:
                        continue
                    cell = grid[ny][nx]
                    if cell in terrain_w:
                        candidates.append((nx, ny))
                        weights.append(terrain_w[cell])
            if candidates:
                break

    if not candidates:
        return None

    # Weighted random selection
    weights = np.array(weights)
    weights /= weights.sum()
    idx = rng.choice(len(candidates), p=weights)
    nx, ny = candidates[idx]

    grid[ny][nx] = SETTLEMENT
    return Settlement(
        x=nx, y=ny,
        population=parent.population * 0.3,
        food=parent.food * 0.5,
        wealth=parent.wealth * 0.2,
        defense=params["initial_defense_mean"],
        has_port=False,
        owner_id=parent.owner_id,
    )


# ── Phase 2: Conflict ────────────────────────────────────────────────────────

def phase_conflict(grid, settlements, params, rng, w, h):
    alive = [s for s in settlements if s.alive]
    if len(alive) < 2:
        return

    for s in alive:
        if not s.alive:
            continue
        if rng.random() > params["conquest_rate"] * len(alive):
            continue

        # Find nearby enemy settlements
        enemies = [t for t in alive if t.alive and t is not s
                   and t.owner_id != s.owner_id
                   and _chebyshev(s.x, s.y, t.x, t.y) <= 3]
        if not enemies:
            continue

        target = enemies[rng.integers(len(enemies))]

        # Raid success based on attacker pop vs defender defense
        attack_strength = s.population
        defend_strength = target.defense * 2
        if attack_strength > defend_strength * rng.random() * 2:
            # Conquest: change ownership
            target.owner_id = s.owner_id
            target.defense *= 0.7
            target.population *= 0.85


# ── Phase 3: Trade ───────────────────────────────────────────────────────────

def phase_trade(grid, settlements, params, rng, w, h):
    ports = [s for s in settlements if s.alive and s.has_port]
    for i, s in enumerate(ports):
        for t in ports[i+1:]:
            if _chebyshev(s.x, s.y, t.x, t.y) <= 8:
                s.wealth += 0.01
                t.wealth += 0.01
                s.food = min(1.0, s.food + 0.005)
                t.food = min(1.0, t.food + 0.005)


# ── Phase 4: Winter ──────────────────────────────────────────────────────────

def phase_winter(grid, settlements, params, rng, w, h):
    # Count nearby enemies for each settlement
    alive_map = {(s.x, s.y): s for s in settlements if s.alive}

    for s in list(settlements):
        if not s.alive:
            continue

        # Death probability from replay-extracted curves:
        # Base death rate (the hidden parameter!) varies by round:
        #   survival rounds: ~0.02 at high food
        #   collapse rounds: ~0.08 at high food
        # Enemy proximity adds ~0.05-0.10 per nearby enemy
        # Low food adds significant extra risk

        base_death = params.get("base_death_rate", 0.03)

        # From replay data, death rate by food level (R1 survival):
        # food [0.0-0.1): 24%   food [0.5-0.6): 6%
        # food [0.1-0.2): 10%   food [0.7-0.8): 16% (anomaly?)
        # food [0.3-0.4): 9%    food [0.9-1.0): 2%
        # The base_death_rate IS the hidden parameter
        # Other factors scale it

        # Food factor: low food increases death
        if s.food < 0.1:
            food_factor = 4.0
        elif s.food < 0.3:
            food_factor = 2.0
        elif s.food < 0.5:
            food_factor = 1.5
        elif s.food < 0.7:
            food_factor = 1.0
        else:
            food_factor = 0.5

        # Enemy factor: from data, 0 enemies ~3%, 4 enemies ~35%
        n_enemies = 0
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = s.x + dx, s.y + dy
                if (nx, ny) in alive_map:
                    other = alive_map[(nx, ny)]
                    if other.owner_id != s.owner_id:
                        n_enemies += 1
        enemy_factor = 1.0 + n_enemies * 1.5

        # Population factor: very small settlements die easily
        pop_factor = 2.0 if s.population < 0.3 else (1.5 if s.population < 0.5 else 1.0)

        death_prob = base_death * food_factor * enemy_factor * pop_factor
        death_prob = min(death_prob, 0.8)  # cap

        if rng.random() < death_prob:
            s.alive = False
            # Determine what the cell becomes
            adj_forest = sum(1 for nx, ny in _neighbors8(s.x, s.y, w, h)
                           if grid[ny][nx] == FOREST)
            roll = rng.random()
            if adj_forest >= 2 and roll < 0.3:
                grid[s.y][s.x] = FOREST
            elif roll < 0.5:
                grid[s.y][s.x] = PLAINS
            else:
                grid[s.y][s.x] = RUIN


# ── Phase 5: Environment ────────────────────────────────────────────────────

def phase_environment(grid, settlements, params, rng, w, h):
    alive_pos = {(s.x, s.y): s for s in settlements if s.alive}

    for y in range(h):
        for x in range(w):
            cell = grid[y][x]

            if cell == RUIN:
                # Forest reclaims ruins
                if any(grid[ny][nx] == FOREST for nx, ny in _neighbors8(x, y, w, h)):
                    if rng.random() < params["forest_reclaim_prob"]:
                        grid[y][x] = FOREST
                        continue
                # Ruins decay to plains
                if rng.random() < params["ruin_decay_prob"]:
                    grid[y][x] = PLAINS

            elif cell in (PLAINS, EMPTY):
                # Forest slowly reclaims land
                if any(grid[ny][nx] == FOREST for nx, ny in _neighbors8(x, y, w, h)):
                    if rng.random() < params["forest_reclaim_prob"] * 0.5:
                        grid[y][x] = FOREST


# ── Main simulation ─────────────────────────────────────────────────────────

def run_simulation(initial_grid, params, rng_seed):
    rng = np.random.default_rng(rng_seed)
    h = len(initial_grid)
    w = len(initial_grid[0])
    grid = [list(row) for row in initial_grid]

    settlements = extract_settlements(grid, params, rng)

    for year in range(50):
        phase_growth(grid, settlements, params, rng, w, h)
        phase_conflict(grid, settlements, params, rng, w, h)
        phase_trade(grid, settlements, params, rng, w, h)
        phase_winter(grid, settlements, params, rng, w, h)
        phase_environment(grid, settlements, params, rng, w, h)
        settlements = [s for s in settlements if s.alive]

    return grid


def map_to_class(cell_value):
    if cell_value in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(cell_value, 0)


def _run_single(args):
    initial_grid, params, seed = args
    return run_simulation(initial_grid, params, rng_seed=seed)


def monte_carlo(initial_grid, params, n_runs=100, n_workers=None):
    h = len(initial_grid)
    w = len(initial_grid[0])
    counts = np.zeros((h, w, 6), dtype=np.float64)

    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)

    args = [(initial_grid, params, seed) for seed in range(n_runs)]

    if n_workers > 1 and n_runs >= 4:
        with Pool(n_workers) as pool:
            results = pool.map(_run_single, args, chunksize=max(1, n_runs // n_workers))
    else:
        results = [_run_single(a) for a in args]

    for final_grid in results:
        for y in range(h):
            for x in range(w):
                counts[y, x, map_to_class(final_grid[y][x])] += 1

    total = counts.sum(axis=-1, keepdims=True)
    prob = np.where(total > 0, counts / total, 1.0 / 6.0)
    return prob


if __name__ == "__main__":
    print("Smoke test...")
    import json
    with open("data/ground_truth_cache.json") as f:
        cache = json.load(f)
    grid = cache["rounds"][0]["seeds"][0]["initial_grid"]
    if isinstance(grid, dict):
        grid = grid["grid"]
    gt = np.array(cache["rounds"][0]["seeds"][0]["ground_truth"])

    pred = monte_carlo(grid, PARAMS, n_runs=50)
    pred = np.maximum(pred, 0.01)
    pred /= pred.sum(axis=-1, keepdims=True)

    from feature_predictor import weighted_kl_score
    score = weighted_kl_score(gt, pred)
    print(f"Score on R1 seed 0 (50 MC runs): {score:.2f}")
