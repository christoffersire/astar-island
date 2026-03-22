#!/usr/bin/env python3
"""
Simulator v4 — fitted from comprehensive replay analysis.

Key improvements over sim_v3:
- Ruin rebuilding: ~50% of ruins get rebuilt as settlements (not just forest/plains)
- Logistic death model with defense as a factor
- Food formula with per-round hidden coefficients
- Variable defense growth rate
- Variable expansion distance distribution
- Correct port development rate (~4-6%)

Hidden parameters (vary per round, detected from observations):
- base_death_rate: controls logistic intercept
- expansion_rate: settlement founding rate
- food_forest_coeff / food_plains_coeff: terrain food bonuses
- defense_growth: defense increase per year
"""

import numpy as np
from collections import defaultdict

W, H = 40, 40
NUM_CLASSES = 6
MIN_PROB = 0.01

OCEAN, PLAINS, EMPTY = 10, 11, 0
SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 1, 2, 3, 4, 5

_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def neighbors(x, y):
    for dy, dx in _DIRS8:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            yield nx, ny


def chebyshev_dist(x1, y1, x2, y2):
    return max(abs(x1 - x2), abs(y1 - y2))


# ── Constants (stable across rounds from replay analysis) ────────────────────

CONST = {
    # Ruin conversion (immediate, every ruin converts same year)
    "ruin_to_forest_frac": 0.33,  # 33% → forest, 67% → plains

    # Conquest
    "conquest_defense_ratio": 0.74,  # defender keeps 74% defense
    "conquest_pop_ratio": 0.85,      # defender keeps 85% population

    # New settlement (child) stats
    "child_pop": 0.45,
    "child_food": 0.17,
    "child_defense": 0.18,
    "child_wealth": 0.02,

    # Port development
    "port_rate": 0.045,  # ~4.5% per year if coastal

    # Trade
    "trade_range": 8,
    "trade_food": 0.005,
    "trade_wealth": 0.01,

    # Food noise
    "food_noise_std": 0.05,

    # Initial settlement stats (for new settlements from expansion)
    "init_pop_mean": 0.98,
    "init_pop_std": 0.27,
    "init_food_mean": 0.56,
    "init_food_std": 0.15,
    "init_wealth_mean": 0.30,
    "init_wealth_std": 0.11,
    "init_defense_mean": 0.41,
    "init_defense_std": 0.12,
}

# ── Default hidden parameters (median across rounds) ─────────────────────────

DEFAULT_HIDDEN = {
    # Death model (logistic): P(death) = sigmoid(intercept + food_coeff*food + pop_coeff*pop + ...)
    "death_intercept": -1.30,
    "death_food_coeff": -1.50,
    "death_pop_coeff": 0.70,
    "death_defense_coeff": -2.00,
    "death_enemies_coeff": 0.55,
    "death_wealth_coeff": -0.60,

    # Food production
    "food_base": 0.13,
    "food_forest_coeff": 0.004,
    "food_plains_coeff": 0.003,
    "food_pop_consumption": -0.09,

    # Defense
    "defense_growth": 0.020,

    # Expansion
    "expansion_rate": 0.10,
    "expansion_dist_weights": [0.65, 0.22, 0.08, 0.04, 0.01],  # dist 1-5

    # Conquest
    "conquest_rate": 0.003,
    "conquest_range": 3,
}

# ── Pre-computed regime profiles from replay analysis ────────────────────────

REGIME_PROFILES = {
    # Indexed by approximate overall death rate bucket
    # Each profile has the hidden parameters fitted from that round's replays
    "very_low_death": {  # ~5% death rate (36e581f1-like)
        "death_intercept": -1.46, "death_food_coeff": -2.89,
        "death_pop_coeff": 0.66, "death_defense_coeff": -0.81,
        "death_enemies_coeff": 0.78, "death_wealth_coeff": -0.69,
        "food_base": 0.14, "food_forest_coeff": 0.004, "food_plains_coeff": 0.004,
        "food_pop_consumption": -0.135,
        "defense_growth": 0.031, "expansion_rate": 0.081,
        "expansion_dist_weights": [0.98, 0.02, 0.00, 0.00, 0.00],
    },
    "low_death": {  # ~5-6% death rate (71451d74-like)
        "death_intercept": -1.65, "death_food_coeff": -1.27,
        "death_pop_coeff": 1.24, "death_defense_coeff": -3.88,
        "death_enemies_coeff": 0.56, "death_wealth_coeff": -0.73,
        "food_base": 0.12, "food_forest_coeff": 0.002, "food_plains_coeff": 0.001,
        "food_pop_consumption": -0.079,
        "defense_growth": 0.014, "expansion_rate": 0.089,
        "expansion_dist_weights": [0.58, 0.30, 0.10, 0.02, 0.00],
    },
    "moderate_death": {  # ~7% death rate (76909e29/fd3c92ff-like)
        "death_intercept": -1.07, "death_food_coeff": -1.48,
        "death_pop_coeff": 0.32, "death_defense_coeff": -2.05,
        "death_enemies_coeff": 0.63, "death_wealth_coeff": -0.46,
        "food_base": 0.12, "food_forest_coeff": 0.006, "food_plains_coeff": 0.004,
        "food_pop_consumption": -0.096,
        "defense_growth": 0.016, "expansion_rate": 0.104,
        "expansion_dist_weights": [0.68, 0.22, 0.07, 0.02, 0.01],
    },
    "high_death": {  # ~9% death rate (ae78003a-like)
        "death_intercept": -1.31, "death_food_coeff": -1.05,
        "death_pop_coeff": 1.08, "death_defense_coeff": -3.92,
        "death_enemies_coeff": 0.47, "death_wealth_coeff": -1.38,
        "food_base": 0.14, "food_forest_coeff": 0.008, "food_plains_coeff": 0.006,
        "food_pop_consumption": -0.096,
        "defense_growth": 0.025, "expansion_rate": 0.131,
        "expansion_dist_weights": [0.63, 0.27, 0.08, 0.01, 0.01],
    },
    "collapse": {  # ~15% death rate (f1dac9a9-like)
        "death_intercept": -0.50, "death_food_coeff": -1.50,
        "death_pop_coeff": 0.30, "death_defense_coeff": -0.50,
        "death_enemies_coeff": 0.30, "death_wealth_coeff": -0.30,
        "food_base": 0.16, "food_forest_coeff": 0.001, "food_plains_coeff": 0.000,
        "food_pop_consumption": -0.104,
        "defense_growth": 0.016, "expansion_rate": 0.102,
        "expansion_dist_weights": [0.86, 0.10, 0.04, 0.00, 0.00],
    },
}


# ── Simulation ───────────────────────────────────────────────────────────────

class Settlement:
    __slots__ = ["x", "y", "pop", "food", "wealth", "defense", "has_port",
                 "alive", "owner_id"]

    def __init__(self, x, y, pop, food, wealth, defense, has_port, owner_id):
        self.x = x
        self.y = y
        self.pop = pop
        self.food = food
        self.wealth = wealth
        self.defense = defense
        self.has_port = has_port
        self.alive = True
        self.owner_id = owner_id


def init_settlements(initial_grid, rng):
    """Initialize settlements from the grid with randomized stats."""
    settlements = []
    owner_id = 0
    for y in range(H):
        for x in range(W):
            t = initial_grid[y][x]
            if t in (SETTLEMENT, PORT):
                s = Settlement(
                    x, y,
                    pop=max(0.1, rng.normal(CONST["init_pop_mean"], CONST["init_pop_std"])),
                    food=max(0.1, rng.normal(CONST["init_food_mean"], CONST["init_food_std"])),
                    wealth=max(0.01, rng.normal(CONST["init_wealth_mean"], CONST["init_wealth_std"])),
                    defense=max(0.05, rng.normal(CONST["init_defense_mean"], CONST["init_defense_std"])),
                    has_port=(t == PORT),
                    owner_id=owner_id,
                )
                settlements.append(s)
                owner_id += 1
    return settlements, owner_id


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def simulate_one(initial_grid, hidden, rng, years=50):
    """Run one simulation and return final grid."""
    grid = [row[:] for row in initial_grid]  # deep copy
    settlements, next_owner = init_settlements(initial_grid, rng)

    h = {**DEFAULT_HIDDEN, **hidden}
    dist_weights = np.array(h["expansion_dist_weights"])
    dist_weights = dist_weights / dist_weights.sum()

    for year in range(years):
        alive = [s for s in settlements if s.alive]
        if not alive:
            break

        # ── Phase 1: Growth (food, population, defense, port) ────────
        for s in alive:
            # Food production
            adj_forest = sum(1 for nx, ny in neighbors(s.x, s.y) if initial_grid[ny][nx] == FOREST)
            adj_plains = sum(1 for nx, ny in neighbors(s.x, s.y) if initial_grid[ny][nx] in (PLAINS, EMPTY))

            food_income = (h["food_base"]
                          + h["food_forest_coeff"] * adj_forest
                          + h["food_plains_coeff"] * adj_plains
                          + h["food_pop_consumption"] * s.pop
                          + rng.normal(0, CONST["food_noise_std"]))
            s.food = max(0, s.food + food_income)

            # Population growth (continuous function from replay data)
            if s.food > 0.5:
                growth = 1.0 + 0.02 + 0.03 * min(s.food - 0.5, 0.5)
            elif s.food > 0.3:
                growth = 1.0 + 0.01
            elif s.food > 0.1:
                growth = 1.0 - 0.01
            else:
                growth = 1.0 - 0.03
            s.pop = max(0.05, s.pop * growth + rng.normal(0, 0.01))

            # Defense growth
            s.defense = min(1.0, s.defense + h["defense_growth"] + rng.normal(0, 0.005))

            # Port development
            if not s.has_port:
                adj_ocean = sum(1 for nx, ny in neighbors(s.x, s.y)
                               if initial_grid[ny][nx] == OCEAN)
                if adj_ocean > 0 and rng.random() < CONST["port_rate"]:
                    s.has_port = True
                    grid[s.y][s.x] = PORT

        # ── Phase 2: Expansion ───────────────────────────────────────
        alive = [s for s in settlements if s.alive]
        occupied = {(s.x, s.y) for s in alive}

        for s in alive:
            if rng.random() >= h["expansion_rate"]:
                continue

            # Pick distance
            dist = rng.choice(len(dist_weights), p=dist_weights) + 1

            # Find candidate cells at that distance
            candidates = []
            for dy in range(-dist, dist + 1):
                for dx in range(-dist, dist + 1):
                    if max(abs(dx), abs(dy)) != dist:
                        continue
                    nx, ny = s.x + dx, s.y + dy
                    if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in occupied:
                        t = grid[ny][nx]
                        if t in (PLAINS, EMPTY):
                            candidates.append((nx, ny, 1.5))
                        elif t == RUIN:
                            candidates.append((nx, ny, 3.0))
                        elif t == FOREST:
                            candidates.append((nx, ny, 0.5))

            if not candidates:
                continue

            # Weighted selection
            weights = np.array([c[2] for c in candidates])
            weights /= weights.sum()
            idx = rng.choice(len(candidates), p=weights)
            nx, ny, _ = candidates[idx]

            new_s = Settlement(
                nx, ny,
                pop=CONST["child_pop"],
                food=CONST["child_food"],
                wealth=CONST["child_wealth"],
                defense=CONST["child_defense"],
                has_port=False,
                owner_id=s.owner_id,
            )
            settlements.append(new_s)
            occupied.add((nx, ny))
            grid[ny][nx] = SETTLEMENT

        # ── Phase 3: Conflict (conquest) ─────────────────────────────
        alive = [s for s in settlements if s.alive]
        n_alive = len(alive)
        conquest_range = int(h["conquest_range"])

        # Build spatial index for fast neighbor lookup
        pos_to_settl = {}
        for s in alive:
            pos_to_settl[(s.x, s.y)] = s

        for s in alive:
            if rng.random() >= h["conquest_rate"] * n_alive:
                continue

            # Find targets within range using spatial index
            targets = []
            for dy in range(-conquest_range, conquest_range + 1):
                for dx in range(-conquest_range, conquest_range + 1):
                    if dx == 0 and dy == 0:
                        continue
                    t = pos_to_settl.get((s.x + dx, s.y + dy))
                    if t is not None and t.alive and t.owner_id != s.owner_id:
                        targets.append(t)
            if not targets:
                continue

            target = targets[rng.integers(len(targets))]

            attack = s.pop
            defend = target.defense * 2
            if attack > defend * rng.random() * 2:
                target.defense *= CONST["conquest_defense_ratio"]
                target.pop *= CONST["conquest_pop_ratio"]
                target.owner_id = s.owner_id

        # ── Phase 4: Trade ───────────────────────────────────────────
        alive = [s for s in settlements if s.alive]
        ports = [s for s in alive if s.has_port]

        for i, p1 in enumerate(ports):
            for p2 in ports[i + 1:]:
                if chebyshev_dist(p1.x, p1.y, p2.x, p2.y) <= CONST["trade_range"]:
                    p1.food += CONST["trade_food"]
                    p2.food += CONST["trade_food"]
                    p1.wealth += CONST["trade_wealth"]
                    p2.wealth += CONST["trade_wealth"]

        # ── Phase 5: Winter / Death ──────────────────────────────────
        alive = [s for s in settlements if s.alive]

        # Pre-compute enemy counts using a grid
        owner_grid = {}
        for s in alive:
            owner_grid[(s.x, s.y)] = s.owner_id

        base_death = h.get("base_death_rate", 0.04)

        for s in alive:
            n_enemies = 0
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = s.x + dx, s.y + dy
                    oid = owner_grid.get((nx, ny))
                    if oid is not None and oid != s.owner_id:
                        n_enemies += 1

            # Empirical death model from replay data:
            # Base rate × food_factor × enemy_factor × pop_factor
            # Food factor (from death_by_food curves, normalized to 1.0 at food=0.3)
            if s.food < 0.05:
                food_factor = 6.0
            elif s.food < 0.1:
                food_factor = 4.5
            elif s.food < 0.15:
                food_factor = 3.5
            elif s.food < 0.2:
                food_factor = 2.5
            elif s.food < 0.3:
                food_factor = 2.0
            elif s.food < 0.4:
                food_factor = 1.5
            elif s.food < 0.5:
                food_factor = 1.2
            elif s.food < 0.6:
                food_factor = 1.0
            elif s.food < 0.8:
                food_factor = 0.7
            else:
                food_factor = 0.4

            # Enemy factor (from death_by_enemies: 0 enemies ~3-6%, each enemy roughly doubles)
            enemy_factor = 1.0 + n_enemies * 0.8

            # Population factor (low pop = more vulnerable)
            if s.pop < 0.3:
                pop_factor = 1.8
            elif s.pop < 0.5:
                pop_factor = 1.3
            else:
                pop_factor = 1.0

            # Defense factor (high defense = less likely to die)
            defense_factor = max(0.3, 1.5 - s.defense)

            p_death = min(0.9, base_death * food_factor * enemy_factor * pop_factor * defense_factor)

            if rng.random() < p_death:
                s.alive = False
                grid[s.y][s.x] = RUIN

        # ── Phase 6: Environment (ruin conversion) ──────────────────
        for y in range(H):
            for x in range(W):
                if grid[y][x] != RUIN:
                    continue
                if rng.random() < CONST["ruin_to_forest_frac"]:
                    grid[y][x] = FOREST
                else:
                    grid[y][x] = PLAINS

    return grid


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def monte_carlo(initial_grid, hidden=None, n_runs=500, years=50):
    """Run Monte Carlo simulation and return probability tensor."""
    if hidden is None:
        hidden = {}

    counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)

    for run in range(n_runs):
        rng = np.random.default_rng(run * 31337 + 42)
        final_grid = simulate_one(initial_grid, hidden, rng, years)

        for y in range(H):
            for x in range(W):
                counts[y, x, map_to_class(final_grid[y][x])] += 1

    # Normalize to probabilities
    tensor = counts / n_runs
    tensor = np.maximum(tensor, MIN_PROB)
    tensor /= tensor.sum(axis=-1, keepdims=True)
    return tensor


# ── Regime selection from observed rates ─────────────────────────────────────

def select_regime(observed_survival, observed_expansion=None):
    """Select the best regime profile based on observed rates.

    observed_survival: fraction of initial settlements still alive at year 50
    """
    # Map survival rate to approximate death rate
    # From replay data:
    # 0.45 survival → ~5% death rate
    # 0.43 survival → ~5-6% death rate
    # 0.35 survival → ~7% death rate
    # 0.23 survival → ~7-9% death rate
    # 0.02 survival → ~15% death rate

    if observed_survival < 0.05:
        return REGIME_PROFILES["collapse"]
    elif observed_survival < 0.20:
        return REGIME_PROFILES["high_death"]
    elif observed_survival < 0.30:
        return REGIME_PROFILES["moderate_death"]
    elif observed_survival < 0.40:
        return REGIME_PROFILES["low_death"]
    else:
        return REGIME_PROFILES["very_low_death"]


# ── Quick test ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    import time
    from feature_predictor import weighted_kl_score

    with open("data/ground_truth_cache.json") as f:
        cache = json.load(f)

    # Fitted params from replay analysis — using base_death_rate + empirical factors
    round_params = {
        "36e581f1": {
            "base_death_rate": 0.035,
            "food_base": 0.14, "food_forest_coeff": 0.004, "food_plains_coeff": 0.004,
            "food_pop_consumption": -0.135, "defense_growth": 0.031, "expansion_rate": 0.081,
            "expansion_dist_weights": [0.98, 0.02, 0.00, 0.00, 0.00],
        },
        "ae78003a": {
            "base_death_rate": 0.055,
            "food_base": 0.14, "food_forest_coeff": 0.008, "food_plains_coeff": 0.006,
            "food_pop_consumption": -0.096, "defense_growth": 0.025, "expansion_rate": 0.131,
            "expansion_dist_weights": [0.63, 0.27, 0.08, 0.01, 0.01],
        },
        "fd3c92ff": {
            "base_death_rate": 0.045,
            "food_base": 0.12, "food_forest_coeff": 0.006, "food_plains_coeff": 0.006,
            "food_pop_consumption": -0.104, "defense_growth": 0.010, "expansion_rate": 0.104,
            "expansion_dist_weights": [0.83, 0.15, 0.02, 0.00, 0.00],
        },
        "8e839974": {
            "base_death_rate": 0.045,
            "food_base": 0.14, "food_forest_coeff": 0.002, "food_plains_coeff": 0.000,
            "food_pop_consumption": -0.088, "defense_growth": 0.019, "expansion_rate": 0.094,
            "expansion_dist_weights": [0.50, 0.35, 0.12, 0.02, 0.01],
        },
        "76909e29": {
            "base_death_rate": 0.040,
            "food_base": 0.13, "food_forest_coeff": 0.005, "food_plains_coeff": 0.003,
            "food_pop_consumption": -0.087, "defense_growth": 0.023, "expansion_rate": 0.106,
            "expansion_dist_weights": [0.54, 0.29, 0.12, 0.04, 0.01],
        },
        "71451d74": {
            "base_death_rate": 0.035,
            "food_base": 0.12, "food_forest_coeff": 0.002, "food_plains_coeff": 0.001,
            "food_pop_consumption": -0.079, "defense_growth": 0.014, "expansion_rate": 0.089,
            "expansion_dist_weights": [0.58, 0.30, 0.10, 0.02, 0.00],
        },
        "f1dac9a9": {
            "base_death_rate": 0.12,
            "food_base": 0.16, "food_forest_coeff": 0.001, "food_plains_coeff": 0.000,
            "food_pop_consumption": -0.104, "defense_growth": 0.016, "expansion_rate": 0.102,
            "expansion_dist_weights": [0.86, 0.10, 0.04, 0.00, 0.00],
        },
    }

    print("sim_v4 backtest — exact per-round params (50 MC runs, seed 0):\n")
    all_scores = []

    for rnd in cache["rounds"]:
        rid = rnd["round_id"][:8]
        params = round_params.get(rid, {})

        seed = rnd["seeds"][0]
        initial_grid = seed["initial_grid"]
        if isinstance(initial_grid, dict):
            initial_grid = initial_grid["grid"]
        gt = np.array(seed["ground_truth"])

        t0 = time.time()
        pred = monte_carlo(initial_grid, params, n_runs=50, years=50)
        elapsed = time.time() - t0
        score = weighted_kl_score(gt, pred)
        all_scores.append(score)
        print(f"  {rid}: {score:.2f}  ({elapsed:.1f}s)")

    print(f"\n  Overall avg: {np.mean(all_scores):.2f}")
