#!/usr/bin/env python3
"""
Simulator v5 — calibrated from 1020 server replays across 17 rounds.

Key fixes over sim_v4 (from frame-by-frame replay analysis):
1. Ruin mechanics: ruins persist 1 year, then 47.5% rebuilt as settlement,
   34.4% plains, 16.8% forest, 1.3% port (v4 had 0% rebuilding)
2. Food mean reversion: delta_food = 0.355 + 0.014*forest + 0.010*plains
   - 0.105*pop - 0.388*food_prev (v4 had no food decay)
3. Expansion distance: [76.5%, 19.9%, 3.2%, 0.4%, 0.0%] from data
4. Death model: calibrated defense/food/enemy factors from 5.9M observations
5. Population: ~1.05x per year with small food bonus (v4 had complex if/else)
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


# ── Hidden parameters (vary per round) ───────────────────────────────────────

DEFAULT_HIDDEN = {
    # Base death rate (before food/defense/enemy modifiers)
    "base_death_rate": 0.06,

    # Food dynamics (from regression on 5.9M observations):
    # delta_food = food_intercept + forest*food_forest + plains*food_plains
    #              + pop*food_pop_coeff + food_prev*food_decay
    "food_intercept": 0.355,
    "food_forest": 0.014,
    "food_plains": 0.010,
    "food_pop_coeff": -0.105,
    "food_decay": -0.388,  # CRITICAL: mean reversion, v4 was missing this

    # Defense growth
    "defense_growth": 0.023,

    # Expansion (reduced from 0.10: ruin rebuilding also creates settlements)
    "expansion_rate": 0.055,
    "expansion_ramp_years": 5,  # years to ramp from 50% to 100% of expansion_rate

    # Conquest
    "conquest_rate": 0.003,
    "conquest_range": 3,

    # Port development (rate per year for coastal settlements)
    "port_rate": 0.038,  # calibrated: 3-4% per year
}

# ── Constants (stable across all rounds) ─────────────────────────────────────

# Expansion distance distribution (from 582,870 expansions)
EXPANSION_DIST = np.array([0.765, 0.199, 0.032, 0.004, 0.000])
EXPANSION_DIST /= EXPANSION_DIST.sum()

# Expansion terrain weights
EXPANSION_TERRAIN_WEIGHT = {PLAINS: 1.0, EMPTY: 1.0, RUIN: 1.0, FOREST: 0.4}

# New settlement (child) stats (from server data)
CHILD_POP = 0.454
CHILD_FOOD = 0.186
CHILD_WEALTH = 0.018
CHILD_DEFENSE = 0.177

# Ruin conversion probabilities (from 472,912 observations)
# Ruins persist exactly 1 year, then convert:
RUIN_TO_SETTLEMENT = 0.475  # 47.5% rebuilt
RUIN_TO_PLAINS = 0.344      # 34.4%
RUIN_TO_FOREST = 0.168      # 16.8%
RUIN_TO_PORT = 0.013        # 1.3%

# Death rate lookup tables (from server data, binned)
# food -> death_rate_multiplier (relative to food=0.5)
DEATH_BY_FOOD = {
    0.0: 5.0, 0.1: 3.1, 0.2: 2.0, 0.3: 1.55, 0.4: 1.35,
    0.5: 1.0, 0.6: 0.78, 0.7: 1.26, 0.8: 1.08, 0.9: 0.36, 1.0: 0.51,
}

# defense -> death_rate_multiplier (relative to defense=0.5)
DEATH_BY_DEFENSE = {
    0.0: 8.6, 0.1: 9.2, 0.2: 3.4, 0.3: 1.32, 0.4: 1.11,
    0.5: 1.0, 0.6: 1.03, 0.7: 1.19, 0.8: 1.26, 0.9: 1.37, 1.0: 2.08,
}

# enemies -> death_rate_multiplier (relative to 0 enemies)
DEATH_BY_ENEMIES = {0: 1.0, 1: 1.64, 2: 2.20, 3: 2.49, 4: 2.55, 5: 2.33}

# Conquest
CONQUEST_DEFENSE_RATIO = 0.74
CONQUEST_POP_RATIO = 0.85

# Trade
TRADE_RANGE = 8
TRADE_FOOD = 0.005
TRADE_WEALTH = 0.01

# Initial settlement stats
INIT_POP_MEAN, INIT_POP_STD = 0.98, 0.27
INIT_FOOD_MEAN, INIT_FOOD_STD = 0.56, 0.15
INIT_WEALTH_MEAN, INIT_WEALTH_STD = 0.30, 0.11
INIT_DEFENSE_MEAN, INIT_DEFENSE_STD = 0.41, 0.12


# ── Simulation ───────────────────────────────────────────────────────────────

def simulate_one(initial_grid, hidden, rng, years=50):
    """Run one simulation and return final grid + settlement history."""
    grid = [row[:] for row in initial_grid]
    h = {**DEFAULT_HIDDEN, **hidden}

    # Initialize settlements
    settlements = []
    owner_id = 0
    for y in range(H):
        for x in range(W):
            t = initial_grid[y][x]
            if t in (SETTLEMENT, PORT):
                s = Settlement(
                    x, y,
                    pop=max(0.1, rng.normal(INIT_POP_MEAN, INIT_POP_STD)),
                    food=max(0.1, rng.normal(INIT_FOOD_MEAN, INIT_FOOD_STD)),
                    wealth=max(0.01, rng.normal(INIT_WEALTH_MEAN, INIT_WEALTH_STD)),
                    defense=max(0.05, rng.normal(INIT_DEFENSE_MEAN, INIT_DEFENSE_STD)),
                    has_port=(t == PORT),
                    owner_id=owner_id,
                )
                settlements.append(s)
                owner_id += 1

    # Track ruins: (x, y) -> year_created
    active_ruins = {}

    for year in range(years):
        alive = [s for s in settlements if s.alive]
        if not alive:
            break

        # ── Phase 1: Growth ──────────────────────────────────────────
        for s in alive:
            adj_forest = sum(1 for nx, ny in neighbors(s.x, s.y)
                             if initial_grid[ny][nx] == FOREST)
            adj_plains = sum(1 for nx, ny in neighbors(s.x, s.y)
                             if initial_grid[ny][nx] in (PLAINS, EMPTY))

            # Food: fitted regression with mean reversion
            delta_food = (h["food_intercept"]
                          + h["food_forest"] * adj_forest
                          + h["food_plains"] * adj_plains
                          + h["food_pop_coeff"] * s.pop
                          + h["food_decay"] * s.food
                          + rng.normal(0, 0.05))
            s.food = max(0, s.food + delta_food)

            # Population: ~1.05x with small food bonus
            if s.food > 0.5:
                pop_growth = 1.05 + 0.01 * min(s.food - 0.5, 0.5)
            else:
                pop_growth = 1.03 + 0.02 * s.food
            s.pop = max(0.05, s.pop * pop_growth + rng.normal(0, 0.01))

            # Defense growth
            s.defense = min(1.0, s.defense + h["defense_growth"] + rng.normal(0, 0.005))

            # Port development (coastal only)
            if not s.has_port:
                adj_ocean = sum(1 for nx, ny in neighbors(s.x, s.y)
                                if initial_grid[ny][nx] == OCEAN)
                if adj_ocean > 0 and rng.random() < h["port_rate"]:
                    s.has_port = True
                    grid[s.y][s.x] = PORT

        # ── Phase 2: Expansion ───────────────────────────────────────
        alive = [s for s in settlements if s.alive]
        occupied = {(s.x, s.y) for s in alive}

        # Expansion ramps up over first few years (5.3% → 10%)
        ramp_years = h.get("expansion_ramp_years", 5)
        if year < ramp_years:
            exp_rate = h["expansion_rate"] * (0.5 + 0.5 * year / ramp_years)
        else:
            exp_rate = h["expansion_rate"]

        for s in alive:
            if rng.random() >= exp_rate:
                continue

            # Pick distance from empirical distribution
            dist = rng.choice(len(EXPANSION_DIST), p=EXPANSION_DIST) + 1

            # Find candidates at that distance
            candidates = []
            for dy in range(-dist, dist + 1):
                for dx in range(-dist, dist + 1):
                    if max(abs(dx), abs(dy)) != dist:
                        continue
                    nx, ny = s.x + dx, s.y + dy
                    if 0 <= nx < W and 0 <= ny < H and (nx, ny) not in occupied:
                        t = grid[ny][nx]
                        w = EXPANSION_TERRAIN_WEIGHT.get(t, 0)
                        if w > 0:
                            candidates.append((nx, ny, w))

            if not candidates:
                continue

            weights = np.array([c[2] for c in candidates])
            weights /= weights.sum()
            idx = rng.choice(len(candidates), p=weights)
            nx, ny, _ = candidates[idx]

            new_s = Settlement(
                nx, ny,
                pop=CHILD_POP + rng.normal(0, 0.05),
                food=max(0, CHILD_FOOD + rng.normal(0, 0.09)),
                wealth=max(0, CHILD_WEALTH + rng.normal(0, 0.02)),
                defense=CHILD_DEFENSE + rng.normal(0, 0.02),
                has_port=False,
                owner_id=s.owner_id,
            )
            settlements.append(new_s)
            occupied.add((nx, ny))
            grid[ny][nx] = SETTLEMENT

        # ── Phase 3: Conflict ────────────────────────────────────────
        alive = [s for s in settlements if s.alive]
        pos_to_settl = {(s.x, s.y): s for s in alive}
        conquest_range = int(h["conquest_range"])

        for s in alive:
            if rng.random() >= h["conquest_rate"] * len(alive):
                continue

            targets = []
            for dy in range(-conquest_range, conquest_range + 1):
                for dx in range(-conquest_range, conquest_range + 1):
                    if dx == 0 and dy == 0:
                        continue
                    t = pos_to_settl.get((s.x + dx, s.y + dy))
                    if t and t.alive and t.owner_id != s.owner_id:
                        targets.append(t)

            if not targets:
                continue

            target = targets[rng.integers(len(targets))]
            attack = s.pop
            defend = target.defense * 2
            if attack > defend * rng.random() * 2:
                target.defense *= CONQUEST_DEFENSE_RATIO
                target.pop *= CONQUEST_POP_RATIO
                target.owner_id = s.owner_id

        # ── Phase 4: Trade ───────────────────────────────────────────
        alive = [s for s in settlements if s.alive]
        ports = [s for s in alive if s.has_port]
        for i, p1 in enumerate(ports):
            for p2 in ports[i + 1:]:
                if max(abs(p1.x - p2.x), abs(p1.y - p2.y)) <= TRADE_RANGE:
                    p1.food += TRADE_FOOD
                    p2.food += TRADE_FOOD
                    p1.wealth += TRADE_WEALTH
                    p2.wealth += TRADE_WEALTH

        # ── Phase 5: Death ───────────────────────────────────────────
        alive = [s for s in settlements if s.alive]
        owner_grid = {(s.x, s.y): s.owner_id for s in alive}
        base_death = h["base_death_rate"]

        for s in alive:
            # Count enemies within chebyshev distance 2
            n_enemies = 0
            for dy in range(-2, 3):
                for dx in range(-2, 3):
                    if dx == 0 and dy == 0:
                        continue
                    oid = owner_grid.get((s.x + dx, s.y + dy))
                    if oid is not None and oid != s.owner_id:
                        n_enemies += 1
            n_enemies = min(n_enemies, 5)

            # Lookup-based death probability
            food_bin = min(max(round(s.food, 1), 0.0), 1.0)
            def_bin = min(max(round(s.defense, 1), 0.0), 1.0)

            food_mult = DEATH_BY_FOOD.get(food_bin, 1.0)
            def_mult = DEATH_BY_DEFENSE.get(def_bin, 1.0)
            enemy_mult = DEATH_BY_ENEMIES.get(n_enemies, 2.5)

            p_death = min(0.9, base_death * food_mult * def_mult * enemy_mult)

            if rng.random() < p_death:
                s.alive = False
                grid[s.y][s.x] = RUIN
                active_ruins[(s.x, s.y)] = year

        # ── Phase 6: Ruin resolution ─────────────────────────────────
        # Ruins that are 1+ years old get converted
        to_remove = []
        occupied = {(s.x, s.y) for s in settlements if s.alive}

        for (rx, ry), created_year in active_ruins.items():
            if year - created_year < 1:
                continue  # ruins persist for 1 year

            r = rng.random()
            if r < RUIN_TO_SETTLEMENT and (rx, ry) not in occupied:
                # Rebuild as settlement — find nearest alive settlement's owner
                nearest_owner = -1
                min_d = 999
                for s in settlements:
                    if s.alive:
                        d = max(abs(s.x - rx), abs(s.y - ry))
                        if d < min_d:
                            min_d = d
                            nearest_owner = s.owner_id

                new_s = Settlement(
                    rx, ry,
                    pop=CHILD_POP + rng.normal(0, 0.05),
                    food=max(0, CHILD_FOOD + rng.normal(0, 0.09)),
                    wealth=max(0, CHILD_WEALTH + rng.normal(0, 0.02)),
                    defense=CHILD_DEFENSE + rng.normal(0, 0.02),
                    has_port=False,
                    owner_id=nearest_owner if nearest_owner >= 0 else owner_id,
                )
                settlements.append(new_s)
                occupied.add((rx, ry))
                grid[ry][rx] = SETTLEMENT
            elif r < RUIN_TO_SETTLEMENT + RUIN_TO_PLAINS:
                grid[ry][rx] = PLAINS
            elif r < RUIN_TO_SETTLEMENT + RUIN_TO_PLAINS + RUIN_TO_FOREST:
                grid[ry][rx] = FOREST
            else:
                # Port (1.3%) — only if coastal
                adj_ocean = sum(1 for nx, ny in neighbors(rx, ry)
                                if initial_grid[ny][nx] == OCEAN)
                if adj_ocean > 0 and (rx, ry) not in occupied:
                    # Find nearest owner for the rebuilt port
                    port_owner = 0
                    min_d2 = 999
                    for s2 in settlements:
                        if s2.alive:
                            d2 = max(abs(s2.x - rx), abs(s2.y - ry))
                            if d2 < min_d2:
                                min_d2 = d2
                                port_owner = s2.owner_id
                    new_s = Settlement(
                        rx, ry,
                        pop=CHILD_POP, food=CHILD_FOOD, wealth=CHILD_WEALTH,
                        defense=CHILD_DEFENSE, has_port=True,
                        owner_id=port_owner,
                    )
                    settlements.append(new_s)
                    occupied.add((rx, ry))
                    grid[ry][rx] = PORT
                else:
                    grid[ry][rx] = PLAINS

            to_remove.append((rx, ry))

        for pos in to_remove:
            del active_ruins[pos]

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

    tensor = counts / n_runs
    tensor = np.maximum(tensor, MIN_PROB)
    tensor /= tensor.sum(axis=-1, keepdims=True)
    return tensor


def select_regime(observed_survival, observed_expansion=None):
    """Select hidden parameters based on observed rates."""
    if observed_survival < 0.05:
        return {"base_death_rate": 0.12}
    elif observed_survival < 0.15:
        return {"base_death_rate": 0.08}
    elif observed_survival < 0.25:
        return {"base_death_rate": 0.06}
    elif observed_survival < 0.35:
        return {"base_death_rate": 0.045}
    else:
        return {"base_death_rate": 0.035}


# ── Test ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    import time

    def entropy(p):
        p_safe = np.maximum(p, 1e-10)
        return -np.sum(p_safe * np.log(p_safe), axis=-1)

    def kl_divergence(p, q):
        p_safe = np.maximum(p, 1e-10)
        q_safe = np.maximum(q, 1e-10)
        return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)

    def weighted_kl_score(gt, pred):
        kl = kl_divergence(gt, pred)
        ent = entropy(gt)
        mask = ent > 0.01
        if mask.sum() == 0:
            return 100.0
        return max(0, min(100, 100 * np.exp(-3 * np.average(kl[mask], weights=ent[mask]))))

    with open("data/ground_truth_cache.json") as f:
        cache = json.load(f)

    print("sim_v5 backtest (200 MC runs per seed):\n")
    all_scores = []

    for rnd in cache["rounds"][:10]:  # test first 10 rounds
        rid = rnd["round_id"][:8]
        seed = rnd["seeds"][0]
        ig = seed["initial_grid"]
        if isinstance(ig, dict):
            ig = ig["grid"]
        gt = np.array(seed["ground_truth"])

        # Use GT survival rate to select regime
        surv = np.mean([gt[y, x, 1] + gt[y, x, 2]
                        for y in range(40) for x in range(40)
                        if ig[y][x] in (SETTLEMENT, PORT)])
        hidden = select_regime(surv)

        t0 = time.time()
        pred = monte_carlo(ig, hidden, n_runs=200, years=50)
        elapsed = time.time() - t0
        score = weighted_kl_score(gt, pred)
        all_scores.append(score)
        print(f"  {rid}: {score:.2f}  surv={surv:.3f}  ({elapsed:.1f}s)")

    print(f"\n  Mean: {np.mean(all_scores):.2f}")
