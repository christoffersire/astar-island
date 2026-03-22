#!/usr/bin/env python3
"""
Simulator v3 — rebuilt from phase-by-phase replay validation.

Validated mechanics from replay data:
- Death ALWAYS produces RUIN (100% across all rounds)
- Base death rate is the main hidden parameter (0.04-0.08)
- Food dynamics are constant: +0.04 avg change, +0.01 per forest
- Expansion rate ~0.09-0.10 per settlement per year (constant)
- Expansion targets: ruins preferred when available, then plains, then forest
- Expansion distance: mostly dist=1 (58-86%), some dist=2
- Conquest: defense drops ~28%, pop drops ~17%
- Environment: ruins → forest (near forest) or plains (else) over time
"""

from dataclasses import dataclass
from multiprocessing import Pool, cpu_count
import numpy as np

OCEAN, PLAINS, EMPTY, SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 10, 11, 0, 1, 2, 3, 4, 5
IMPASSABLE = frozenset({OCEAN, MOUNTAIN})
W, H = 40, 40
NUM_CLASSES = 6
_DIRS8 = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]

# ── Parameters ───────────────────────────────────────────────────────────────
# Constants (same across all rounds, from replay data)
CONST = {
    "food_per_forest": 0.011,
    "food_per_plains": 0.009,
    "food_base_income": 0.106,
    "food_pop_consumption": 0.090,
    "food_noise_std": 0.05,

    "expansion_rate": 0.095,
    "expansion_dist_weights": [0.70, 0.22, 0.06, 0.02],

    "conquest_rate": 0.003,
    "conquest_defense_loss": 0.28,
    "conquest_pop_loss": 0.17,

    "defense_growth": 0.021,
    "defense_max": 1.0,

    "port_develop_prob": 0.01,

    # Ruins convert IMMEDIATELY (never persist between years)
    # 34% → forest, 66% → plains (from replay data)
    "ruin_to_forest_fraction": 0.34,
    # Plains NEVER become forest (0/1.4M observations)
    # Forest NEVER becomes plains (0/489K observations)

    # Initial settlement stats (from frame 0 observations)
    "init_pop_mean": 0.58, "init_pop_std": 0.15,
    "init_food_mean": 0.71, "init_food_std": 0.15,
    "init_wealth_mean": 0.33, "init_wealth_std": 0.10,
    "init_defense_mean": 0.23, "init_defense_std": 0.05,
}

# Hidden parameters (vary per round, detected from queries)
DEFAULT_HIDDEN = {
    "base_death_rate": 0.04,    # 0.04 = survival, 0.08 = collapse
    "expansion_rate": 0.095,    # 0.09-0.13 per settlement per year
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


def _n8(x, y, w=W, h=H):
    for dy, dx in _DIRS8:
        nx, ny = x+dx, y+dy
        if 0 <= nx < w and 0 <= ny < h:
            yield nx, ny


def _is_coastal(x, y, grid, w=W, h=H):
    return any(grid[ny][nx] == OCEAN for nx, ny in _n8(x, y, w, h))


# ── Init ─────────────────────────────────────────────────────────────────────

def init_settlements(grid, rng):
    settlements = []
    for y, row in enumerate(grid):
        for x, cell in enumerate(row):
            if cell in (SETTLEMENT, PORT):
                settlements.append(Settlement(
                    x=x, y=y,
                    population=max(0.1, rng.normal(CONST["init_pop_mean"], CONST["init_pop_std"])),
                    food=max(0.01, rng.normal(CONST["init_food_mean"], CONST["init_food_std"])),
                    wealth=max(0.01, rng.normal(CONST["init_wealth_mean"], CONST["init_wealth_std"])),
                    defense=max(0.01, rng.normal(CONST["init_defense_mean"], CONST["init_defense_std"])),
                    has_port=(cell == PORT),
                    owner_id=len(settlements),
                ))
    return settlements


# ── Phase 1: Growth ──────────────────────────────────────────────────────────

def phase_growth(grid, settlements, hidden, rng, w, h):
    new_settlements = []
    occupied = {(s.x, s.y) for s in settlements if s.alive}

    for s in settlements:
        if not s.alive:
            continue

        # Food: net change from regression (constant across rounds)
        nf = sum(1 for nx, ny in _n8(s.x, s.y, w, h) if grid[ny][nx] == FOREST)
        np_ = sum(1 for nx, ny in _n8(s.x, s.y, w, h) if grid[ny][nx] in (PLAINS, EMPTY))
        food_change = (CONST["food_base_income"]
                      + CONST["food_per_forest"] * nf
                      + CONST["food_per_plains"] * np_
                      - CONST["food_pop_consumption"] * s.population
                      + rng.normal(0, CONST["food_noise_std"]))
        s.food = max(0.0, min(1.0, s.food + food_change))

        # Population: slow growth when fed, slow decline when not
        if s.food > 0.5:
            s.population *= 1.02
        elif s.food < 0.3:
            s.population *= 0.98

        # Defense grows
        s.defense = min(CONST["defense_max"], s.defense + CONST["defense_growth"])

        # Port development
        if not s.has_port and _is_coastal(s.x, s.y, grid, w, h):
            if rng.random() < CONST["port_develop_prob"]:
                s.has_port = True
                grid[s.y][s.x] = PORT

        # Expansion (rate is a hidden parameter)
        if rng.random() < hidden.get("expansion_rate", CONST["expansion_rate"]):
            ns = _expand(s, grid, occupied, rng, w, h)
            if ns:
                new_settlements.append(ns)
                occupied.add((ns.x, ns.y))

    settlements.extend(new_settlements)


def _expand(parent, grid, occupied, rng, w, h):
    # Choose distance
    dist = rng.choice([1, 2, 3, 4], p=CONST["expansion_dist_weights"])

    # Find candidates at this distance, preferring ruins > plains > forest
    candidates = []
    weights = []
    terrain_w = {RUIN: 3.0, PLAINS: 1.5, EMPTY: 1.5, FOREST: 0.5}

    for d in range(1, dist + 1):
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
            break  # use closest distance that has candidates

    if not candidates:
        return None

    wa = np.array(weights)
    wa /= wa.sum()
    idx = rng.choice(len(candidates), p=wa)
    nx, ny = candidates[idx]

    grid[ny][nx] = SETTLEMENT
    return Settlement(
        x=nx, y=ny,
        population=parent.population * 0.3,
        food=parent.food * 0.5,
        wealth=parent.wealth * 0.2,
        defense=CONST["init_defense_mean"],
        has_port=False,
        owner_id=parent.owner_id,
    )


# ── Phase 2: Conflict ────────────────────────────────────────────────────────

def phase_conflict(grid, settlements, hidden, rng, w, h):
    alive = [s for s in settlements if s.alive]
    if len(alive) < 2:
        return

    for s in alive:
        if not s.alive:
            continue
        if rng.random() > CONST["conquest_rate"] * len(alive):
            continue

        enemies = [t for t in alive if t.alive and t is not s
                   and t.owner_id != s.owner_id
                   and max(abs(s.x-t.x), abs(s.y-t.y)) <= 3]
        if not enemies:
            continue

        target = enemies[rng.integers(len(enemies))]
        attack = s.population
        defend = target.defense * 2
        if attack > defend * rng.random() * 2:
            target.owner_id = s.owner_id
            target.defense *= (1 - CONST["conquest_defense_loss"])
            target.population *= (1 - CONST["conquest_pop_loss"])


# ── Phase 3: Trade ───────────────────────────────────────────────────────────

def phase_trade(grid, settlements, hidden, rng, w, h):
    ports = [s for s in settlements if s.alive and s.has_port]
    for i, s in enumerate(ports):
        for t in ports[i+1:]:
            if max(abs(s.x-t.x), abs(s.y-t.y)) <= 8:
                s.wealth += 0.01
                t.wealth += 0.01
                s.food = min(1.0, s.food + 0.005)
                t.food = min(1.0, t.food + 0.005)


# ── Phase 4: Winter/Death ────────────────────────────────────────────────────

def phase_winter(grid, settlements, hidden, rng, w, h):
    alive_map = {(s.x, s.y): s for s in settlements if s.alive}
    base_death = hidden["base_death_rate"]

    for s in list(settlements):
        if not s.alive:
            continue

        # Food factor (from replay death curves)
        if s.food < 0.2:
            food_factor = 3.0
        elif s.food < 0.4:
            food_factor = 2.0
        elif s.food < 0.6:
            food_factor = 1.5
        elif s.food < 0.8:
            food_factor = 2.0  # anomalous bump at 0.7-0.8 in data
        else:
            food_factor = 0.5

        # Enemy factor (from replay: 0 enemies ~3%, 4 enemies ~35%)
        n_enemies = 0
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = s.x+dx, s.y+dy
                if (nx, ny) in alive_map:
                    other = alive_map[(nx, ny)]
                    if other.owner_id != s.owner_id:
                        n_enemies += 1
        enemy_factor = 1.0 + n_enemies * 1.0

        # Population factor
        pop_factor = 2.0 if s.population < 0.3 else (1.3 if s.population < 0.5 else 1.0)

        death_prob = base_death * food_factor * enemy_factor * pop_factor
        death_prob = min(death_prob, 0.8)

        if rng.random() < death_prob:
            s.alive = False
            grid[s.y][s.x] = RUIN  # ALWAYS ruin (100% from replay data)


# ── Phase 5: Environment ────────────────────────────────────────────────────

def phase_environment(grid, settlements, hidden, rng, w, h):
    # From replay data: ruins ALWAYS convert immediately
    # 34% become forest, 66% become plains
    # Plains never become forest. Forest never becomes plains.
    for y in range(h):
        for x in range(w):
            if grid[y][x] == RUIN:
                if rng.random() < CONST["ruin_to_forest_fraction"]:
                    grid[y][x] = FOREST
                else:
                    grid[y][x] = PLAINS


# ── Run simulation ──────────────────────────────────────────────────────────

def run_simulation(initial_grid, hidden, rng_seed):
    rng = np.random.default_rng(rng_seed)
    h, w = len(initial_grid), len(initial_grid[0])
    grid = [list(row) for row in initial_grid]
    settlements = init_settlements(grid, rng)

    for year in range(50):
        phase_growth(grid, settlements, hidden, rng, w, h)
        phase_conflict(grid, settlements, hidden, rng, w, h)
        phase_trade(grid, settlements, hidden, rng, w, h)
        phase_winter(grid, settlements, hidden, rng, w, h)
        phase_environment(grid, settlements, hidden, rng, w, h)
        settlements = [s for s in settlements if s.alive]

    return grid


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS): return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def _run_single(args):
    initial_grid, hidden, seed = args
    return run_simulation(initial_grid, hidden, rng_seed=seed)


def monte_carlo(initial_grid, hidden, n_runs=100, n_workers=None):
    h, w = len(initial_grid), len(initial_grid[0])
    counts = np.zeros((h, w, 6), dtype=np.float64)

    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)

    args = [(initial_grid, hidden, seed) for seed in range(n_runs)]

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
    return np.where(total > 0, counts / total, 1.0 / 6.0)


if __name__ == "__main__":
    print("Testing sim_v3...")
    import json
    from feature_predictor import load_cache, extract_seeds, weighted_kl_score

    cache = load_cache()
    seeds = extract_seeds(cache)

    # Test with different base_death_rates matching each round
    from collections import defaultdict
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    # From replay analysis:
    # Per-round hidden parameters (from replay analysis)
    hidden_params = {
        "71451d74": {"base_death_rate": 0.039, "expansion_rate": 0.089},
        "76909e29": {"base_death_rate": 0.039, "expansion_rate": 0.089},
        "f1dac9a9": {"base_death_rate": 0.078, "expansion_rate": 0.101},
        "8e839974": {"base_death_rate": 0.050, "expansion_rate": 0.097},
        "fd3c92ff": {"base_death_rate": 0.046, "expansion_rate": 0.103},
        "ae78003a": {"base_death_rate": 0.039, "expansion_rate": 0.131},
    }

    for rid, rs in rounds.items():
        seed = rs[0]
        hidden = hidden_params.get(rid[:8], DEFAULT_HIDDEN)
        pred = monte_carlo(seed["initial_grid"], hidden, n_runs=50)
        pred = np.maximum(pred, 0.01)
        pred /= pred.sum(axis=-1, keepdims=True)
        score = weighted_kl_score(seed["ground_truth"], pred)

        g = np.array(seed["initial_grid"])
        sm = (g == 1) | (g == 2)
        ps = (pred[sm, 1] + pred[sm, 2]).mean() if sm.sum() > 0 else 0
        gs = (seed["ground_truth"][sm, 1] + seed["ground_truth"][sm, 2]).mean() if sm.sum() > 0 else 0
        regime = "collapse" if hidden["base_death_rate"] > 0.06 else "survival"

        print(f"  {rid[:8]} ({regime}, dr={hidden['base_death_rate']}): "
              f"score={score:.2f}  surv: pred={ps:.3f} gt={gs:.3f}")
