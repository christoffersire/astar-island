#!/usr/bin/env python3
"""Local Norse civilization simulator — reimplements the 5-phase mechanics."""

from dataclasses import dataclass, field
from copy import deepcopy
from multiprocessing import Pool, cpu_count
from functools import partial
import numpy as np

# ── Terrain codes ────────────────────────────────────────────────────────────
OCEAN      = 10
PLAINS     = 11
EMPTY      = 0
SETTLEMENT = 1
PORT       = 2
RUIN       = 3
FOREST     = 4
MOUNTAIN   = 5

IMPASSABLE = frozenset({OCEAN, MOUNTAIN})
BUILDABLE  = frozenset({PLAINS, EMPTY})

# ── Default hidden parameters ────────────────────────────────────────────────
DEFAULT_PARAMS = {
    # Food production
    "food_per_forest":   0.8,   # food/year per adjacent forest tile
    "food_per_plains":   0.3,   # food/year per adjacent plains/empty tile
    # Initial settlement state
    "initial_food":      4.0,
    "initial_wealth":    2.0,
    "initial_population": 10.0,
    "initial_defense":   1.0,
    "initial_tech":      0.0,
    # Growth / expansion
    "population_growth_food_threshold": 3.0,
    "population_growth_rate":           0.05,
    "expansion_food_threshold":         4.0,
    "expansion_prob":                   0.10,
    "port_wealth_threshold":            3.0,
    "longship_wealth_threshold":        6.0,
    "longship_range":                   4,
    # Conflict
    "raid_prob_base":          0.05,
    "raid_food_threshold":     1.5,   # food below this → desperate raiding
    "raid_desperation_bonus":  0.08,
    "raid_loot_fraction":      0.15,
    "collapse_threshold":      0.0,
    "dispersal_fraction":      0.5,
    # Trade
    "trade_range":       8,
    "trade_food_gain":   0.5,
    "trade_wealth_gain": 0.3,
    "tech_diffusion_rate": 0.05,
    # Winter
    "winter_food_loss_base": 0.7,
    "winter_severity_std":   0.2,
    # Environment
    "reclaim_prob":            0.06,   # forest reclaims adjacent plains/empty/ruin
    "rebuild_prob":            0.08,   # settlement rebuilds adjacent ruin
    "rebuild_food_threshold":  3.0,
    "port_restore_prob":       0.05,   # coastal ruin → new port
    "ruin_decay_prob":         0.08,   # ruin reverts to plains per year
    "collapse_to_plains_prob": 0.30,   # settlement → plains on collapse
    "collapse_to_forest_prob": 0.15,   # settlement → forest on collapse
    "expansion_range":         2,      # how far settlements can expand
    "base_population":         10.0,   # reference pop for food scaling
    "global_stress_prob":      0.0,    # yearly probability of global stress event
    "global_stress_severity":  0.5,    # fraction of food/pop lost in stress event
}

# ── Settlement ────────────────────────────────────────────────────────────────
@dataclass
class Settlement:
    x: int
    y: int
    population: float
    food: float
    wealth: float
    defense: float
    tech: float
    has_port: bool
    has_longship: bool
    faction: int
    alive: bool = True


# ── Spatial helpers ───────────────────────────────────────────────────────────
_DIRS4 = ((-1, 0), (1, 0), (0, -1), (0, 1))
_DIRS8 = ((-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1))

def _neighbors(x, y, W, H, diag=False):
    for dy, dx in (_DIRS8 if diag else _DIRS4):
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            yield nx, ny

def _is_coastal(x, y, grid, W, H):
    return any(grid[ny][nx] == OCEAN for nx, ny in _neighbors(x, y, W, H, diag=True))

def _chebyshev(x1, y1, x2, y2):
    return max(abs(x1 - x2), abs(y1 - y2))


# ── Settlement initialisation from initial grid ──────────────────────────────
def extract_settlements(initial_grid, params):
    """Scan initial grid for settlement/port cells and return Settlement objects."""
    settlements = []
    for y, row in enumerate(initial_grid):
        for x, cell in enumerate(row):
            if cell in (SETTLEMENT, PORT):
                settlements.append(Settlement(
                    x=x, y=y,
                    population=params["initial_population"],
                    food=params["initial_food"],
                    wealth=params["initial_wealth"],
                    defense=params["initial_defense"],
                    tech=params["initial_tech"],
                    has_port=(cell == PORT),
                    has_longship=False,
                    faction=len(settlements),
                ))
    return settlements


# ── Five simulation phases ────────────────────────────────────────────────────
def _phase_growth(grid, settlements, params, rng, W, H):
    """Produce food, grow population, develop ports/longships, found new settlements."""
    new_settlements = []

    for s in settlements:
        if not s.alive:
            continue

        # Food from adjacent terrain
        food_gain = 0.0
        for nx, ny in _neighbors(s.x, s.y, W, H, diag=True):
            c = grid[ny][nx]
            if c == FOREST:
                food_gain += params["food_per_forest"]
            elif c in BUILDABLE:
                food_gain += params["food_per_plains"]
        s.food += food_gain

        # Population growth
        if s.food > params["population_growth_food_threshold"]:
            s.population *= (1 + params["population_growth_rate"])

        # Wealth increases slightly with population/tech
        s.wealth += 0.05 * s.tech

        # Port development (coastal + wealthy enough)
        if not s.has_port and s.wealth >= params["port_wealth_threshold"]:
            if _is_coastal(s.x, s.y, grid, W, H):
                s.has_port = True
                grid[s.y][s.x] = PORT

        # Longship building
        if not s.has_longship and s.wealth >= params["longship_wealth_threshold"]:
            s.has_longship = True

        # Expansion: found a new settlement on a nearby buildable or forest cell
        if (s.food > params["expansion_food_threshold"] and
                rng.random() < params["expansion_prob"]):
            # Search within expansion_range (not just adjacent)
            exp_range = int(params.get("expansion_range", 2))
            candidates = []
            for dy in range(-exp_range, exp_range + 1):
                for dx in range(-exp_range, exp_range + 1):
                    if dx == 0 and dy == 0:
                        continue
                    nx, ny = s.x + dx, s.y + dy
                    if 0 <= nx < W and 0 <= ny < H:
                        c = grid[ny][nx]
                        if c in BUILDABLE or c == FOREST:
                            candidates.append((nx, ny))
            if candidates:
                nx, ny = candidates[int(rng.integers(len(candidates)))]
                grid[ny][nx] = SETTLEMENT
                new_settlements.append(Settlement(
                    x=nx, y=ny,
                    population=s.population * 0.3,
                    food=s.food * 0.3,
                    wealth=s.wealth * 0.2,
                    defense=params["initial_defense"],
                    tech=s.tech * 0.8,
                    has_port=False,
                    has_longship=False,
                    faction=s.faction,
                ))
                s.food   *= 0.7
                s.wealth *= 0.8

    settlements.extend(new_settlements)


def _phase_conflict(grid, settlements, params, rng, W, H):
    """Raids between settlements."""
    alive = [s for s in settlements if s.alive]
    if len(alive) < 2:
        return

    for s in alive:
        if not s.alive:
            continue
        raid_range = 1 + (params["longship_range"] if s.has_longship else 0)
        raid_prob = params["raid_prob_base"]
        if s.food < params["raid_food_threshold"]:
            raid_prob += params["raid_desperation_bonus"]

        if rng.random() >= raid_prob:
            continue

        # Find enemies in range (different faction, alive)
        enemies = [t for t in alive
                   if t.alive and t is not s and t.faction != s.faction
                   and _chebyshev(s.x, s.y, t.x, t.y) <= raid_range]
        if not enemies:
            # Raid neutral/anyone if no enemies
            targets = [t for t in alive if t.alive and t is not s
                       and _chebyshev(s.x, s.y, t.x, t.y) <= raid_range]
            if not targets:
                continue
            enemies = targets

        target = enemies[int(rng.integers(len(enemies)))]

        loot_food   = target.food   * params["raid_loot_fraction"]
        loot_wealth = target.wealth * params["raid_loot_fraction"]
        s.food      += loot_food
        s.wealth    += loot_wealth
        target.food   -= loot_food
        target.wealth -= loot_wealth

        # Immediate collapse from raid
        if target.food < params["collapse_threshold"] and target.alive:
            _collapse(target, settlements, grid, params, rng)


def _phase_trade(grid, settlements, params, rng, W, H):
    """Port-to-port trade: generate wealth/food and diffuse tech."""
    ports = [s for s in settlements if s.alive and s.has_port]
    traded = set()

    for s in ports:
        for t in ports:
            if t is s:
                continue
            key = (min(id(s), id(t)), max(id(s), id(t)))
            if key in traded:
                continue
            if _chebyshev(s.x, s.y, t.x, t.y) <= params["trade_range"]:
                traded.add(key)
                s.food   += params["trade_food_gain"]
                t.food   += params["trade_food_gain"]
                s.wealth += params["trade_wealth_gain"]
                t.wealth += params["trade_wealth_gain"]
                # Tech diffusion
                max_tech = max(s.tech, t.tech)
                s.tech += (max_tech - s.tech) * params["tech_diffusion_rate"]
                t.tech += (max_tech - t.tech) * params["tech_diffusion_rate"]


def _phase_winter(grid, settlements, params, rng, W, H):
    """Food loss from winter; starvation collapses settlements.
    Food consumption scales with population — larger settlements eat more."""
    for s in list(settlements):
        if not s.alive:
            continue
        severity = max(0.0, 1.0 + rng.normal(0, params["winter_severity_std"]))
        # Population-scaled food consumption: bigger settlements need more food
        pop_factor = max(1.0, s.population / params.get("base_population", 10.0))
        food_consumed = params["winter_food_loss_base"] * severity * pop_factor
        s.food -= food_consumed

        if s.food < params["collapse_threshold"]:
            _collapse(s, settlements, grid, params, rng)


def _phase_environment(grid, settlements, params, rng, W, H):
    """Forest reclamation, ruin decay, ruin rebuilding, coastal port restoration."""
    alive_pos = {(s.x, s.y): s for s in settlements if s.alive}
    new_settlements = []
    ruin_decay_prob = params.get("ruin_decay_prob", 0.08)

    for y in range(H):
        for x in range(W):
            cell = grid[y][x]

            if cell == RUIN:
                # Adjacent thriving settlement may rebuild it
                rebuilt = False
                for nx, ny in _neighbors(x, y, W, H, diag=True):
                    s = alive_pos.get((nx, ny))
                    if s and s.food > params["rebuild_food_threshold"]:
                        if rng.random() < params["rebuild_prob"]:
                            grid[y][x] = SETTLEMENT
                            new_s = Settlement(
                                x=x, y=y,
                                population=params["initial_population"] * 0.3,
                                food=params["initial_food"],
                                wealth=params["initial_wealth"] * 0.5,
                                defense=params["initial_defense"],
                                tech=s.tech * 0.5,
                                has_port=False,
                                has_longship=False,
                                faction=s.faction,
                            )
                            new_settlements.append(new_s)
                            alive_pos[(x, y)] = new_s
                            rebuilt = True
                            break

                if not rebuilt:
                    # Coastal ruin may spontaneously become a port
                    if _is_coastal(x, y, grid, W, H):
                        if rng.random() < params["port_restore_prob"]:
                            grid[y][x] = PORT
                            new_s = Settlement(
                                x=x, y=y,
                                population=params["initial_population"] * 0.5,
                                food=params["initial_food"],
                                wealth=params["initial_wealth"],
                                defense=params["initial_defense"],
                                tech=0.0,
                                has_port=True,
                                has_longship=False,
                                faction=len(settlements) + len(new_settlements),
                            )
                            new_settlements.append(new_s)
                            alive_pos[(x, y)] = new_s
                            rebuilt = True

                if not rebuilt:
                    # Forest reclaims ruin if adjacent forest exists
                    if any(grid[ny][nx] == FOREST
                           for nx, ny in _neighbors(x, y, W, H, diag=True)):
                        if rng.random() < params["reclaim_prob"]:
                            grid[y][x] = FOREST
                            rebuilt = True

                if not rebuilt:
                    # Ruin decays to empty plains over time
                    if rng.random() < ruin_decay_prob:
                        grid[y][x] = PLAINS

            elif cell in BUILDABLE:
                # Adjacent forest (8-dir) may slowly reclaim land
                if any(grid[ny][nx] == FOREST
                       for nx, ny in _neighbors(x, y, W, H, diag=True)):
                    if rng.random() < params["reclaim_prob"]:
                        grid[y][x] = FOREST

    settlements.extend(new_settlements)


def _collapse(s, settlements, grid, params=None, rng=None):
    """Mark settlement as dead. Becomes ruin, plains, or forest depending on context."""
    if not s.alive:
        return
    s.alive = False

    if params is None:
        params = DEFAULT_PARAMS

    # Determine what the cell becomes
    W = len(grid[0])
    H = len(grid)
    collapse_to_plains_prob = params.get("collapse_to_plains_prob", 0.3)
    collapse_to_forest_prob = params.get("collapse_to_forest_prob", 0.15)

    roll = rng.random() if rng is not None else 0.5
    # Adjacent forest increases chance of reverting to forest
    adj_forest = sum(1 for nx, ny in _neighbors(s.x, s.y, W, H, diag=True)
                     if grid[ny][nx] == FOREST)
    forest_boost = adj_forest * 0.05

    if roll < collapse_to_forest_prob + forest_boost:
        grid[s.y][s.x] = FOREST
    elif roll < collapse_to_forest_prob + forest_boost + collapse_to_plains_prob:
        grid[s.y][s.x] = PLAINS
    else:
        grid[s.y][s.x] = RUIN

    # Disperse population to nearest friendly settlements
    if s.population > 0:
        friendly = [t for t in settlements
                    if t.alive and t.faction == s.faction and t is not s]
        if friendly:
            per = s.population * params.get("dispersal_fraction", 0.5) / len(friendly)
            for t in friendly:
                t.population += per


# ── Main simulation entry point ───────────────────────────────────────────────
def run_simulation(initial_grid, params, rng_seed):
    """Run one 50-year simulation. Returns final grid as list-of-lists."""
    rng  = np.random.default_rng(rng_seed)
    H    = len(initial_grid)
    W    = len(initial_grid[0])
    grid = [list(row) for row in initial_grid]          # mutable copy

    settlements = extract_settlements(grid, params)

    global_stress = params.get("global_stress_prob", 0.0)

    for year in range(50):
        _phase_growth    (grid, settlements, params, rng, W, H)
        _phase_conflict  (grid, settlements, params, rng, W, H)
        _phase_trade     (grid, settlements, params, rng, W, H)
        _phase_winter    (grid, settlements, params, rng, W, H)

        # Global stress events (disease, famine) — hits ALL settlements
        if global_stress > 0 and rng.random() < global_stress:
            stress_severity = params.get("global_stress_severity", 0.5)
            for s in settlements:
                if s.alive:
                    s.food *= (1.0 - stress_severity)
                    s.population *= (1.0 - stress_severity * 0.5)
                    if s.food < params["collapse_threshold"]:
                        _collapse(s, settlements, grid, params, rng)

        _phase_environment(grid, settlements, params, rng, W, H)
        settlements = [s for s in settlements if s.alive]

    return grid


def map_to_class(cell_value):
    if cell_value in (EMPTY, OCEAN, PLAINS):
        return 0
    elif cell_value == SETTLEMENT:
        return 1
    elif cell_value == PORT:
        return 2
    elif cell_value == RUIN:
        return 3
    elif cell_value == FOREST:
        return 4
    elif cell_value == MOUNTAIN:
        return 5
    return 0


def _run_single_sim(args):
    """Worker function for parallel MC — must be top-level for pickling."""
    initial_grid, params, seed = args
    return run_simulation(initial_grid, params, rng_seed=seed)


def monte_carlo(initial_grid, params, n_runs=500, n_workers=None):
    """Run n_runs simulations in parallel, return probability tensor (H, W, 6)."""
    H      = len(initial_grid)
    W      = len(initial_grid[0])
    counts = np.zeros((H, W, 6), dtype=np.float64)

    if n_workers is None:
        n_workers = max(1, cpu_count() - 1)

    args = [(initial_grid, params, seed) for seed in range(n_runs)]

    if n_workers > 1 and n_runs >= 4:
        with Pool(n_workers) as pool:
            results = pool.map(_run_single_sim, args, chunksize=max(1, n_runs // n_workers))
    else:
        results = [_run_single_sim(a) for a in args]

    for final_grid in results:
        for y in range(H):
            for x in range(W):
                counts[y, x, map_to_class(final_grid[y][x])] += 1

    total = counts.sum(axis=-1, keepdims=True)
    prob = np.where(total > 0, counts / total, 1.0 / 6.0)
    return prob


# ── Smoke test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("Running smoke test…")
    grid = [[OCEAN] * 40 for _ in range(40)]
    for y in range(1, 39):
        for x in range(1, 39):
            grid[y][x] = PLAINS
    grid[5][5]   = SETTLEMENT
    grid[10][10] = SETTLEMENT
    grid[3][5]   = FOREST
    grid[4][5]   = FOREST

    final = run_simulation(grid, DEFAULT_PARAMS, rng_seed=42)
    print("Smoke test passed. Settlement/port/ruin cells at end:")
    for y in range(40):
        for x in range(40):
            if final[y][x] in (SETTLEMENT, PORT, RUIN):
                code = {SETTLEMENT: "S", PORT: "P", RUIN: "R"}[final[y][x]]
                print(f"  ({x},{y}) = {code}")
