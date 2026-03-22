#!/usr/bin/env python3
"""
ML-powered simulator: uses XGBoost death/expansion models trained on server replays.

Replaces the hand-coded death and expansion rules in sim_v5 with learned models
that directly predict P(death) and P(expansion) from cell/settlement features.

This should match the server's spatial patterns much better than hand-coded rules
because the models learn the actual decision function from 10K+ replay observations.
"""

import numpy as np
import os
import json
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
        self.x, self.y = x, y
        self.pop, self.food, self.wealth, self.defense = pop, food, wealth, defense
        self.has_port, self.alive, self.owner_id = has_port, True, owner_id


# Constants from sim_v5 (stable across rounds)
INIT_POP_MEAN, INIT_POP_STD = 0.98, 0.27
INIT_FOOD_MEAN, INIT_FOOD_STD = 0.56, 0.15
INIT_WEALTH_MEAN, INIT_WEALTH_STD = 0.30, 0.11
INIT_DEFENSE_MEAN, INIT_DEFENSE_STD = 0.41, 0.12

CHILD_POP, CHILD_FOOD, CHILD_WEALTH, CHILD_DEFENSE = 0.454, 0.186, 0.018, 0.177
EXPANSION_DIST = np.array([0.765, 0.199, 0.032, 0.004])
EXPANSION_DIST /= EXPANSION_DIST.sum()

RUIN_TO_SETTLEMENT = 0.475
RUIN_TO_PLAINS = 0.344
RUIN_TO_FOREST = 0.168

TRADE_RANGE = 8
TRADE_FOOD = 0.005
TRADE_WEALTH = 0.01

DEFAULT_HIDDEN = {
    "food_intercept": 0.355,
    "food_forest": 0.014,
    "food_plains": 0.010,
    "food_pop_coeff": -0.105,
    "food_decay": -0.388,
    "defense_growth": 0.023,
    "port_rate": 0.038,
    "expansion_rate": 0.055,
    "conquest_rate": 0.003,
    "conquest_range": 3,
}


def load_ml_models(model_dir="data/nn_sim_models"):
    """Load trained XGBoost death and expansion models."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None, None

    death_path = os.path.join(model_dir, "death_model.json")
    exp_path = os.path.join(model_dir, "expansion_model.json")

    if not os.path.exists(death_path) or not os.path.exists(exp_path):
        return None, None

    death_model = XGBClassifier()
    death_model.load_model(death_path)
    exp_model = XGBClassifier()
    exp_model.load_model(exp_path)

    return death_model, exp_model


def simulate_one(initial_grid, hidden, rng, years=50,
                 death_model=None, exp_model=None):
    """Run one simulation using ML models for death/expansion decisions."""
    grid = [row[:] for row in initial_grid]
    h = {**DEFAULT_HIDDEN, **hidden}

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
                    has_port=(t == PORT), owner_id=owner_id,
                )
                settlements.append(s)
                owner_id += 1

    active_ruins = {}

    for year in range(years):
        alive = [s for s in settlements if s.alive]
        if not alive:
            break

        # ── Phase 1: Growth (same as sim_v5) ─────────────────────────
        for s in alive:
            adj_f = sum(1 for nx, ny in neighbors(s.x, s.y) if initial_grid[ny][nx] == FOREST)
            adj_p = sum(1 for nx, ny in neighbors(s.x, s.y) if initial_grid[ny][nx] in (PLAINS, EMPTY))
            delta_food = (h["food_intercept"] + h["food_forest"] * adj_f +
                          h["food_plains"] * adj_p + h["food_pop_coeff"] * s.pop +
                          h["food_decay"] * s.food + rng.normal(0, 0.05))
            s.food = max(0, s.food + delta_food)
            pg = 1.05 + (0.01 * min(s.food - 0.5, 0.5) if s.food > 0.5 else 0.02 * s.food - 0.02)
            s.pop = max(0.05, s.pop * pg + rng.normal(0, 0.01))
            s.defense = min(1.0, s.defense + h["defense_growth"] + rng.normal(0, 0.005))
            if not s.has_port:
                adj_o = sum(1 for nx, ny in neighbors(s.x, s.y) if grid[ny][nx] == OCEAN)
                if adj_o > 0 and rng.random() < h["port_rate"]:
                    s.has_port = True
                    grid[s.y][s.x] = PORT

        # ── Phase 2: Expansion (ML-powered if available) ──────────────
        alive = [s for s in settlements if s.alive]
        occupied = {(s.x, s.y) for s in alive}
        owner_grid = {(s.x, s.y): s.owner_id for s in alive}

        ramp = min(1.0, 0.5 + 0.5 * year / h.get("expansion_ramp_years", 5))

        if exp_model is not None:
            # ML expansion: score all candidate cells, probabilistically select
            candidates = []
            features = []
            nearby = [(s.x, s.y, s.owner_id) for s in alive]

            for s in alive:
                if rng.random() >= h["expansion_rate"] * ramp:
                    continue
                # Find candidate cells within dist 1-4
                for dist in range(1, 5):
                    for dy in range(-dist, dist + 1):
                        for dx in range(-dist, dist + 1):
                            if max(abs(dx), abs(dy)) != dist:
                                continue
                            nx, ny = s.x + dx, s.y + dy
                            if (0 <= nx < W and 0 <= ny < H and
                                    (nx, ny) not in occupied and
                                    grid[ny][nx] in (PLAINS, EMPTY, FOREST, RUIN)):
                                feat = _exp_features(nx, ny, grid, initial_grid,
                                                      owner_grid, nearby)
                                candidates.append((nx, ny, s.owner_id))
                                features.append(feat)

            if candidates:
                feat_arr = np.array(features, dtype=np.float32)
                probs = exp_model.predict_proba(feat_arr)[:, 1]

                # Select expansions probabilistically
                for i, (nx, ny, oid) in enumerate(candidates):
                    if (nx, ny) in occupied:
                        continue
                    if rng.random() < probs[i]:
                        new_s = Settlement(
                            nx, ny, CHILD_POP + rng.normal(0, 0.05),
                            max(0, CHILD_FOOD + rng.normal(0, 0.09)),
                            max(0, CHILD_WEALTH + rng.normal(0, 0.02)),
                            CHILD_DEFENSE + rng.normal(0, 0.02),
                            False, oid)
                        settlements.append(new_s)
                        occupied.add((nx, ny))
                        grid[ny][nx] = SETTLEMENT
        else:
            # Fallback: sim_v5 expansion
            for s in alive:
                if rng.random() >= h["expansion_rate"] * ramp:
                    continue
                dist = rng.choice(len(EXPANSION_DIST), p=EXPANSION_DIST) + 1
                cands = []
                for dy in range(-dist, dist + 1):
                    for dx in range(-dist, dist + 1):
                        if max(abs(dx), abs(dy)) != dist:
                            continue
                        nx, ny = s.x + dx, s.y + dy
                        if (0 <= nx < W and 0 <= ny < H and (nx, ny) not in occupied):
                            t = grid[ny][nx]
                            if t in (PLAINS, EMPTY):
                                cands.append((nx, ny, 1.0))
                            elif t == RUIN:
                                cands.append((nx, ny, 1.0))
                            elif t == FOREST:
                                cands.append((nx, ny, 0.4))
                if cands:
                    ws = np.array([c[2] for c in cands])
                    ws /= ws.sum()
                    idx = rng.choice(len(cands), p=ws)
                    nx, ny, _ = cands[idx]
                    new_s = Settlement(nx, ny, CHILD_POP, CHILD_FOOD, CHILD_WEALTH,
                                       CHILD_DEFENSE, False, s.owner_id)
                    settlements.append(new_s)
                    occupied.add((nx, ny))
                    grid[ny][nx] = SETTLEMENT

        # ── Phase 3: Conflict (same as sim_v5) ───────────────────────
        alive = [s for s in settlements if s.alive]
        pos_to_s = {(s.x, s.y): s for s in alive}
        cr = int(h["conquest_range"])
        for s in alive:
            if rng.random() >= h["conquest_rate"] * len(alive):
                continue
            targets = [pos_to_s.get((s.x + dx, s.y + dy))
                       for dy in range(-cr, cr + 1) for dx in range(-cr, cr + 1)
                       if not (dx == 0 and dy == 0)]
            targets = [t for t in targets if t and t.alive and t.owner_id != s.owner_id]
            if targets:
                target = targets[rng.integers(len(targets))]
                if s.pop > target.defense * 2 * rng.random() * 2:
                    target.defense *= 0.74
                    target.pop *= 0.85
                    target.owner_id = s.owner_id

        # ── Phase 4: Trade (same as sim_v5) ──────────────────────────
        alive = [s for s in settlements if s.alive]
        ports = [s for s in alive if s.has_port]
        for i, p1 in enumerate(ports):
            for p2 in ports[i + 1:]:
                if max(abs(p1.x - p2.x), abs(p1.y - p2.y)) <= TRADE_RANGE:
                    p1.food += TRADE_FOOD
                    p2.food += TRADE_FOOD
                    p1.wealth += TRADE_WEALTH
                    p2.wealth += TRADE_WEALTH

        # ── Phase 5: Death (ML-powered if available) ──────────────────
        alive = [s for s in settlements if s.alive]
        owner_grid = {(s.x, s.y): s.owner_id for s in alive}

        if death_model is not None:
            features = []
            for s in alive:
                feat = _death_features(s, grid, initial_grid, owner_grid, alive)
                features.append(feat)

            feat_arr = np.array(features, dtype=np.float32)
            death_probs = death_model.predict_proba(feat_arr)[:, 1]

            for i, s in enumerate(alive):
                if rng.random() < death_probs[i]:
                    s.alive = False
                    grid[s.y][s.x] = RUIN
                    active_ruins[(s.x, s.y)] = year
        else:
            # Fallback: sim_v5 LUT death model
            from sim_v5 import DEATH_BY_FOOD, DEATH_BY_DEFENSE, DEATH_BY_ENEMIES
            base_death = h.get("base_death_rate", 0.06)
            for s in alive:
                ne = 0
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        if dx == 0 and dy == 0:
                            continue
                        oid = owner_grid.get((s.x + dx, s.y + dy))
                        if oid is not None and oid != s.owner_id:
                            ne += 1
                ne = min(ne, 5)
                fb = min(max(round(s.food, 1), 0.0), 1.0)
                db = min(max(round(s.defense, 1), 0.0), 1.0)
                p = min(0.9, base_death * DEATH_BY_FOOD.get(fb, 1) *
                        DEATH_BY_DEFENSE.get(db, 1) * DEATH_BY_ENEMIES.get(ne, 2.5))
                if rng.random() < p:
                    s.alive = False
                    grid[s.y][s.x] = RUIN
                    active_ruins[(s.x, s.y)] = year

        # ── Phase 6: Ruin resolution (same as sim_v5) ────────────────
        to_remove = []
        occupied = {(s.x, s.y) for s in settlements if s.alive}
        for (rx, ry), cy in active_ruins.items():
            if year - cy < 1:
                continue
            r = rng.random()
            if r < RUIN_TO_SETTLEMENT and (rx, ry) not in occupied:
                no = 0
                md = 999
                for s2 in settlements:
                    if s2.alive:
                        d = max(abs(s2.x - rx), abs(s2.y - ry))
                        if d < md:
                            md = d
                            no = s2.owner_id
                new_s = Settlement(rx, ry, CHILD_POP, CHILD_FOOD, CHILD_WEALTH,
                                   CHILD_DEFENSE, False, no)
                settlements.append(new_s)
                occupied.add((rx, ry))
                grid[ry][rx] = SETTLEMENT
            elif r < RUIN_TO_SETTLEMENT + RUIN_TO_PLAINS:
                grid[ry][rx] = PLAINS
            elif r < RUIN_TO_SETTLEMENT + RUIN_TO_PLAINS + RUIN_TO_FOREST:
                grid[ry][rx] = FOREST
            else:
                grid[ry][rx] = PLAINS
            to_remove.append((rx, ry))
        for pos in to_remove:
            del active_ruins[pos]

    return grid


def _death_features(s, grid, initial_grid, owner_grid, all_alive):
    """Extract death features matching train_nn_sim.py format."""
    x, y = s.x, s.y
    adj_s = adj_f = adj_p = adj_o = adj_m = adj_r = 0
    adj_fr = adj_en = 0
    for nx, ny in neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_s += 1
            oid = owner_grid.get((nx, ny), -1)
            if oid == s.owner_id:
                adj_fr += 1
            else:
                adj_en += 1
        elif c == FOREST:
            adj_f += 1
        elif c in (PLAINS, EMPTY):
            adj_p += 1
        elif c == OCEAN:
            adj_o += 1
        elif c == MOUNTAIN:
            adj_m += 1
        elif c == RUIN:
            adj_r += 1

    ne2 = 0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx == 0 and dy == 0:
                continue
            oid = owner_grid.get((x + dx, y + dy), -1)
            if oid >= 0 and oid != s.owner_id:
                ne2 += 1

    adj_fi = sum(1 for nx, ny in neighbors(x, y) if initial_grid[ny][nx] == FOREST)
    adj_pi = sum(1 for nx, ny in neighbors(x, y) if initial_grid[ny][nx] in (PLAINS, EMPTY))
    fsize = sum(1 for s2 in all_alive if s2.owner_id == s.owner_id)

    return [s.food, s.pop, s.defense, s.wealth, 1 if s.has_port else 0,
            adj_s, adj_f, adj_p, adj_o, adj_m, adj_r,
            adj_fr, adj_en, ne2, adj_fi, adj_pi, fsize]


def _exp_features(x, y, grid, initial_grid, owner_grid, nearby):
    """Extract expansion features matching train_nn_sim.py format."""
    terrain = grid[y][x]
    adj_s = adj_f = adj_p = adj_o = adj_m = 0
    adj_fr = adj_en = 0
    nearest_owner = -1
    min_d = 99
    for sx, sy, so in nearby:
        d = max(abs(x - sx), abs(y - sy))
        if d < min_d:
            min_d = d
            nearest_owner = so

    for nx, ny in neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_s += 1
            oid = owner_grid.get((nx, ny), -1)
            if oid == nearest_owner:
                adj_fr += 1
            elif oid >= 0:
                adj_en += 1
        elif c == FOREST:
            adj_f += 1
        elif c in (PLAINS, EMPTY):
            adj_p += 1
        elif c == OCEAN:
            adj_o += 1
        elif c == MOUNTAIN:
            adj_m += 1

    dist_same = 99
    for sx, sy, so in nearby:
        if so == nearest_owner:
            d = max(abs(x - sx), abs(y - sy))
            if d < dist_same:
                dist_same = d
    s_r2 = sum(1 for sx, sy, _ in nearby if max(abs(x - sx), abs(y - sy)) <= 2)
    adj_fi = sum(1 for nx, ny in neighbors(x, y) if initial_grid[ny][nx] == FOREST)

    return [1 if terrain == RUIN else 0, 1 if terrain == FOREST else 0,
            1 if adj_o > 0 else 0,
            adj_s, adj_f, adj_p, adj_o, adj_m, adj_fr, adj_en,
            min(min_d, 6), min(dist_same, 6), min(s_r2, 8), adj_fi]


def map_to_class(v):
    if v in (EMPTY, OCEAN, PLAINS):
        return 0
    return {SETTLEMENT: 1, PORT: 2, RUIN: 3, FOREST: 4, MOUNTAIN: 5}.get(v, 0)


def monte_carlo(initial_grid, hidden=None, n_runs=500, death_model=None, exp_model=None):
    if hidden is None:
        hidden = {}
    counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
    for run in range(n_runs):
        rng = np.random.default_rng(run * 31337 + 42)
        final = simulate_one(initial_grid, hidden, rng, death_model=death_model,
                              exp_model=exp_model)
        for y in range(H):
            for x in range(W):
                counts[y, x, map_to_class(final[y][x])] += 1
    tensor = counts / n_runs
    tensor = np.maximum(tensor, MIN_PROB)
    tensor /= tensor.sum(axis=-1, keepdims=True)
    return tensor
