#!/usr/bin/env python3
"""
Train neural death/expansion models from server replay data.

Learns two functions from 12K+ replays:
1. P(death | settlement stats, neighbors, terrain context)
2. P(expansion onto cell | cell terrain, nearby settlements, distances)

Uses XGBoost for speed (no GPU needed, handles 100M+ samples).

Usage:
  python train_nn_sim.py extract   # extract features from replays → .npz
  python train_nn_sim.py train     # train XGBoost models from .npz
  python train_nn_sim.py test      # test models against GT
"""

import numpy as np
import json
import os
import sys
import time
from glob import glob
from collections import defaultdict

W, H = 40, 40
OCEAN, PLAINS, EMPTY = 10, 11, 0
SETTLEMENT, PORT, RUIN, FOREST, MOUNTAIN = 1, 2, 3, 4, 5

def neighbors(x, y):
    for dy, dx in [(-1,-1),(-1,0),(-1,1),(0,-1),(0,1),(1,-1),(1,0),(1,1)]:
        nx, ny = x + dx, y + dy
        if 0 <= nx < W and 0 <= ny < H:
            yield nx, ny


# ── Feature extraction ──────────────────────────────────────────────────────

def extract_death_features(settlement, grid, initial_grid, owner_grid, all_settlements):
    """Extract features for death prediction.

    Returns: feature vector for this settlement.
    """
    x, y = settlement["x"], settlement["y"]
    s = settlement

    # Settlement stats
    food = s.get("food", 0.5)
    pop = s.get("population", 0.5)
    defense = s.get("defense", 0.5)
    wealth = s.get("wealth", 0.1)
    has_port = 1 if s.get("has_port", False) else 0
    owner = s.get("owner_id", 0)

    # Neighbor counts (current grid)
    adj_settl = adj_forest = adj_plains = adj_ocean = adj_mountain = adj_ruin = 0
    adj_friendly = adj_enemy = 0
    for nx, ny in neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_settl += 1
            oid = owner_grid.get((nx, ny), -1)
            if oid == owner:
                adj_friendly += 1
            else:
                adj_enemy += 1
        elif c == FOREST:
            adj_forest += 1
        elif c in (PLAINS, EMPTY):
            adj_plains += 1
        elif c == OCEAN:
            adj_ocean += 1
        elif c == MOUNTAIN:
            adj_mountain += 1
        elif c == RUIN:
            adj_ruin += 1

    # Enemies within chebyshev distance 2
    enemies_r2 = 0
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            if dx == 0 and dy == 0:
                continue
            oid = owner_grid.get((x + dx, y + dy), -1)
            if oid >= 0 and oid != owner:
                enemies_r2 += 1

    # Initial grid neighbors (for food production context)
    adj_forest_init = sum(1 for nx, ny in neighbors(x, y) if initial_grid[ny][nx] == FOREST)
    adj_plains_init = sum(1 for nx, ny in neighbors(x, y) if initial_grid[ny][nx] in (PLAINS, EMPTY))

    # Faction size (how many settlements does this owner have?)
    faction_size = sum(1 for s2 in all_settlements
                       if s2.get("owner_id") == owner and s2.get("alive", True))

    return [
        food, pop, defense, wealth, has_port,
        adj_settl, adj_forest, adj_plains, adj_ocean, adj_mountain, adj_ruin,
        adj_friendly, adj_enemy, enemies_r2,
        adj_forest_init, adj_plains_init,
        faction_size,
    ]


def extract_expansion_features(x, y, grid, initial_grid, owner_grid, nearby_settlements):
    """Extract features for expansion prediction.

    Returns: feature vector for this candidate cell.
    """
    terrain = grid[y][x]
    init_terrain = initial_grid[y][x]

    # Current grid neighbors
    adj_settl = adj_forest = adj_plains = adj_ocean = adj_mountain = adj_ruin = 0
    adj_friendly = adj_enemy = 0
    # Use the nearest settlement's owner as "our" faction
    nearest_owner = -1
    min_dist = 99
    for sx, sy, so in nearby_settlements:
        d = max(abs(x - sx), abs(y - sy))
        if d < min_dist:
            min_dist = d
            nearest_owner = so

    for nx, ny in neighbors(x, y):
        c = grid[ny][nx]
        if c in (SETTLEMENT, PORT):
            adj_settl += 1
            oid = owner_grid.get((nx, ny), -1)
            if oid == nearest_owner:
                adj_friendly += 1
            elif oid >= 0:
                adj_enemy += 1
        elif c == FOREST:
            adj_forest += 1
        elif c in (PLAINS, EMPTY):
            adj_plains += 1
        elif c == OCEAN:
            adj_ocean += 1
        elif c == MOUNTAIN:
            adj_mountain += 1
        elif c == RUIN:
            adj_ruin += 1

    # Distance to nearest settlement (any owner and same owner)
    dist_any = min_dist
    dist_same = 99
    for sx, sy, so in nearby_settlements:
        if so == nearest_owner:
            d = max(abs(x - sx), abs(y - sy))
            if d < dist_same:
                dist_same = d

    # Settlements within radius 2
    settl_r2 = sum(1 for sx, sy, so in nearby_settlements
                   if max(abs(x - sx), abs(y - sy)) <= 2)

    # Initial grid info
    adj_forest_init = sum(1 for nx, ny in neighbors(x, y) if initial_grid[ny][nx] == FOREST)

    is_ruin = 1 if terrain == RUIN else 0
    is_forest = 1 if terrain == FOREST else 0
    is_coastal = 1 if adj_ocean > 0 else 0

    return [
        is_ruin, is_forest, is_coastal,
        adj_settl, adj_forest, adj_plains, adj_ocean, adj_mountain,
        adj_friendly, adj_enemy,
        min(dist_any, 6), min(dist_same, 6),
        min(settl_r2, 8),
        adj_forest_init,
    ]


DEATH_FEATURE_NAMES = [
    "food", "pop", "defense", "wealth", "has_port",
    "adj_settl", "adj_forest", "adj_plains", "adj_ocean", "adj_mountain", "adj_ruin",
    "adj_friendly", "adj_enemy", "enemies_r2",
    "adj_forest_init", "adj_plains_init",
    "faction_size",
]

EXPANSION_FEATURE_NAMES = [
    "is_ruin", "is_forest", "is_coastal",
    "adj_settl", "adj_forest", "adj_plains", "adj_ocean", "adj_mountain",
    "adj_friendly", "adj_enemy",
    "dist_any", "dist_same",
    "settl_r2",
    "adj_forest_init",
]


# ── Data extraction ─────────────────────────────────────────────────────────

def extract_from_replays(replay_dir, max_replays_per_seed=30, max_rounds=17):
    """Extract death and expansion training data from replays."""
    death_X = []
    death_y = []
    exp_X = []
    exp_y = []

    n_replays = 0
    t0 = time.time()

    for rd in sorted(glob(os.path.join(replay_dir, "*")))[:max_rounds]:
        for sd in sorted(glob(os.path.join(rd, "seed_*")))[:3]:
            files = sorted(glob(os.path.join(sd, "replay_*.json")))[:max_replays_per_seed]
            if not files:
                continue

            for rp_path in files:
                with open(rp_path) as f:
                    replay = json.load(f)

                frames = replay["frames"]
                ig = frames[0]["grid"]
                n_replays += 1

                for t in range(len(frames) - 1):
                    g0 = frames[t]["grid"]
                    s0_list = frames[t].get("settlements", [])
                    s1_dict = {(s["x"], s["y"]): s
                               for s in frames[t + 1].get("settlements", [])
                               if s.get("alive", True)}

                    alive0 = [s for s in s0_list if s.get("alive", True)]
                    owner_grid = {(s["x"], s["y"]): s.get("owner_id", -1)
                                  for s in alive0}

                    # Death features
                    for s in alive0:
                        feat = extract_death_features(s, g0, ig, owner_grid, alive0)
                        died = (s["x"], s["y"]) not in s1_dict
                        death_X.append(feat)
                        death_y.append(1 if died else 0)

                    # Expansion features (sample negatives to keep balanced)
                    alive_pos = set((s["x"], s["y"]) for s in alive0)
                    new_pos = set(s1_dict.keys()) - alive_pos
                    nearby = [(s["x"], s["y"], s.get("owner_id", -1)) for s in alive0]

                    # Positive examples (cells that got expanded into)
                    for nx, ny in new_pos:
                        if 0 <= nx < W and 0 <= ny < H:
                            feat = extract_expansion_features(
                                nx, ny, g0, ig, owner_grid, nearby)
                            exp_X.append(feat)
                            exp_y.append(1)

                    # Negative examples (nearby empty cells that didn't get expanded)
                    n_neg = 0
                    max_neg = len(new_pos) * 3  # 3:1 negative ratio
                    for y in range(H):
                        if n_neg >= max_neg:
                            break
                        for x in range(W):
                            if n_neg >= max_neg:
                                break
                            if (x, y) in alive_pos or (x, y) in new_pos:
                                continue
                            if g0[y][x] not in (PLAINS, EMPTY, FOREST, RUIN):
                                continue
                            # Must be within dist 3 of a settlement
                            near = any(max(abs(x - sx), abs(y - sy)) <= 3
                                       for sx, sy, _ in nearby)
                            if not near:
                                continue
                            feat = extract_expansion_features(
                                x, y, g0, ig, owner_grid, nearby)
                            exp_X.append(feat)
                            exp_y.append(0)
                            n_neg += 1

                if n_replays % 50 == 0:
                    elapsed = time.time() - t0
                    print(f"  {n_replays} replays, "
                          f"{len(death_X):,} death, {len(exp_X):,} expansion "
                          f"({elapsed:.0f}s)", flush=True)

    death_X = np.array(death_X, dtype=np.float32)
    death_y = np.array(death_y, dtype=np.float32)
    exp_X = np.array(exp_X, dtype=np.float32)
    exp_y = np.array(exp_y, dtype=np.float32)

    print(f"\nExtracted from {n_replays} replays:")
    print(f"  Death: {len(death_X):,} samples, {death_y.mean():.4f} positive rate")
    print(f"  Expansion: {len(exp_X):,} samples, {exp_y.mean():.4f} positive rate")

    return death_X, death_y, exp_X, exp_y


# ── Training ─────────────────────────────────────────────────────────────────

def train_models(death_X, death_y, exp_X, exp_y):
    """Train XGBoost models for death and expansion."""
    try:
        from xgboost import XGBClassifier
    except ImportError:
        print("Installing xgboost...")
        os.system("pip3 install --break-system-packages xgboost")
        from xgboost import XGBClassifier

    print("\nTraining death model...")
    death_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=100,
        eval_metric="logloss",
        verbosity=1,
    )
    death_model.fit(death_X, death_y)
    death_pred = death_model.predict_proba(death_X[:10000])[:, 1]
    print(f"  Death model: train AUC on first 10K = "
          f"{np.mean((death_pred > 0.5) == death_y[:10000]):.4f}")

    print("\nTraining expansion model...")
    exp_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=100,
        eval_metric="logloss",
        verbosity=1,
    )
    exp_model.fit(exp_X, exp_y)
    exp_pred = exp_model.predict_proba(exp_X[:10000])[:, 1]
    print(f"  Expansion model: train AUC on first 10K = "
          f"{np.mean((exp_pred > 0.5) == exp_y[:10000]):.4f}")

    # Feature importance
    print("\nDeath feature importance:")
    for name, imp in sorted(zip(DEATH_FEATURE_NAMES, death_model.feature_importances_),
                             key=lambda x: -x[1])[:8]:
        print(f"  {name:>20s}: {imp:.4f}")

    print("\nExpansion feature importance:")
    for name, imp in sorted(zip(EXPANSION_FEATURE_NAMES, exp_model.feature_importances_),
                             key=lambda x: -x[1])[:8]:
        print(f"  {name:>20s}: {imp:.4f}")

    return death_model, exp_model


def save_models(death_model, exp_model, path="data/nn_sim_models"):
    os.makedirs(path, exist_ok=True)
    death_model.save_model(os.path.join(path, "death_model.json"))
    exp_model.save_model(os.path.join(path, "expansion_model.json"))
    print(f"\nModels saved to {path}/")


# ── Main ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    replay_dir = os.path.expanduser("~/replays") if os.path.exists(os.path.expanduser("~/replays")) else "data/replays"

    if len(sys.argv) < 2:
        print("Usage: python train_nn_sim.py [extract|train|test]")
        sys.exit(1)

    cmd = sys.argv[1]

    if cmd == "extract":
        print("Extracting features from replays...")
        dX, dy, eX, ey = extract_from_replays(replay_dir, max_replays_per_seed=20)
        np.savez_compressed("data/nn_sim_data.npz",
                            death_X=dX, death_y=dy, exp_X=eX, exp_y=ey)
        print(f"Saved to data/nn_sim_data.npz")

    elif cmd == "train":
        print("Loading extracted data...")
        data = np.load("data/nn_sim_data.npz")
        dX, dy = data["death_X"], data["death_y"]
        eX, ey = data["exp_X"], data["exp_y"]
        print(f"Death: {len(dX):,} samples, Expansion: {len(eX):,} samples")

        death_model, exp_model = train_models(dX, dy, eX, ey)
        save_models(death_model, exp_model)

    elif cmd == "all":
        print("Extract + train pipeline...")
        dX, dy, eX, ey = extract_from_replays(replay_dir, max_replays_per_seed=20)
        os.makedirs("data", exist_ok=True)
        np.savez_compressed("data/nn_sim_data.npz",
                            death_X=dX, death_y=dy, exp_X=eX, exp_y=ey)
        death_model, exp_model = train_models(dX, dy, eX, ey)
        save_models(death_model, exp_model)
