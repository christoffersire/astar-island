"""v7 Sim-Powered Multi-Scenario Adaptive Ensemble Pipeline.

Main entry point for the competition solver. Orchestrates:
1. Scenario generation (replay anchors + JAX gap-fill + v3 lookups + Markov)
2. Calibration queries (2 per seed, 10 total)
3. Decision gate (effective scenario count)
4. Targeted stochastic correction (remaining queries)
5. Ensemble blend + submit

Usage:
    export AINM_TOKEN="your_jwt_token"
    python pipeline_v7.py
"""
import json
import os
import sys
import time

import numpy as np
import requests

from shared_types import (
    Scenario, Observation, ScoredEnsemble,
    NUM_CLASSES, W, H, VP_SIZE,
    TERRAIN_TO_CLASS, OCEAN, MOUNTAIN,
)
from replay_scenarios import (
    build_replay_scenario_library,
    generate_all_scenarios,
)
from scenario_scorer import ScenarioScorer
from adaptive_planner import AdaptiveViewportPlanner
from ensemble_blender import (
    blend_scenarios,
    blend_and_finalize,
    compute_observed_regime_stats,
)

# ── Config ───────────────────────────────────────────────────────────────────

TOKEN = os.environ.get("AINM_TOKEN", "")
BASE = "https://api.ainm.no"
CALIBRATION_QUERIES_PER_SEED = 2
EXTRA_CALIBRATION_PER_SEED = 3
DECISION_GATE_THRESHOLD = 3.0     # effective_count below this = dominant
SCORER_TAU = 1.0

# ── API helpers ──────────────────────────────────────────────────────────────

session = requests.Session()
session.headers["Authorization"] = f"Bearer {TOKEN}"


def get_active_round():
    resp = session.get(f"{BASE}/astar-island/rounds")
    resp.raise_for_status()
    for r in resp.json():
        if r.get("status") == "active":
            return r
    raise RuntimeError("No active round found")


def get_round_detail(round_id):
    resp = session.get(f"{BASE}/astar-island/rounds/{round_id}")
    resp.raise_for_status()
    return resp.json()


def api_simulate(round_id, seed_index, vx, vy, vw=15, vh=15):
    for attempt in range(3):
        resp = session.post(f"{BASE}/astar-island/simulate", json={
            "round_id": round_id, "seed_index": seed_index,
            "viewport_x": vx, "viewport_y": vy,
            "viewport_width": vw, "viewport_height": vh,
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def api_submit(round_id, seed_index, prediction):
    save_dir = os.path.join("predictions", round_id)
    os.makedirs(save_dir, exist_ok=True)
    np.save(os.path.join(save_dir, f"seed_{seed_index}.npy"), prediction)

    for attempt in range(5):
        resp = session.post(f"{BASE}/astar-island/submit", json={
            "round_id": round_id, "seed_index": seed_index,
            "prediction": prediction.tolist(),
        })
        if resp.status_code == 429:
            time.sleep(2 ** attempt)
            continue
        resp.raise_for_status()
        return resp.json()
    resp.raise_for_status()


def update_observed_mask(mask, obs):
    for dy in range(obs.vh):
        for dx in range(obs.vw):
            y, x = obs.vy + dy, obs.vx + dx
            if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1]:
                mask[y, x] = True


# ── Main solver ──────────────────────────────────────────────────────────────

def solve():
    print("=" * 60)
    print("ASTAR ISLAND SOLVER v7")
    print("  Multi-Scenario Adaptive Ensemble")
    print("=" * 60)

    # ── Phase 0: Setup ────────────────────────────────────────
    print("\n[0] Fetching active round...")
    round_info = get_active_round()
    round_id = round_info["id"]
    detail = get_round_detail(round_id)
    initial_states = detail["initial_states"]
    n_seeds = len(initial_states)
    grid = initial_states[0]["grid"]
    grid_arr = np.asarray(grid)

    print(f"    Round: {round_id}")
    print(f"    Seeds: {n_seeds}, Grid: {grid_arr.shape}")

    # ── Phase 1: Build Scenarios ──────────────────────────────
    print("\n[1] Building scenario library...")
    t0 = time.time()

    # 1a. Replay-derived anchors + v3 lookups + Markov
    replay_library = build_replay_scenario_library()
    scenarios = generate_all_scenarios(grid, replay_library,
                                        include_v3=True, include_markov=True)
    print(f"    Replay+v3+Markov: {len(scenarios)} scenarios")

    # 1b. JAX gap-fill (optional)
    try:
        from jax_scenarios import build_gap_fill_params, generate_jax_scenarios
        base_params_file = "optimized_params_v2.json"
        if os.path.exists(base_params_file):
            with open(base_params_file) as f:
                base_params = json.load(f)
            gap_params = build_gap_fill_params(base_params)
            jax_scens = generate_jax_scenarios(grid, base_params, gap_params)
            scenarios.extend(jax_scens)
            print(f"    JAX gap-fill: {len(jax_scens)} scenarios")
    except ImportError:
        print("    JAX not available — using replay+v3 scenarios only")

    print(f"    Total: {len(scenarios)} scenarios ({time.time() - t0:.1f}s)")

    if not scenarios:
        print("ERROR: No scenarios generated. Falling back to v3.")
        _fallback_v3()
        return

    # ── Phase 2: Calibration Queries ──────────────────────────
    print(f"\n[2] Calibration ({CALIBRATION_QUERIES_PER_SEED}q × {n_seeds} seeds)...")
    scorer = ScenarioScorer(scenarios, tau=SCORER_TAU)
    planner = AdaptiveViewportPlanner(grid, vp_size=VP_SIZE)

    per_seed_obs = {i: [] for i in range(n_seeds)}
    per_seed_mask = {i: np.zeros((H, W), dtype=bool) for i in range(n_seeds)}

    for q_round in range(CALIBRATION_QUERIES_PER_SEED):
        for seed_idx in range(n_seeds):
            vx, vy, vw, vh = planner.plan_calibration_viewport(
                scenarios, scorer.get_weights(),
                per_seed_mask[seed_idx],
            )
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)

            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                              grid=result["grid"], seed_index=seed_idx)

            scorer.update(obs, grid)
            per_seed_obs[seed_idx].append(obs)
            update_observed_mask(per_seed_mask[seed_idx], obs)
            time.sleep(0.15)

    weights = scorer.get_weights()
    eff = scorer.effective_count()
    best_idx, best_w = scorer.best_scenario()
    print(f"    Best: {scenarios[best_idx].name} "
          f"(w={best_w:.3f}, eff={eff:.1f})")

    # ── Phase 3: Decision Gate ────────────────────────────────
    if eff >= DECISION_GATE_THRESHOLD:
        print(f"\n[3] Ambiguous regime (eff={eff:.1f}) — "
              f"extra calibration ({EXTRA_CALIBRATION_PER_SEED}q × {n_seeds})...")
        for q_round in range(EXTRA_CALIBRATION_PER_SEED):
            for seed_idx in range(n_seeds):
                vx, vy, vw, vh = planner.plan_calibration_viewport(
                    scenarios, scorer.get_weights(),
                    per_seed_mask[seed_idx],
                )
                vw = min(vw, W - vx)
                vh = min(vh, H - vy)

                result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
                obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                                  grid=result["grid"], seed_index=seed_idx)

                scorer.update(obs, grid)
                per_seed_obs[seed_idx].append(obs)
                update_observed_mask(per_seed_mask[seed_idx], obs)
                time.sleep(0.15)

        weights = scorer.get_weights()
        eff = scorer.effective_count()
        best_idx, best_w = scorer.best_scenario()
        print(f"    Updated: {scenarios[best_idx].name} "
              f"(w={best_w:.3f}, eff={eff:.1f})")
    else:
        print(f"\n[3] Dominant scenario found — skipping extra calibration")

    # ── Phase 4: Targeted Stochastic Correction ───────────────
    print(f"\n[4] Targeted correction...")
    ensemble_pred = blend_scenarios(scenarios, weights)

    for seed_idx in range(n_seeds):
        queries_used = len(per_seed_obs[seed_idx])
        queries_remaining = 50 - queries_used
        print(f"  Seed {seed_idx}: {queries_remaining} correction queries")

        for q in range(queries_remaining):
            vx, vy, vw, vh = planner.plan_correction_viewport(
                ensemble_pred, per_seed_mask[seed_idx],
            )
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)

            result = api_simulate(round_id, seed_idx, vx, vy, vw, vh)
            obs = Observation(vx=vx, vy=vy, vw=vw, vh=vh,
                              grid=result["grid"], seed_index=seed_idx)

            scorer.update(obs, grid)
            per_seed_obs[seed_idx].append(obs)
            update_observed_mask(per_seed_mask[seed_idx], obs)
            time.sleep(0.15)

    # Update weights after all correction queries
    weights = scorer.get_weights()

    # ── Phase 5: Submit ───────────────────────────────────────
    print(f"\n[5] Submitting predictions...")
    observed_stats = compute_observed_regime_stats(per_seed_obs, grid)
    print(f"    Observed regime stats: {observed_stats}")

    for seed_idx in range(n_seeds):
        prediction = blend_and_finalize(
            scenarios, weights,
            per_seed_obs[seed_idx],
            grid,
            observed_stats=observed_stats,
        )
        result = api_submit(round_id, seed_idx, prediction)
        print(f"    Seed {seed_idx}: submitted → {result}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"v7 complete!")
    print(f"  Scenarios: {len(scenarios)}")
    print(f"  Best: {scenarios[best_idx].name} (w={best_w:.3f})")
    print(f"  Effective count: {eff:.1f}")
    print(f"  Observed survival: {observed_stats.get('survival', 'N/A')}")
    total_queries = sum(len(obs) for obs in per_seed_obs.values())
    print(f"  Total queries used: {total_queries}")
    print(f"=" * 60)


def _fallback_v3():
    """Fall back to v3 solver on main branch."""
    print("FALLBACK: Running v3 solver...")
    try:
        from solve_v2 import solve as solve_v3
        solve_v3()
    except ImportError:
        print("ERROR: v3 solver not available (solve_v2.py). Cannot proceed.")
        sys.exit(1)


if __name__ == "__main__":
    solve()
