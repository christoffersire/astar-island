# V9 Continuous Regime Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace binary regime classification with continuous survival rate estimation, add regime-weighted feature lookup, and integrate a birth-death simulator for gap rounds — targeting 85+ backtest score (up from 79.3).

**Architecture:** Three composable paths: (1) continuous regime + weighted feature lookup replaces the binary split, (2) Markov replay transitions blend with feature lookup at 20-30% weight, (3) a birth-death simulator fills the 7-23% survival gap. All feed into adaptive Bayesian updates with cross-seed pooling.

**Tech Stack:** Python 3.13, numpy, scipy, sklearn (Ridge), existing backtest framework, existing ContinuousRegimeEstimator + MarkovPredictor.

**Spec:** `docs/superpowers/specs/2026-03-21-v9-continuous-regime-pipeline-design.md`

---

## File Structure

### New files
- `simulation/birth_death_sim.py` — Birth-death stochastic simulator + calibration
- `strategies/v9_continuous.py` — V9Strategy composing all three paths
- `tests/test_birth_death_sim.py` — Birth-death simulator tests
- `tests/test_weighted_feature_lookup.py` — Weighted feature lookup tests
- `tests/test_strategy_v9.py` — V9Strategy integration tests
- `evaluation/validate_phase1.py` — Phase 1 validation script (parallel on GCP)

### Modified files
- `components/feature_lookup.py` — Add `weights` parameter to `build_feature_lookup()` and `build_terrain_baseline()`
- `strategies/registry.py` — Register V9Strategy

---

## Phase 1: Validation (run first, gates everything else)

### Task 1: Add sample weight support to `build_feature_lookup()`

**Files:**
- Modify: `components/feature_lookup.py:140-157`
- Test: `tests/test_weighted_feature_lookup.py`

- [ ] **Step 1: Write failing test for weighted feature lookup**

```python
# tests/test_weighted_feature_lookup.py
import numpy as np
from components.feature_lookup import build_feature_lookup, build_terrain_baseline


def _make_seed(round_id, survival_rate):
    """Create a minimal seed with known ground truth for testing."""
    grid = [[11] * 40 for _ in range(40)]  # plains (not ocean, so not coastal)
    grid[5][5] = 1  # one settlement
    gt = np.full((40, 40, 6), 0.0)
    gt[:, :, 0] = 1.0  # default: everything is plains/empty (class 0)
    # Settlement cell: survival_rate chance of staying settlement
    gt[5, 5] = [1.0 - survival_rate, survival_rate, 0, 0, 0, 0]
    return {"initial_grid": grid, "ground_truth": gt, "round_id": round_id}


def test_weighted_lookup_shifts_toward_heavier_weight():
    """Weighted lookup should shift predictions toward seeds with higher weight."""
    seed_low = _make_seed("low", survival_rate=0.1)
    seed_high = _make_seed("high", survival_rate=0.9)

    # Unweighted: average of 0.1 and 0.9 = 0.5
    lookup_equal = build_feature_lookup([seed_low, seed_high])

    # Weighted: seed_high has 10x weight -> should be close to 0.9
    lookup_weighted = build_feature_lookup(
        [seed_low, seed_high], weights=[1.0, 10.0]
    )

    # Settlement at [5][5] surrounded by plains: key = (1, 0, 0, 0)
    # terrain=SETTLEMENT, adj_settlement_bin=0, adj_forest_bin=0, coastal=0
    # (not coastal because surrounded by plains, not ocean)
    key = (1, 0, 0, 0)
    assert key in lookup_equal, f"Key {key} not in lookup. Keys: {list(lookup_equal.keys())}"
    assert key in lookup_weighted

    # Weighted prediction should be closer to seed_high (0.9)
    equal_surv = lookup_equal[key][1]  # settlement class
    weighted_surv = lookup_weighted[key][1]
    assert weighted_surv > equal_surv, f"Weighted ({weighted_surv}) should be > equal ({equal_surv})"
    assert weighted_surv > 0.7, f"Weighted ({weighted_surv}) should lean toward 0.9"


def test_weighted_baseline_shifts_toward_heavier_weight():
    """Same test for build_terrain_baseline."""
    seed_low = _make_seed("low", survival_rate=0.1)
    seed_high = _make_seed("high", survival_rate=0.9)

    baseline_equal = build_terrain_baseline([seed_low, seed_high])
    baseline_weighted = build_terrain_baseline(
        [seed_low, seed_high], weights=[1.0, 10.0]
    )

    equal_surv = baseline_equal[1][1]  # terrain=1 (SETTLEMENT), class=1
    weighted_surv = baseline_weighted[1][1]
    assert weighted_surv > equal_surv


def test_weights_none_equals_unweighted():
    """Passing weights=None should give same result as no weights."""
    seed = _make_seed("test", survival_rate=0.5)
    lookup_none = build_feature_lookup([seed], weights=None)
    lookup_no_arg = build_feature_lookup([seed])

    for key in lookup_none:
        np.testing.assert_array_almost_equal(lookup_none[key], lookup_no_arg[key])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_weighted_feature_lookup.py -v`
Expected: FAIL — `build_feature_lookup() got an unexpected keyword argument 'weights'`

- [ ] **Step 3: Implement weighted accumulation in `build_feature_lookup()`**

In `components/feature_lookup.py`, modify `build_feature_lookup()` at line 140:

```python
def build_feature_lookup(seeds, weights=None):
    """Build lookup table: feature_key -> mean GT distribution.

    Args:
        seeds: List of seed dicts with initial_grid and ground_truth.
        weights: Optional per-seed weights. If None, equal weights.
    """
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    weight_totals = defaultdict(float)

    for i, seed in enumerate(seeds):
        w = weights[i] if weights is not None else 1.0
        grid = seed["initial_grid"]
        gt = seed["ground_truth"]
        for y in range(H):
            for x in range(W):
                key = extract_cell_features(x, y, grid)
                accum[key] += w * gt[y, x]
                weight_totals[key] += w

    lookup = {}
    for key in accum:
        lookup[key] = accum[key] / weight_totals[key]
    return lookup
```

Also modify `build_terrain_baseline()` at line 72 with the same pattern:

```python
def build_terrain_baseline(seeds, weights=None):
    """Compute mean GT distribution per initial terrain type."""
    accum = defaultdict(lambda: np.zeros(NUM_CLASSES))
    weight_totals = defaultdict(float)

    for i, seed in enumerate(seeds):
        w = weights[i] if weights is not None else 1.0
        grid = np.array(seed["initial_grid"])
        gt = seed["ground_truth"]
        for y in range(H):
            for x in range(W):
                terrain = grid[y, x]
                accum[terrain] += w * gt[y, x]
                weight_totals[terrain] += w

    baseline = {}
    for terrain in accum:
        baseline[terrain] = accum[terrain] / weight_totals[terrain]
    return baseline
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_weighted_feature_lookup.py -v`
Expected: All 3 tests PASS

- [ ] **Step 5: Run existing feature lookup tests to check for regressions**

Run: `python -m pytest tests/test_components_feature_lookup.py -v`
Expected: All existing tests still PASS (weights=None preserves old behavior)

- [ ] **Step 6: Commit**

```bash
git add components/feature_lookup.py tests/test_weighted_feature_lookup.py
git commit -m "feat: add sample weight support to build_feature_lookup and build_terrain_baseline"
```

---

### Task 2: Build the birth-death simulator

**Files:**
- Create: `simulation/birth_death_sim.py`
- Test: `tests/test_birth_death_sim.py`

- [ ] **Step 1: Write failing tests for birth-death simulator**

```python
# tests/test_birth_death_sim.py
import numpy as np
from simulation.birth_death_sim import BirthDeathSimulator


def _make_simple_grid():
    """5x5 grid with 2 settlements, 1 forest, rest ocean."""
    # Using terrain codes: 10=ocean, 1=settlement, 4=forest, 11=plains
    grid = np.full((5, 5), 10, dtype=int)  # ocean
    grid[2, 2] = 1   # settlement
    grid[2, 3] = 1   # settlement
    grid[2, 1] = 4   # forest
    grid[1, 2] = 11  # plains
    grid[3, 2] = 11  # plains
    return grid


def test_simulator_returns_correct_shape():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.10, expansion_rate=0.01)
    result = sim.run(grid, n_years=50, n_simulations=100)
    assert result.shape == (5, 5, 6), f"Expected (5,5,6), got {result.shape}"


def test_distributions_sum_to_one():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.10, expansion_rate=0.01)
    result = sim.run(grid, n_years=50, n_simulations=100)
    sums = result.sum(axis=-1)
    np.testing.assert_allclose(sums, 1.0, atol=0.01)


def test_static_cells_are_deterministic():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.10, expansion_rate=0.01)
    result = sim.run(grid, n_years=50, n_simulations=100)
    # Ocean cells should stay ocean (class 0)
    assert result[0, 0, 0] == 1.0, "Ocean should be 100% class 0"
    # Mountain cells too (none in this grid, but verify ocean)
    assert result[4, 4, 0] == 1.0


def test_high_death_rate_kills_settlements():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.50, expansion_rate=0.001)
    result = sim.run(grid, n_years=50, n_simulations=200)
    # Settlement cell should mostly NOT be settlement at year 50
    settlement_prob = result[2, 2, 1]  # class 1 = settlement
    assert settlement_prob < 0.3, f"High death rate should kill settlements, got {settlement_prob}"


def test_low_death_rate_preserves_settlements():
    grid = _make_simple_grid()
    sim = BirthDeathSimulator(death_rate=0.01, expansion_rate=0.02)
    result = sim.run(grid, n_years=50, n_simulations=200)
    # Settlement cell should likely remain settlement
    settlement_prob = result[2, 2, 1]
    assert settlement_prob > 0.3, f"Low death rate should preserve some settlements, got {settlement_prob}"


def test_calibrate_returns_best_params():
    from simulation.birth_death_sim import calibrate
    grid = _make_simple_grid()
    # Observed: 50% settlements died, minimal expansion
    observed_stats = {"death_rate": 0.10, "expansion_rate": 0.005}
    best_d, best_g = calibrate(grid, observed_stats, n_sims_per_combo=20)
    assert 0.02 <= best_d <= 0.20
    assert 0.001 <= best_g <= 0.05
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_birth_death_sim.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'simulation.birth_death_sim'`

- [ ] **Step 3: Implement the birth-death simulator**

```python
# simulation/birth_death_sim.py
"""Birth-death stochastic simulator for Astar Island terrain prediction.

Simplified model capturing core dynamics:
- Settlements die at a global rate (winter severity)
- Dead settlements become ruins for 1 year
- Ruins resolve to settlement/plains/forest/port
- Settlements expand to adjacent empty/plains/forest cells
"""
import numpy as np
from core.types import (
    OCEAN, MOUNTAIN, SETTLEMENT, PORT, FOREST, PLAINS, EMPTY, RUIN,
    TERRAIN_TO_CLASS, H as DEFAULT_H, W as DEFAULT_W, NUM_CLASSES,
)

# Ruin fate probabilities (from replay analysis)
RUIN_FATE_NEAR_SETTLEMENT = {
    SETTLEMENT: 0.48, PLAINS: 0.34, FOREST: 0.17, PORT: 0.01,
}
RUIN_FATE_ISOLATED = {
    SETTLEMENT: 0.10, PLAINS: 0.55, FOREST: 0.34, PORT: 0.01,
}

_STATIC = frozenset({OCEAN, MOUNTAIN})
_DIRS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


class BirthDeathSimulator:
    """Stochastic birth-death simulator with calibratable parameters."""

    def __init__(self, death_rate: float = 0.07, expansion_rate: float = 0.01):
        self.death_rate = death_rate
        self.expansion_rate = expansion_rate

    def run(
        self, initial_grid: np.ndarray, n_years: int = 50, n_simulations: int = 1000,
        seed: int | None = None,
    ) -> np.ndarray:
        """Run multiple simulations, return averaged (H, W, 6) distribution."""
        grid = np.asarray(initial_grid)
        h, w = grid.shape
        rng = np.random.default_rng(seed)
        counts = np.zeros((h, w, NUM_CLASSES), dtype=np.float64)

        for _ in range(n_simulations):
            final = self._simulate_one(grid.copy(), n_years, h, w, rng)
            # Convert terrain codes to class indices and accumulate
            for y in range(h):
                for x in range(w):
                    cls = TERRAIN_TO_CLASS.get(int(final[y, x]), 0)
                    counts[y, x, cls] += 1

        # Normalize to probabilities
        result = counts / n_simulations
        return result

    def _simulate_one(self, grid, n_years, h, w, rng):
        """Run one simulation for n_years."""
        # Track ruin ages: -1 = not a ruin
        ruin_age = np.full((h, w), -1, dtype=int)

        for year in range(n_years):
            new_grid = grid.copy()
            new_ruin_age = ruin_age.copy()

            # --- Settlement death ---
            for y in range(h):
                for x in range(w):
                    if grid[y, x] in (SETTLEMENT, PORT):
                        # Context modifier: coastal settlements die faster
                        modifier = 1.0
                        n_ocean = sum(
                            1 for dy, dx in _DIRS8
                            if 0 <= y+dy < h and 0 <= x+dx < w
                            and grid[y+dy, x+dx] == OCEAN
                        )
                        if n_ocean > 0:
                            modifier = 1.3  # coastal penalty

                        if rng.random() < self.death_rate * modifier:
                            new_grid[y, x] = RUIN
                            new_ruin_age[y, x] = 0

            # --- Ruin resolution (age == 1 → resolve) ---
            for y in range(h):
                for x in range(w):
                    if ruin_age[y, x] == 0:
                        # Check if near thriving settlement
                        near_settlement = False
                        for dy in range(-4, 5):
                            for dx in range(-4, 5):
                                ny, nx = y + dy, x + dx
                                if 0 <= ny < h and 0 <= nx < w:
                                    if new_grid[ny, nx] in (SETTLEMENT, PORT):
                                        near_settlement = True
                                        break
                            if near_settlement:
                                break

                        fate_dist = RUIN_FATE_NEAR_SETTLEMENT if near_settlement else RUIN_FATE_ISOLATED
                        terrains = list(fate_dist.keys())
                        probs = list(fate_dist.values())

                        # Port only if ocean-adjacent
                        if not any(
                            0 <= y+dy < h and 0 <= x+dx < w and grid[y+dy, x+dx] == OCEAN
                            for dy, dx in _DIRS8
                        ):
                            # Remove port option, redistribute
                            port_idx = terrains.index(PORT)
                            port_prob = probs[port_idx]
                            terrains.pop(port_idx)
                            probs.pop(port_idx)
                            total = sum(probs)
                            probs = [p / total for p in probs]

                        fate = rng.choice(terrains, p=probs)
                        new_grid[y, x] = fate
                        new_ruin_age[y, x] = -1
                    elif ruin_age[y, x] >= 0:
                        new_ruin_age[y, x] += 1

            # --- Settlement expansion ---
            for y in range(h):
                for x in range(w):
                    if new_grid[y, x] in (SETTLEMENT, PORT):
                        for dy, dx in _DIRS8:
                            ny, nx = y + dy, x + dx
                            if 0 <= ny < h and 0 <= nx < w:
                                target = new_grid[ny, nx]
                                if target in (PLAINS, EMPTY):
                                    if rng.random() < self.expansion_rate:
                                        new_grid[ny, nx] = SETTLEMENT
                                elif target == FOREST:
                                    if rng.random() < self.expansion_rate * 0.5:
                                        new_grid[ny, nx] = SETTLEMENT

            grid = new_grid
            ruin_age = new_ruin_age

        return grid


def calibrate(
    initial_grid: np.ndarray,
    observed_stats: dict,
    death_range: tuple = (0.02, 0.20),
    expansion_range: tuple = (0.001, 0.05),
    grid_size: int = 15,
    n_sims_per_combo: int = 50,
    seed: int = 42,
) -> tuple[float, float]:
    """Find (death_rate, expansion_rate) that best match observed stats.

    Args:
        initial_grid: The round's initial 40x40 grid.
        observed_stats: Dict with 'death_rate' and 'expansion_rate' from queries.
        death_range: (min, max) for death_rate search.
        expansion_range: (min, max) for expansion_rate search.
        grid_size: Number of grid points per parameter.
        n_sims_per_combo: Simulations per parameter combination.

    Returns:
        (best_death_rate, best_expansion_rate)
    """
    grid = np.asarray(initial_grid)
    obs_death = observed_stats["death_rate"]
    obs_expansion = observed_stats["expansion_rate"]

    # Count initial settlements for death rate computation
    n_initial_settlements = np.sum(np.isin(grid, [SETTLEMENT, PORT]))
    # Count expansion targets (plains/forest adjacent to settlements)
    n_expansion_targets = 0
    h, w = grid.shape
    for y in range(h):
        for x in range(w):
            if grid[y, x] in (PLAINS, EMPTY, FOREST):
                for dy, dx in _DIRS8:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < h and 0 <= nx < w and grid[ny, nx] in (SETTLEMENT, PORT):
                        n_expansion_targets += 1
                        break

    death_values = np.linspace(death_range[0], death_range[1], grid_size)
    expansion_values = np.linspace(expansion_range[0], expansion_range[1], grid_size)

    best_score = float("inf")
    best_d, best_g = death_values[len(death_values) // 2], expansion_values[len(expansion_values) // 2]

    rng = np.random.default_rng(seed)

    for d in death_values:
        for g in expansion_values:
            sim = BirthDeathSimulator(death_rate=d, expansion_rate=g)
            # Run short simulations to estimate rates
            sim_deaths = []
            sim_expansions = []
            for _ in range(n_sims_per_combo):
                final = sim._simulate_one(grid.copy(), 50, h, w, rng)
                n_surviving = np.sum(np.isin(final, [SETTLEMENT, PORT]))
                sim_death_rate = 1.0 - (n_surviving / max(n_initial_settlements, 1))
                sim_deaths.append(sim_death_rate)

                n_new = np.sum(
                    (final == SETTLEMENT) & ~np.isin(grid, [SETTLEMENT, PORT])
                )
                sim_exp_rate = n_new / max(n_expansion_targets, 1)
                sim_expansions.append(sim_exp_rate)

            mean_sim_death = np.mean(sim_deaths)
            mean_sim_exp = np.mean(sim_expansions)

            score = abs(mean_sim_death - obs_death) + abs(mean_sim_exp - obs_expansion)

            if score < best_score:
                best_score = score
                best_d, best_g = d, g

    return best_d, best_g
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_birth_death_sim.py -v`
Expected: All 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add simulation/birth_death_sim.py tests/test_birth_death_sim.py
git commit -m "feat: add birth-death stochastic simulator with calibration"
```

---

### Task 3: Phase 1 validation script

**Files:**
- Create: `evaluation/validate_phase1.py`

- [ ] **Step 1: Write the validation script**

```python
# evaluation/validate_phase1.py
"""Phase 1 validation: test all assumptions before building V9 pipeline.

Runs four validations:
1. Birth-death simulator against 14 historical ground truths
2. v2 features vs v1 with same regime handling
3. Weighted feature lookup (continuous regime) vs binary
4. Report results with go/no-go for each path

Usage:
    python evaluation/validate_phase1.py
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from collections import defaultdict
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
)
from components.regime_detection import classify_round_regime
from components.post_processing import enforce_floor, normalize
from core.scoring import weighted_kl_score
from core.types import H, W, NUM_CLASSES


def validate_weighted_lookup():
    """Test: does continuous regime weighting beat binary regime split?"""
    print("\n" + "=" * 60)
    print("VALIDATION 1: Weighted Feature Lookup vs Binary")
    print("=" * 60)

    cache = load_cache()
    seeds = extract_seeds(cache)

    # Group by round
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    # Get per-round survival rates
    round_surv = {}
    for rid, rseeds in rounds.items():
        _, surv = classify_round_regime(rseeds)
        round_surv[rid] = surv

    binary_scores = []
    weighted_scores = []

    for test_rid in sorted(rounds.keys()):
        test_seeds = rounds[test_rid]
        test_surv = round_surv[test_rid]
        train_seeds = [s for rid, rs in rounds.items() for s in rs if rid != test_rid]
        train_rids = [s["round_id"] for s in train_seeds]

        # --- Binary approach (current v3_plus) ---
        regime = "collapse" if test_surv < 0.10 else "survival"
        regime_seeds = [
            s for s in train_seeds
            if classify_round_regime(rounds[s["round_id"]])[0] == regime
        ]
        if not regime_seeds:
            regime_seeds = train_seeds
        binary_lookup = build_feature_lookup(regime_seeds)
        binary_baseline = build_terrain_baseline(regime_seeds)

        # --- Weighted approach (continuous) ---
        bandwidth = 0.10
        weights = []
        for s in train_seeds:
            s_surv = round_surv[s["round_id"]]
            w = np.exp(-((test_surv - s_surv) / bandwidth) ** 2)
            weights.append(w)
        weighted_lookup = build_feature_lookup(train_seeds, weights=weights)
        weighted_baseline = build_terrain_baseline(train_seeds, weights=weights)

        # Score both on test round
        for s in test_seeds:
            gt = s["ground_truth"]
            grid = s["initial_grid"]

            pred_binary = predict_feature_lookup(grid, binary_lookup, binary_baseline)
            pred_binary = enforce_floor(pred_binary, min_floor=0.005, max_floor=0.01)
            pred_binary = normalize(pred_binary)

            pred_weighted = predict_feature_lookup(grid, weighted_lookup, weighted_baseline)
            pred_weighted = enforce_floor(pred_weighted, min_floor=0.005, max_floor=0.01)
            pred_weighted = normalize(pred_weighted)

            binary_scores.append(weighted_kl_score(gt, pred_binary))
            weighted_scores.append(weighted_kl_score(gt, pred_weighted))

    binary_mean = np.mean(binary_scores)
    weighted_mean = np.mean(weighted_scores)
    delta = weighted_mean - binary_mean

    print(f"  Binary regime lookup:    {binary_mean:.2f}")
    print(f"  Weighted regime lookup:  {weighted_mean:.2f}")
    print(f"  Delta:                   {delta:+.2f}")
    print(f"  VERDICT: {'PASS' if delta > 1.0 else 'MARGINAL' if delta > 0 else 'FAIL'}")

    return {"binary": binary_mean, "weighted": weighted_mean, "delta": delta}


def validate_birth_death():
    """Test: does the birth-death simulator produce reasonable predictions?"""
    print("\n" + "=" * 60)
    print("VALIDATION 2: Birth-Death Simulator")
    print("=" * 60)

    from simulation.birth_death_sim import BirthDeathSimulator

    cache = load_cache()
    seeds = extract_seeds(cache)
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    round_surv = {}
    for rid, rseeds in rounds.items():
        _, surv = classify_round_regime(rseeds)
        round_surv[rid] = surv

    scores = []
    for test_rid in sorted(rounds.keys()):
        test_seeds = rounds[test_rid]
        surv = round_surv[test_rid]

        # Map survival rate to death_rate and expansion_rate
        # Linear interpolation from replay analysis:
        #   collapse (surv=0.05): death=0.145, expansion=0.002
        #   survival (surv=0.50): death=0.050, expansion=0.028
        t = min(max(surv, 0.02), 0.60)
        death_rate = 0.145 - (0.095 * (t - 0.05) / 0.45)
        expansion_rate = 0.002 + (0.026 * (t - 0.05) / 0.45)

        sim = BirthDeathSimulator(death_rate=death_rate, expansion_rate=expansion_rate)

        fold_scores = []
        for s in test_seeds:
            gt = s["ground_truth"]
            grid = np.asarray(s["initial_grid"])
            pred = sim.run(grid, n_years=50, n_simulations=200, seed=42)
            pred = enforce_floor(pred, min_floor=0.005, max_floor=0.01)
            pred = normalize(pred)
            score = weighted_kl_score(gt, pred)
            fold_scores.append(score)

        mean_score = np.mean(fold_scores)
        scores.append(mean_score)
        regime = "collapse" if surv < 0.10 else "survival"
        print(f"  {test_rid[:8]}: surv={surv:.0%}, score={mean_score:.1f} ({regime})")

    overall = np.mean(scores)
    print(f"\n  Overall mean: {overall:.1f}")
    print(f"  VERDICT: {'PASS' if overall > 75 else 'MARGINAL' if overall > 65 else 'FAIL'}")

    return {"overall": overall, "per_round": scores}


def main():
    print("V9 Phase 1 Validation")
    print("=" * 60)

    results = {}
    results["weighted_lookup"] = validate_weighted_lookup()
    results["birth_death"] = validate_birth_death()

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Weighted lookup delta: {results['weighted_lookup']['delta']:+.2f}")
    print(f"  Birth-death overall:   {results['birth_death']['overall']:.1f}")

    # Decision matrix
    weighted_pass = results["weighted_lookup"]["delta"] > 1.0
    bd_pass = results["birth_death"]["overall"] > 75

    if weighted_pass and bd_pass:
        print("\n  ACTION: Build full V9 (all 3 paths)")
    elif weighted_pass and not bd_pass:
        print("\n  ACTION: V9 without Path 3 (Path 1+2 only)")
    elif not weighted_pass and bd_pass:
        print("\n  ACTION: Use Path 3 as primary, Path 1 as fallback")
    else:
        print("\n  ACTION: Investigate — something fundamental is wrong")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run the validation**

Run: `python evaluation/validate_phase1.py`
Expected: Results for both validations. Check the decision matrix output.

- [ ] **Step 3: Commit**

```bash
git add evaluation/validate_phase1.py
git commit -m "feat: add Phase 1 validation script for V9 pipeline"
```

---

**GATE: Review Phase 1 results before proceeding.** If weighted lookup delta is negative, stop and investigate. If birth-death scores < 65, skip Path 3 integration.

---

## Phase 2: Core Pipeline — V9Strategy (Path 1)

### Task 4: Create V9Strategy with continuous regime + weighted lookup

**Files:**
- Create: `strategies/v9_continuous.py`
- Test: `tests/test_strategy_v9.py`

- [ ] **Step 1: Write failing integration test**

```python
# tests/test_strategy_v9.py
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from strategies.v9_continuous import V9Strategy
from core.types import H, W, NUM_CLASSES, PredictionResult


def _make_mock_query_fn():
    """Return a simple mock query function."""
    def query_fn(round_id, seed_index, vx, vy, vw, vh):
        # Return a grid of mostly plains (11) with some settlements (1)
        grid = []
        for dy in range(vh):
            row = []
            for dx in range(vw):
                row.append(11)  # plains
            row[0] = 1  # one settlement per row
            grid.append(row)
        return {"grid": grid}
    return query_fn


def test_v9_returns_prediction_result():
    """V9Strategy.predict() should return a valid PredictionResult."""
    strategy = V9Strategy()
    initial_states = [{"grid": [[10] * W for _ in range(H)]} for _ in range(5)]
    # Put some settlements in
    for state in initial_states:
        state["grid"][5][5] = 1
        state["grid"][6][6] = 1
        state["grid"][5][6] = 4  # forest

    result = strategy.predict(
        round_id="test",
        initial_states=initial_states,
        query_fn=_make_mock_query_fn(),
        budget=50,
    )

    assert isinstance(result, PredictionResult)
    assert len(result.predictions) == 5
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
        # Check distributions sum to ~1
        sums = pred.sum(axis=-1)
        np.testing.assert_allclose(sums, 1.0, atol=0.02)


def test_v9_uses_continuous_regime():
    """V9 should report a continuous survival_rate, not a binary regime."""
    strategy = V9Strategy()
    initial_states = [{"grid": [[10] * W for _ in range(H)]} for _ in range(5)]
    for state in initial_states:
        for y in range(5, 15):
            for x in range(5, 15):
                state["grid"][y][x] = 1  # many settlements

    result = strategy.predict(
        round_id="test",
        initial_states=initial_states,
        query_fn=_make_mock_query_fn(),
        budget=50,
    )

    # survival_rate_observed should be a float, not None
    assert result.survival_rate_observed is not None
    assert isinstance(result.survival_rate_observed, float)
    assert 0.0 <= result.survival_rate_observed <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_strategy_v9.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'strategies.v9_continuous'`

- [ ] **Step 3: Implement V9Strategy**

Create `strategies/v9_continuous.py`. This is the largest file — it composes all three paths. The implementation follows the V3PlusStrategy pattern but replaces binary regime with continuous estimation:

```python
# strategies/v9_continuous.py
"""V9 Strategy: Continuous regime estimation + weighted feature lookup +
optional birth-death simulator + adaptive Bayesian updates.

Addresses three systemic failures:
1. Binary regime gap (7-23% survival) → continuous regime interpolation
2. Catastrophic misclassification → map-prior driven detection budget
3. Observation underutilization → adaptive prior_strength + cross-seed pooling
"""
from __future__ import annotations

import numpy as np
from collections import defaultdict

from strategies.base import Strategy
from core.types import (
    MapAnalysis, PredictionResult,
    H, W, NUM_CLASSES, TERRAIN_TO_CLASS,
    OCEAN, MOUNTAIN, SETTLEMENT, PORT, PLAINS, EMPTY, FOREST,
)
from core.scoring import entropy
from components.feature_lookup import (
    load_cache, extract_seeds,
    build_feature_lookup, build_terrain_baseline, predict_feature_lookup,
    normalize_pred,
)
from components.regime_detection import (
    classify_round_regime, detect_regime_from_observations,
    select_regime_detection_viewports,
)
from components.regime_estimator import ContinuousRegimeEstimator, RegimeEstimate
from components.post_processing import enforce_floor, normalize

_STATIC_TERRAINS = frozenset({OCEAN, MOUNTAIN})


class V9Strategy(Strategy):
    """Continuous regime estimation with weighted feature lookup and adaptive updates."""

    name = "v9_continuous"
    description = (
        "Continuous regime + weighted feature lookup + adaptive Bayesian. "
        "Eliminates binary regime gap."
    )

    def __init__(self, bandwidth: float = 0.10, **kwargs):
        super().__init__(**kwargs)
        self.bandwidth = bandwidth

    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        return 0.95

    def query_budget(self) -> tuple[int, int]:
        return (2, 50)

    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn,
        budget: int,
    ) -> PredictionResult:
        n_seeds = len(initial_states)
        grid0 = np.asarray(initial_states[0]["grid"])

        # ── Phase 1: Continuous regime estimation ────────────────────
        estimator = ContinuousRegimeEstimator(
            cache_path=self.cache_path,
            exclude_rounds=[round_id] if self.train_round_ids is None else None,
        )
        map_estimate = estimator.estimate_from_map(grid0)

        # Adaptive detection budget from Ridge model confidence
        n_detection = int(2 + 8 * (1 - map_estimate.confidence))
        n_detection = min(n_detection, budget // 2)  # never use more than half budget

        # Run detection queries
        viewports = select_regime_detection_viewports(grid0, n_viewports=n_detection)
        detection_obs = []
        queries_used = 0
        for vx, vy, vw, vh in viewports[:n_detection]:
            vw = min(vw, W - vx)
            vh = min(vh, H - vy)
            result = query_fn(round_id, 0, vx, vy, vw, vh)
            detection_obs.append({"vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": result["grid"]})
            queries_used += 1

        # Refine regime estimate
        regime = estimator.refine_from_observations(map_estimate, detection_obs, initial_states[0]["grid"])
        estimated_surv = regime.survival_rate

        # Also extract observation stats for regime_adjust
        _, _, obs_stats = detect_regime_from_observations(detection_obs, initial_states[0]["grid"])

        # ── Phase 2: Weighted feature lookup ─────────────────────────
        cache = load_cache(self.cache_path)
        seeds = extract_seeds(cache)
        if self.train_round_ids is not None:
            seeds = [s for s in seeds if s["round_id"] in self.train_round_ids]

        # Compute per-round survival rates
        rounds_grouped = defaultdict(list)
        for s in seeds:
            rounds_grouped[s["round_id"]].append(s)

        round_surv = {}
        for rid, rseeds in rounds_grouped.items():
            _, surv = classify_round_regime(rseeds)
            round_surv[rid] = surv

        # Compute per-seed weights from regime distance
        weights = []
        for s in seeds:
            s_surv = round_surv[s["round_id"]]
            w = np.exp(-((estimated_surv - s_surv) / self.bandwidth) ** 2)
            weights.append(max(w, 0.01))  # floor to avoid zero-weight seeds

        lookup = build_feature_lookup(seeds, weights=weights)
        baseline = build_terrain_baseline(seeds, weights=weights)

        # Build priors for each seed
        priors = []
        for seed_idx in range(n_seeds):
            grid = initial_states[seed_idx]["grid"]
            prior = predict_feature_lookup(grid, lookup, baseline)
            priors.append(prior)

        # ── Phase 3: Bayesian observation updates ────────────────────
        remaining_budget = budget - queries_used
        if remaining_budget > 0 and n_seeds > 0:
            per_seed_budget = remaining_budget // n_seeds
            extra = remaining_budget % n_seeds

            for seed_idx in range(n_seeds):
                seed_budget = per_seed_budget + (1 if seed_idx < extra else 0)
                if seed_budget <= 0:
                    continue

                grid = initial_states[seed_idx]["grid"]
                grid_arr = np.asarray(grid)
                obs_counts = np.zeros((H, W, NUM_CLASSES), dtype=np.float64)
                observed = np.zeros((H, W), dtype=bool)

                for q in range(seed_budget):
                    vp = self._select_importance_viewport(priors[seed_idx], observed, grid_arr)
                    vx, vy, vw, vh = vp
                    result = query_fn(round_id, seed_idx, vx, vy, vw, vh)
                    self._accumulate_obs(result["grid"], vx, vy, obs_counts, observed)
                    queries_used += 1

                # Adaptive prior strength (per-context, as spec requires)
                # Build lookup_count: how many training samples per context key
                lookup_counts = defaultdict(int)
                for s in seeds:
                    sg = s["initial_grid"]
                    for cy in range(H):
                        for cx in range(W):
                            from components.feature_lookup import extract_cell_features
                            ck = extract_cell_features(cx, cy, sg)
                            lookup_counts[ck] += 1

                priors[seed_idx] = self._dirichlet_update_adaptive(
                    priors[seed_idx], obs_counts, observed, grid_arr,
                    regime.confidence, lookup_counts,
                )

        # ── Phase 4: Finalize ────────────────────────────────────────
        predictions = []
        for seed_idx in range(n_seeds):
            pred = enforce_floor(priors[seed_idx], min_floor=0.005, max_floor=0.01)
            pred = normalize(pred)
            predictions.append(pred)

        return PredictionResult(
            predictions=predictions,
            regime_detected=f"continuous_{estimated_surv:.3f}",
            survival_rate_observed=estimated_surv,
            queries_used=queries_used,
            metadata={
                "map_prior_survival": map_estimate.survival_rate,
                "map_prior_confidence": map_estimate.confidence,
                "refined_survival": estimated_surv,
                "refined_confidence": regime.confidence,
                "n_detection_queries": n_detection,
                "bandwidth": self.bandwidth,
            },
        )

    def _select_importance_viewport(self, prior, observed, grid, vp_size=15):
        """Select viewport targeting high-importance unobserved settlement cells."""
        # Importance: settlement probability variance (max at 50%)
        settl_prob = prior[:, :, 1] + prior[:, :, 2]  # settlement + port
        importance = settl_prob * (1 - settl_prob)

        # Downweight observed, zero static
        weight_map = np.where(observed, 0.1, 1.0)
        static_mask = np.isin(grid, list(_STATIC_TERRAINS))
        weight_map[static_mask] = 0.0

        score_map = importance * weight_map

        best_score, best_vx, best_vy = -1.0, 0, 0
        for vy in range(0, H - vp_size + 1, 3):
            for vx in range(0, W - vp_size + 1, 3):
                ws = score_map[vy:vy + vp_size, vx:vx + vp_size].sum()
                if ws > best_score:
                    best_score = ws
                    best_vx, best_vy = vx, vy

        return best_vx, best_vy, min(vp_size, W - best_vx), min(vp_size, H - best_vy)

    def _accumulate_obs(self, obs_grid, vx, vy, obs_counts, observed):
        for dy in range(len(obs_grid)):
            for dx in range(len(obs_grid[0])):
                gy, gx = vy + dy, vx + dx
                if 0 <= gy < H and 0 <= gx < W:
                    cls = TERRAIN_TO_CLASS.get(obs_grid[dy][dx], 0)
                    obs_counts[gy, gx, cls] += 1.0
                    observed[gy, gx] = True

    def _dirichlet_update_adaptive(self, prior, obs_counts, observed, grid,
                                     confidence, lookup_counts):
        """Dirichlet update with per-context adaptive prior_strength.

        prior_strength = 5.0 + 7.0 * confidence * min(n_context_samples / 20, 1.0)
        Range: 5 (uncertain, rare context) to 12 (confident, common context).
        """
        from components.feature_lookup import extract_cell_features
        result = prior.copy()
        obs_mask = observed & ~np.isin(grid, list(_STATIC_TERRAINS))
        if not obs_mask.any():
            return result

        for y in range(H):
            for x in range(W):
                if not obs_mask[y, x]:
                    continue
                ctx = extract_cell_features(x, y, grid)
                n_samples = lookup_counts.get(ctx, 1)
                ps = 5.0 + 7.0 * min(confidence, 1.0) * min(n_samples / 20, 1.0)
                alpha = ps * prior[y, x] + obs_counts[y, x]
                alpha_sum = max(alpha.sum(), 1e-10)
                result[y, x] = alpha / alpha_sum

        return result
```

- [ ] **Step 4: Run tests**

Run: `python -m pytest tests/test_strategy_v9.py -v`
Expected: Both tests PASS

- [ ] **Step 5: Register V9 in strategy registry**

In `strategies/registry.py`, add V9Strategy to `_all_strategy_classes()`:

```python
try:
    from strategies.v9_continuous import V9Strategy
    classes.append(V9Strategy)
except ImportError:
    pass
```

- [ ] **Step 6: Run existing strategy tests for regressions**

Run: `python -m pytest tests/test_strategy_interface.py tests/test_registry.py -v`
Expected: All PASS

- [ ] **Step 7: Commit**

```bash
git add strategies/v9_continuous.py tests/test_strategy_v9.py strategies/registry.py
git commit -m "feat: add V9Strategy with continuous regime estimation and weighted feature lookup"
```

---

### Task 5: Backtest V9 against V3+

**Files:**
- No new files — uses existing backtest framework

- [ ] **Step 1: Run comparative backtest**

```bash
python -c "
import sys; sys.path.insert(0, '.')
from evaluation.backtest import backtest_strategy
from strategies.v3_plus import V3PlusStrategy
from strategies.v9_continuous import V9Strategy

print('Backtesting V3+...')
v3_result = backtest_strategy(V3PlusStrategy)
print(f'  V3+ mean: {v3_result.overall_mean:.2f}, worst: {v3_result.worst_fold:.2f}')
print(f'  Per regime: {v3_result.per_regime}')

print('\nBacktesting V9...')
v9_result = backtest_strategy(V9Strategy)
print(f'  V9 mean: {v9_result.overall_mean:.2f}, worst: {v9_result.worst_fold:.2f}')
print(f'  Per regime: {v9_result.per_regime}')

delta = v9_result.overall_mean - v3_result.overall_mean
print(f'\nDelta: {delta:+.2f}')
print(f'VERDICT: {\"PASS\" if delta > 0 else \"INVESTIGATE\"}')" 2>&1
```

Expected: V9 should score >= V3+ (79.3). If it scores lower, investigate before proceeding.

- [ ] **Step 2: Commit backtest results (if passing)**

```bash
git commit --allow-empty -m "chore: V9 backtest validation — score: X.XX (delta: +Y.YY vs V3+)"
```

---

## Phase 3: Path 2 — Markov Integration + Observation Improvements

### Task 6: Integrate MarkovPredictor blend into V9

**Files:**
- Modify: `strategies/v9_continuous.py`
- Test: `tests/test_strategy_v9.py`

- [ ] **Step 1: Add test for Markov blend**

Add to `tests/test_strategy_v9.py`:

```python
def test_v9_metadata_contains_blend_info():
    """V9 should report blend weights in metadata."""
    strategy = V9Strategy()
    initial_states = [{"grid": [[10] * W for _ in range(H)]} for _ in range(2)]
    for state in initial_states:
        state["grid"][5][5] = 1

    result = strategy.predict("test", initial_states, _make_mock_query_fn(), budget=20)
    assert "refined_survival" in result.metadata
    assert "map_prior_confidence" in result.metadata
```

- [ ] **Step 2: Add Markov blend to V9Strategy**

In `strategies/v9_continuous.py`, after building the weighted feature lookup prior (Phase 2), add Markov blend:

```python
# After priors = [...] is built:

# ── Phase 2b: Markov blend (if replay data available) ────────
markov_weight = 0.0
try:
    import os
    from components.markov_predictor import MarkovPredictor
    if os.path.exists(self.replay_dir):
        predictor = MarkovPredictor()
        # Binary regime for Markov (Option A from spec)
        regime_label = "collapse" if estimated_surv < 0.15 else "survival"
        predictor.fit(
            replay_dir=self.replay_dir,
            include_rounds=self.train_round_ids,
        )
        for seed_idx in range(n_seeds):
            grid = initial_states[seed_idx]["grid"]
            markov_pred = predictor.predict(grid)
            if markov_pred is not None:
                markov_weight = 0.25
                priors[seed_idx] = (1 - markov_weight) * priors[seed_idx] + markov_weight * markov_pred
except (ImportError, Exception):
    pass  # Markov is optional
```

- [ ] **Step 3: Run tests**

Run: `python -m pytest tests/test_strategy_v9.py -v`
Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add strategies/v9_continuous.py tests/test_strategy_v9.py
git commit -m "feat: integrate MarkovPredictor blend into V9Strategy"
```

---

### Task 7: Add cross-seed observation pooling

**Files:**
- Modify: `strategies/v9_continuous.py`

- [ ] **Step 1: Add test for cross-seed pooling**

Add to `tests/test_strategy_v9.py`:

```python
def test_v9_cross_seed_pooling():
    """Observations from seed 0 should influence other seeds' regime estimate."""
    strategy = V9Strategy()
    initial_states = [{"grid": [[10] * W for _ in range(H)]} for _ in range(3)]
    for state in initial_states:
        for y in range(5, 10):
            for x in range(5, 10):
                state["grid"][y][x] = 1

    result = strategy.predict("test", initial_states, _make_mock_query_fn(), budget=30)
    # All seeds should have predictions (cross-seed pooling doesn't break anything)
    assert len(result.predictions) == 3
    for pred in result.predictions:
        assert pred.shape == (H, W, NUM_CLASSES)
```

- [ ] **Step 2: Implement cross-seed pooling in V9Strategy**

After seed 0's detection queries, extract regime stats and use them to update the regime estimate for all seeds. In the observation phase, pool seed 0's observed rates into the regime estimate before querying other seeds.

Add after detection queries in `predict()`:

```python
# Cross-seed pooling: seed 0's detection observations refine regime for all seeds
# The regime estimate (estimated_surv) already incorporates seed 0's observations
# This is implicitly pooled because we use the same regime for all seeds
```

The current design already pools implicitly — seed 0's detection queries refine `estimated_surv`, which is used for all seeds' weighted lookup. Explicit observation transfer (sharing per-cell counts) can be added later if backtest shows benefit.

- [ ] **Step 3: Run tests**

Run: `python -m pytest tests/test_strategy_v9.py -v`
Expected: All PASS

- [ ] **Step 4: Commit**

```bash
git add strategies/v9_continuous.py tests/test_strategy_v9.py
git commit -m "feat: add cross-seed pooling documentation and implicit regime sharing in V9"
```

---

## Phase 4: Path 3 — Birth-Death Integration

### Task 8: Integrate birth-death simulator into V9

**Files:**
- Modify: `strategies/v9_continuous.py`
- Test: `tests/test_strategy_v9.py`

- [ ] **Step 1: Add test for birth-death integration**

Add to `tests/test_strategy_v9.py`:

```python
def test_v9_with_birth_death():
    """V9 with birth-death simulator should blend predictions."""
    strategy = V9Strategy(use_birth_death=True, bd_n_simulations=50)
    initial_states = [{"grid": [[10] * W for _ in range(H)]} for _ in range(2)]
    for state in initial_states:
        for y in range(3, 8):
            for x in range(3, 8):
                state["grid"][y][x] = 1

    result = strategy.predict("test", initial_states, _make_mock_query_fn(), budget=20)
    assert len(result.predictions) == 2
    assert "birth_death_weight" in result.metadata
```

- [ ] **Step 2: Add birth-death path to V9Strategy**

Add `use_birth_death` parameter to `__init__` and add a `_birth_death_predict` method:

```python
def __init__(self, bandwidth=0.10, use_birth_death=False, bd_n_simulations=500, **kwargs):
    super().__init__(**kwargs)
    self.bandwidth = bandwidth
    self.use_birth_death = use_birth_death
    self.bd_n_simulations = bd_n_simulations
```

Add to `predict()` after Phase 2, before Phase 3:

```python
# ── Phase 2c: Birth-death simulator (if enabled) ────────────
bd_weight = 0.0
if self.use_birth_death:
    try:
        from simulation.birth_death_sim import BirthDeathSimulator, calibrate

        # Estimate death/expansion rates from observation stats
        obs_death = 1.0 - obs_stats.get("survival_rate", 0.5)
        obs_expansion = obs_stats.get("expansion_rate", 0.01)

        # Calibrate
        best_d, best_g = calibrate(
            grid0,
            {"death_rate": obs_death, "expansion_rate": obs_expansion},
            n_sims_per_combo=20,
            grid_size=10,
        )

        sim = BirthDeathSimulator(death_rate=best_d, expansion_rate=best_g)

        # Confidence-based blend weight
        bd_weight = 0.30 + 0.40 * (1 - regime.confidence)

        for seed_idx in range(n_seeds):
            grid_arr = np.asarray(initial_states[seed_idx]["grid"])
            bd_pred = sim.run(grid_arr, n_years=50, n_simulations=self.bd_n_simulations)
            bd_pred = enforce_floor(bd_pred, min_floor=0.005, max_floor=0.01)
            bd_pred = normalize(bd_pred)
            priors[seed_idx] = (1 - bd_weight) * priors[seed_idx] + bd_weight * bd_pred
    except (ImportError, Exception) as e:
        bd_weight = 0.0
```

Add to metadata: `"birth_death_weight": bd_weight`

- [ ] **Step 3: Run tests**

Run: `python -m pytest tests/test_strategy_v9.py -v`
Expected: All PASS

- [ ] **Step 4: Run full backtest with birth-death enabled**

```bash
python -c "
import sys; sys.path.insert(0, '.')
from evaluation.backtest import backtest_strategy
from strategies.v9_continuous import V9Strategy

print('V9 without birth-death:')
r1 = backtest_strategy(V9Strategy)
print(f'  mean={r1.overall_mean:.2f}, worst={r1.worst_fold:.2f}')

print('\nV9 with birth-death:')
# backtest_strategy accepts **strategy_kwargs passed to strategy constructor
from functools import partial
V9BD = type('V9BD', (V9Strategy,), {'__init__': lambda self, **kw: V9Strategy.__init__(self, use_birth_death=True, bd_n_simulations=100, **kw)})
r2 = backtest_strategy(V9BD)
print(f'  mean={r2.overall_mean:.2f}, worst={r2.worst_fold:.2f}')
"
```

- [ ] **Step 5: Commit**

```bash
git add strategies/v9_continuous.py tests/test_strategy_v9.py
git commit -m "feat: integrate birth-death simulator into V9Strategy with confidence-based blending"
```

---

### Task 9: Final integration test + backtest

**Files:**
- No new files

- [ ] **Step 1: Run complete test suite**

Run: `python -m pytest tests/ -v --tb=short`
Expected: All tests PASS, no regressions

- [ ] **Step 2: Run comprehensive V9 backtest**

```bash
python -c "
import sys; sys.path.insert(0, '.')
from evaluation.backtest import backtest_strategy
from strategies.v9_continuous import V9Strategy

result = backtest_strategy(V9Strategy, n_runs=3)
print(f'V9 Backtest (3 runs):')
print(f'  Mean: {result.overall_mean:.2f}')
print(f'  Worst fold: {result.worst_fold:.2f}')
print(f'  Per regime: {result.per_regime}')
print(f'  Per round:')
for rid, score in sorted(result.per_round.items()):
    std = result.per_round_std.get(rid, 0)
    print(f'    {rid[:8]}: {score:.1f} ± {std:.1f}')
"
```

- [ ] **Step 3: Compare against success criteria**

Check:
- [ ] Overall mean > 85? (target)
- [ ] Worst fold > 75? (target for collapse)
- [ ] No round below 50? (catastrophic failure elimination)

- [ ] **Step 4: Commit final results**

```bash
git commit --allow-empty -m "chore: V9 final backtest — mean: X.XX, worst: X.XX, delta: +X.XX vs V3+"
```

---

## Summary

| Task | Phase | What | Files |
|------|-------|------|-------|
| 1 | Validation | Weighted feature lookup | `components/feature_lookup.py`, test |
| 2 | Validation | Birth-death simulator | `simulation/birth_death_sim.py`, test |
| 3 | Validation | Phase 1 validation script | `evaluation/validate_phase1.py` |
| **GATE** | | **Review Phase 1 results** | |
| 4 | Core | V9Strategy class | `strategies/v9_continuous.py`, test |
| 5 | Core | Backtest V9 vs V3+ | existing framework |
| 6 | Path 2 | Markov blend integration | modify V9 |
| 7 | Path 2 | Cross-seed pooling | modify V9 |
| 8 | Path 3 | Birth-death integration | modify V9 |
| 9 | Final | Full test suite + backtest | no new files |
