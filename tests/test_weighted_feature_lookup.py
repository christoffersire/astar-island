import numpy as np
from components.feature_lookup import build_feature_lookup, build_terrain_baseline


def _make_seed(round_id, survival_rate):
    """Create a minimal seed with known ground truth for testing."""
    grid = [[11] * 40 for _ in range(40)]  # plains (not ocean, so not coastal)
    grid[5][5] = 1  # one settlement
    gt = np.full((40, 40, 6), 0.0)
    gt[:, :, 0] = 1.0  # default: everything is plains/empty (class 0)
    gt[5, 5] = [1.0 - survival_rate, survival_rate, 0, 0, 0, 0]
    return {"initial_grid": grid, "ground_truth": gt, "round_id": round_id}


def test_weighted_lookup_shifts_toward_heavier_weight():
    seed_low = _make_seed("low", survival_rate=0.1)
    seed_high = _make_seed("high", survival_rate=0.9)
    lookup_equal = build_feature_lookup([seed_low, seed_high])
    lookup_weighted = build_feature_lookup([seed_low, seed_high], weights=[1.0, 10.0])
    # Settlement at [5][5] surrounded by plains: key = (1, 0, 0, 0)
    key = (1, 0, 0, 0)
    assert key in lookup_equal, f"Key {key} not in lookup. Keys: {list(lookup_equal.keys())}"
    assert key in lookup_weighted
    equal_surv = lookup_equal[key][1]
    weighted_surv = lookup_weighted[key][1]
    assert weighted_surv > equal_surv, f"Weighted ({weighted_surv}) should be > equal ({equal_surv})"
    assert weighted_surv > 0.7, f"Weighted ({weighted_surv}) should lean toward 0.9"


def test_weighted_baseline_shifts_toward_heavier_weight():
    seed_low = _make_seed("low", survival_rate=0.1)
    seed_high = _make_seed("high", survival_rate=0.9)
    baseline_equal = build_terrain_baseline([seed_low, seed_high])
    baseline_weighted = build_terrain_baseline([seed_low, seed_high], weights=[1.0, 10.0])
    equal_surv = baseline_equal[1][1]
    weighted_surv = baseline_weighted[1][1]
    assert weighted_surv > equal_surv


def test_weights_none_equals_unweighted():
    seed = _make_seed("test", survival_rate=0.5)
    lookup_none = build_feature_lookup([seed], weights=None)
    lookup_no_arg = build_feature_lookup([seed])
    for key in lookup_none:
        np.testing.assert_array_almost_equal(lookup_none[key], lookup_no_arg[key])
