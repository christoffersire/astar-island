#!/usr/bin/env python3
"""
Autoresearch coordinator — orchestrates parallel / sequential experiment runs.

Usage:
    python autoresearch/coordinator.py --n 200 --timeout 300

Options:
    --n N           Number of experiments to run (default: 200)
    --timeout T     Seconds per experiment before killing it (default: 300)
    --seed S        Random seed for config generation (default: 0)
    --workers W     Parallel worker processes (default: 1 = sequential)

Strategy:
    - 50% fully random configs within allowed ranges
    - 50% mutations of the current best config (perturb 1–2 params ±20%)

Results are appended to autoresearch/results.json by each experiment subprocess.
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from copy import deepcopy
from datetime import datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)

CONFIG_PATH = os.path.join(_HERE, "experiment_config.json")
RESULTS_PATH = os.path.join(_HERE, "results.json")
EXPERIMENT_SCRIPT = os.path.join(_HERE, "experiment.py")

# ── Parameter search space ────────────────────────────────────────────────────

PARAM_RANGES = {
    "prior_strength":   (5.0,  100.0),
    "pool_weight":      (0.0,  1.0),
    "coverage_fraction":(0.3,  1.0),
    "min_floor":        (0.001, 0.05),
}

# Integer params
INT_PARAMS = {"n_sim_runs": (50, 5000)}

DEFAULTS = {
    "prior_strength":   10.0,
    "pool_weight":      0.0,
    "coverage_fraction":0.7,
    "n_sim_runs":       200,
    "min_floor":        0.01,
    "sim_params":       {},
}


# ── Config generation ─────────────────────────────────────────────────────────

def random_config(rng: random.Random) -> dict:
    """Generate a fully random config within allowed ranges."""
    config = {}
    for key, (lo, hi) in PARAM_RANGES.items():
        config[key] = rng.uniform(lo, hi)
    for key, (lo, hi) in INT_PARAMS.items():
        config[key] = rng.randint(lo, hi)
    config["sim_params"] = {}
    return config


def mutate_config(base: dict, rng: random.Random, n_params: int = 2) -> dict:
    """Perturb 1–2 parameters of the base config by ±20%."""
    config = deepcopy(base)

    all_keys = list(PARAM_RANGES.keys()) + list(INT_PARAMS.keys())
    keys_to_mutate = rng.sample(all_keys, min(n_params, len(all_keys)))

    for key in keys_to_mutate:
        if key in PARAM_RANGES:
            lo, hi = PARAM_RANGES[key]
            current = config.get(key, (lo + hi) / 2)
            delta = rng.uniform(-0.20, 0.20) * (hi - lo)
            config[key] = max(lo, min(hi, current + delta))
        elif key in INT_PARAMS:
            lo, hi = INT_PARAMS[key]
            current = config.get(key, (lo + hi) // 2)
            delta = int(rng.uniform(-0.20, 0.20) * (hi - lo))
            config[key] = max(lo, min(hi, current + delta))

    config.setdefault("sim_params", {})
    return config


# ── Results management ────────────────────────────────────────────────────────

def load_results() -> list:
    if not os.path.exists(RESULTS_PATH):
        return []
    with open(RESULTS_PATH) as f:
        return json.load(f)


def best_result(results: list) -> dict | None:
    """Return the result with the highest worst_fold (tiebreak: mean_score)."""
    if not results:
        return None
    return max(results, key=lambda r: (r.get("worst_fold", 0.0), r.get("mean_score", 0.0)))


def write_config(config: dict) -> None:
    with open(CONFIG_PATH, "w") as f:
        json.dump(config, f, indent=2)


# ── Experiment runner ─────────────────────────────────────────────────────────

def run_experiment(timeout: int) -> tuple[bool, str]:
    """
    Run a single experiment subprocess.

    Returns (success, output_summary).
    """
    try:
        proc = subprocess.run(
            [sys.executable, EXPERIMENT_SCRIPT],
            cwd=_ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        output = proc.stdout + proc.stderr
        success = proc.returncode == 0
        return success, output
    except subprocess.TimeoutExpired:
        return False, "[coordinator] Experiment timed out."
    except Exception as e:
        return False, f"[coordinator] Subprocess error: {e}"


def extract_last_result(results_before: list, results_after: list) -> dict | None:
    """Return the newly appended result, if any."""
    if len(results_after) > len(results_before):
        return results_after[-1]
    return None


# ── Main loop ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Autoresearch coordinator")
    parser.add_argument("--n", type=int, default=200, help="Number of experiments")
    parser.add_argument("--timeout", type=int, default=300,
                        help="Seconds per experiment (default 300)")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel workers (default 1 = sequential)")
    args = parser.parse_args()

    rng = random.Random(args.seed)

    print("=" * 70)
    print("AUTORESEARCH COORDINATOR")
    print(f"  n={args.n}  timeout={args.timeout}s  seed={args.seed}")
    print("=" * 70)

    results = load_results()
    current_best = best_result(results)

    if current_best:
        print(f"\nCurrent best: worst_fold={current_best['worst_fold']:.2f}"
              f"  mean={current_best['mean_score']:.2f}")
        print(f"  Config: {json.dumps(current_best['config'])}")
    else:
        print("\nNo previous results — starting from scratch.")

    n_improvements = 0
    n_failures = 0
    t_total_start = time.time()

    for trial in range(1, args.n + 1):
        t_trial_start = time.time()

        # Decide: random or mutate
        if current_best is None or rng.random() < 0.5:
            config = random_config(rng)
            strategy = "random"
        else:
            config = mutate_config(current_best["config"], rng)
            strategy = "mutate"

        print(f"\n[{trial}/{args.n}] Strategy={strategy}")
        print(f"  Config: prior_strength={config['prior_strength']:.2f}"
              f"  pool_weight={config['pool_weight']:.2f}"
              f"  coverage_fraction={config['coverage_fraction']:.2f}"
              f"  min_floor={config['min_floor']:.4f}"
              f"  n_sim_runs={config['n_sim_runs']}")

        # Write config and run
        write_config(config)
        results_before = load_results()
        success, output = run_experiment(args.timeout)

        if not success:
            n_failures += 1
            print(f"  FAILED (attempt {n_failures})")
            # Show last few lines of output for debugging
            tail = "\n".join(output.strip().splitlines()[-10:])
            print(f"  Output tail:\n{tail}")
            continue

        # Check for improvement
        results_after = load_results()
        new_result = extract_last_result(results_before, results_after)

        if new_result is None:
            print("  WARNING: No new result found in results.json")
            n_failures += 1
            continue

        new_worst = new_result.get("worst_fold", 0.0)
        new_mean = new_result.get("mean_score", 0.0)

        elapsed = time.time() - t_trial_start
        print(f"  worst_fold={new_worst:.2f}  mean={new_mean:.2f}  ({elapsed:.1f}s)")

        # Compare to best
        prev_worst = current_best["worst_fold"] if current_best else 0.0
        prev_mean = current_best["mean_score"] if current_best else 0.0

        is_win = (new_worst > prev_worst + 0.5) or (
            abs(new_worst - prev_worst) <= 0.5 and new_mean > prev_mean
        )
        guard_ok = new_mean >= (prev_mean - 5.0) if current_best else True

        if is_win and guard_ok:
            n_improvements += 1
            current_best = new_result
            print(f"  *** IMPROVEMENT #{n_improvements} ***"
                  f"  worst_fold {prev_worst:.2f} → {new_worst:.2f}"
                  f"  ({new_worst - prev_worst:+.2f})")
        else:
            print(f"  No improvement (prev best: worst_fold={prev_worst:.2f})")

    # Final summary
    total_elapsed = time.time() - t_total_start
    print("\n" + "=" * 70)
    print("AUTORESEARCH COMPLETE")
    print(f"  Trials: {args.n}  Improvements: {n_improvements}  Failures: {n_failures}")
    print(f"  Total time: {total_elapsed/60:.1f} min")

    final_best = best_result(load_results())
    if final_best:
        print(f"\n  Best config:")
        print(f"    worst_fold : {final_best['worst_fold']:.2f}")
        print(f"    mean_score : {final_best['mean_score']:.2f}")
        print(f"    config     : {json.dumps(final_best['config'], indent=6)}")

        # Write best config back so it's ready to use
        write_config(final_best["config"])
        print(f"\n  Best config written to {CONFIG_PATH}")

    print("=" * 70)


if __name__ == "__main__":
    main()
