#!/usr/bin/env python3
"""
Track E: EM-based Regime Discovery and Soft Regime Blending.

Addresses the #1 failure mode: regime misclassification causing collapse round
to score 7.4 (catastrophic).

Approach:
1. Extract summary statistics from each round's ground truth data
2. Run GMM with k=2,3,4 to discover natural regime clusters
3. Build per-regime feature lookups for each discovered cluster
4. Soft-blend predictions using GMM posterior probabilities
5. Bayesian regime detection from limited viewport observations
6. Leave-one-round-out cross-validation comparing all approaches

Key insight: soft blending naturally hedges against misclassification.
Even if we're 70% wrong about the regime, we still get 30% from the correct
model -- preventing catastrophic KL divergence.
"""

import json
import numpy as np
from collections import defaultdict
from sklearn.mixture import GaussianMixture
from scipy.stats import multivariate_normal

from feature_predictor import (
    load_cache, extract_seeds, normalize_pred, weighted_kl_score,
    build_terrain_baseline, predict_terrain_baseline,
    build_feature_lookup, predict_feature_lookup,
    entropy, kl_divergence, NUM_CLASSES, W, H, MIN_PROB,
)

# Terrain codes
OCEAN = 10
PLAINS = 11
EMPTY = 0
SETTLEMENT = 1
PORT = 2
RUIN = 3
FOREST = 4
MOUNTAIN = 5


# =============================================================================
# 1. Summary Statistics Extraction
# =============================================================================

def extract_round_stats(seeds_for_round):
    """Extract summary statistics vector from a round's ground truth data.

    Returns a dict of scalar statistics that characterize the round's regime.
    These are the features we cluster on with GMM.
    """
    survival_rates = []
    expansion_rates = []
    forest_colonization_rates = []
    ruin_rates = []
    population_growth_rates = []
    forest_stability_rates = []
    empty_reversion_rates = []

    for seed in seeds_for_round:
        grid = np.array(seed["initial_grid"])
        gt = seed["ground_truth"]

        # Settlement/port survival
        settl_mask = (grid == SETTLEMENT) | (grid == PORT)
        if settl_mask.sum() > 0:
            survival = (gt[settl_mask, 1] + gt[settl_mask, 2]).mean()
            survival_rates.append(survival)
            ruin = gt[settl_mask, 3].mean()
            ruin_rates.append(ruin)

        # Plains/empty -> settlement expansion
        plains_mask = (grid == PLAINS) | (grid == EMPTY)
        if plains_mask.sum() > 0:
            expansion = (gt[plains_mask, 1] + gt[plains_mask, 2]).mean()
            expansion_rates.append(expansion)

        # Forest -> settlement colonization
        forest_mask = grid == FOREST
        if forest_mask.sum() > 0:
            forest_col = (gt[forest_mask, 1] + gt[forest_mask, 2]).mean()
            forest_colonization_rates.append(forest_col)
            forest_stab = gt[forest_mask, 4].mean()
            forest_stability_rates.append(forest_stab)

        # Settlement -> empty (reversion to plains)
        if settl_mask.sum() > 0:
            to_empty = gt[settl_mask, 0].mean()
            empty_reversion_rates.append(to_empty)

        # Population growth = net settlement count change
        # Approximated as: total settlement probability across grid vs initial count
        total_init_settl = settl_mask.sum()
        total_expected_settl = (gt[:, :, 1] + gt[:, :, 2]).sum()
        if total_init_settl > 0:
            pop_growth = (total_expected_settl - total_init_settl) / total_init_settl
            population_growth_rates.append(pop_growth)

    stats = {
        "survival_rate": np.mean(survival_rates) if survival_rates else 0.5,
        "expansion_rate": np.mean(expansion_rates) if expansion_rates else 0.0,
        "forest_colonization_rate": np.mean(forest_colonization_rates) if forest_colonization_rates else 0.0,
        "ruin_rate": np.mean(ruin_rates) if ruin_rates else 0.0,
        "population_growth": np.mean(population_growth_rates) if population_growth_rates else 0.0,
        "forest_stability": np.mean(forest_stability_rates) if forest_stability_rates else 0.5,
        "empty_reversion": np.mean(empty_reversion_rates) if empty_reversion_rates else 0.0,
    }
    return stats


def extract_all_round_stats(seeds):
    """Extract stats for each round. Returns (round_ids, feature_matrix, stats_list)."""
    rounds = defaultdict(list)
    for s in seeds:
        rounds[s["round_id"]].append(s)

    round_ids = sorted(rounds.keys())
    stats_list = []
    for rid in round_ids:
        stats = extract_round_stats(rounds[rid])
        stats_list.append(stats)

    # Convert to feature matrix
    feature_names = [
        "survival_rate", "expansion_rate", "forest_colonization_rate",
        "ruin_rate", "population_growth", "forest_stability", "empty_reversion",
    ]
    X = np.array([[s[fn] for fn in feature_names] for s in stats_list])

    return round_ids, X, stats_list, feature_names


# =============================================================================
# 2. EM Mixture Model for Regime Discovery
# =============================================================================

def discover_regimes_gmm(X, round_ids, max_k=4, verbose=True):
    """Run GMM with k=2,3,...,max_k and select best by BIC.

    With only 5 data points, we need strong regularization. We use:
    - Diagonal covariance (fewer parameters)
    - reg_covar to prevent singular covariances
    - Multiple random initializations
    """
    n_samples = X.shape[0]
    n_features = X.shape[1]

    if verbose:
        print(f"  GMM input: {n_samples} rounds, {n_features} features")
        print(f"  Feature ranges:")
        feature_names = [
            "survival_rate", "expansion_rate", "forest_colonization_rate",
            "ruin_rate", "population_growth", "forest_stability", "empty_reversion",
        ]
        for i, fn in enumerate(feature_names):
            print(f"    {fn}: {X[:, i].min():.4f} - {X[:, i].max():.4f} "
                  f"(mean={X[:, i].mean():.4f}, std={X[:, i].std():.4f})")

    # Standardize features for GMM
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_std[X_std < 1e-6] = 1.0  # avoid division by zero
    X_scaled = (X - X_mean) / X_std

    results = {}

    for k in range(2, min(max_k + 1, n_samples)):
        # With n_samples=5, k=4 leaves only 1 sample per cluster on average
        # Use diagonal covariance and heavy regularization
        gmm = GaussianMixture(
            n_components=k,
            covariance_type="diag",
            reg_covar=1e-2,  # strong regularization for small sample
            n_init=50,       # many restarts
            max_iter=500,
            random_state=42,
            warm_start=False,
        )
        gmm.fit(X_scaled)

        bic = gmm.bic(X_scaled)
        aic = gmm.aic(X_scaled)
        labels = gmm.predict(X_scaled)
        posteriors = gmm.predict_proba(X_scaled)

        results[k] = {
            "gmm": gmm,
            "bic": bic,
            "aic": aic,
            "labels": labels,
            "posteriors": posteriors,
            "X_mean": X_mean,
            "X_std": X_std,
        }

        if verbose:
            print(f"\n  k={k}: BIC={bic:.1f}, AIC={aic:.1f}")
            for i, rid in enumerate(round_ids):
                label = labels[i]
                probs = posteriors[i]
                prob_str = ", ".join(f"C{j}={p:.2f}" for j, p in enumerate(probs))
                print(f"    {rid[:8]} -> cluster {label} ({prob_str})")

    # Select best k by BIC (lower is better)
    best_k = min(results, key=lambda k: results[k]["bic"])

    # However, with only 5 data points, penalize complexity extra
    # Apply a manual penalty: +50 per extra component beyond k=2
    adjusted_scores = {}
    for k in results:
        # Extra penalty for small samples: BIC already penalizes, but
        # with n=5 the penalty may not be strong enough
        adjusted_scores[k] = results[k]["bic"] + 30 * (k - 2)

    best_k_adjusted = min(adjusted_scores, key=lambda k: adjusted_scores[k])

    if verbose:
        print(f"\n  Best k (BIC): {best_k}")
        print(f"  Best k (adjusted for n={n_samples}): {best_k_adjusted}")
        for k in sorted(adjusted_scores):
            print(f"    k={k}: BIC={results[k]['bic']:.1f}, "
                  f"adjusted={adjusted_scores[k]:.1f}")

    return results, best_k_adjusted


# =============================================================================
# 3. Regime Fingerprinting
# =============================================================================

class RegimeFingerprinter:
    """Creates per-regime fingerprints from observable statistics.

    These fingerprints are designed to be computable from a FEW viewport
    observations (not the full grid).
    """

    def __init__(self):
        self.regime_fingerprints = {}  # regime_label -> mean, cov of observable stats
        self.n_regimes = 0
        self.gmm_result = None

    def fit_from_gmm(self, gmm_result, round_ids, seeds, k):
        """Build fingerprints from GMM clustering result.

        For each GMM cluster, compute the distribution of observable statistics
        across all seeds assigned to that cluster.
        """
        info = gmm_result[k]
        labels = info["labels"]
        posteriors = info["posteriors"]
        self.n_regimes = k
        self.gmm_result = info

        # Group seeds by cluster assignment
        rounds_dict = defaultdict(list)
        for s in seeds:
            rounds_dict[s["round_id"]].append(s)

        cluster_seeds = defaultdict(list)
        cluster_round_ids = defaultdict(list)
        for i, rid in enumerate(round_ids):
            cluster = labels[i]
            cluster_seeds[cluster].extend(rounds_dict[rid])
            cluster_round_ids[cluster].append(rid)

        # For each cluster, compute observable statistics
        for cluster_id in range(k):
            c_seeds = cluster_seeds[cluster_id]
            if not c_seeds:
                continue

            obs_stats = self._compute_observable_stats(c_seeds)
            self.regime_fingerprints[cluster_id] = {
                "observable_stats": obs_stats,
                "n_seeds": len(c_seeds),
                "round_ids": cluster_round_ids[cluster_id],
            }

        return self

    def _compute_observable_stats(self, seeds):
        """Compute distributions of stats that are observable from viewports.

        Returns dict of stat_name -> {"mean": float, "std": float, "values": list}
        """
        # Per-seed statistics (computable from viewport observations)
        survival_per_seed = []
        ruin_per_seed = []
        expansion_per_seed = []
        forest_col_per_seed = []
        to_empty_per_seed = []
        forest_stab_per_seed = []

        for seed in seeds:
            grid = np.array(seed["initial_grid"])
            gt = seed["ground_truth"]

            settl_mask = (grid == SETTLEMENT) | (grid == PORT)
            if settl_mask.sum() > 0:
                survival_per_seed.append(
                    (gt[settl_mask, 1] + gt[settl_mask, 2]).mean()
                )
                ruin_per_seed.append(gt[settl_mask, 3].mean())
                to_empty_per_seed.append(gt[settl_mask, 0].mean())

            plains_mask = (grid == PLAINS) | (grid == EMPTY)
            if plains_mask.sum() > 0:
                expansion_per_seed.append(
                    (gt[plains_mask, 1] + gt[plains_mask, 2]).mean()
                )

            forest_mask = grid == FOREST
            if forest_mask.sum() > 0:
                forest_col_per_seed.append(
                    (gt[forest_mask, 1] + gt[forest_mask, 2]).mean()
                )
                forest_stab_per_seed.append(gt[forest_mask, 4].mean())

        stats = {}
        for name, values in [
            ("survival_rate", survival_per_seed),
            ("ruin_rate", ruin_per_seed),
            ("expansion_rate", expansion_per_seed),
            ("forest_colonization_rate", forest_col_per_seed),
            ("to_empty_rate", to_empty_per_seed),
            ("forest_stability", forest_stab_per_seed),
        ]:
            if values:
                stats[name] = {
                    "mean": np.mean(values),
                    "std": max(np.std(values), 0.01),  # floor to avoid zero std
                    "values": values,
                }

        return stats

    def classify_from_observations(self, observed_stats):
        """Classify regime from observed viewport statistics.

        observed_stats: dict with keys like "survival_rate", "expansion_rate", etc.
        Each value is a float (the observed rate).

        Returns: dict of cluster_id -> posterior probability
        """
        if not self.regime_fingerprints:
            # Uniform if no fingerprints
            return {0: 1.0}

        log_likelihoods = {}
        for cluster_id, fp in self.regime_fingerprints.items():
            obs = fp["observable_stats"]
            log_lik = 0.0
            n_matched = 0

            for stat_name, stat_info in obs.items():
                if stat_name in observed_stats:
                    observed_val = observed_stats[stat_name]
                    mu = stat_info["mean"]
                    sigma = max(stat_info["std"], 0.02)

                    # Log-likelihood under Gaussian
                    ll = -0.5 * ((observed_val - mu) / sigma) ** 2
                    ll -= np.log(sigma)
                    log_lik += ll
                    n_matched += 1

            if n_matched > 0:
                log_likelihoods[cluster_id] = log_lik
            else:
                log_likelihoods[cluster_id] = 0.0

        # Convert to posteriors (uniform prior over clusters)
        max_ll = max(log_likelihoods.values())
        posteriors = {}
        total = 0.0
        for cid, ll in log_likelihoods.items():
            p = np.exp(ll - max_ll)  # numerical stability
            posteriors[cid] = p
            total += p

        if total > 0:
            for cid in posteriors:
                posteriors[cid] /= total

        return posteriors


# =============================================================================
# 4. Soft Regime Blending Predictor
# =============================================================================

class SoftRegimePredictor:
    """Predicts using soft blending across multiple regime-specific models.

    Instead of hard classification (pick one regime), we compute:
        P(prediction | obs) = sum_k P(regime_k | obs) * P(prediction | regime_k)

    This naturally hedges against regime misclassification.
    """

    def __init__(self):
        self.regime_lookups = {}      # cluster_id -> feature_lookup
        self.regime_baselines = {}    # cluster_id -> terrain_baseline
        self.fallback_lookup = None
        self.fallback_baseline = None
        self.n_regimes = 0

    def train(self, seeds, round_ids, labels, posteriors=None):
        """Train per-regime models from clustered data.

        Args:
            seeds: list of seed dicts
            round_ids: list of round IDs (ordered same as labels)
            labels: hard cluster assignment per round
            posteriors: soft cluster assignment per round (n_rounds x k)
        """
        rounds_dict = defaultdict(list)
        for s in seeds:
            rounds_dict[s["round_id"]].append(s)

        round_to_idx = {rid: i for i, rid in enumerate(round_ids)}
        self.n_regimes = max(labels) + 1

        for cluster_id in range(self.n_regimes):
            # Collect seeds for this cluster
            # With soft assignment, weight seeds by posterior probability
            if posteriors is not None:
                # Use soft assignment: include all seeds, weighted by posterior
                cluster_seeds = []
                cluster_weights = []
                for rid in round_ids:
                    idx = round_to_idx[rid]
                    w = posteriors[idx, cluster_id]
                    if w > 0.01:  # skip negligible weights
                        for s in rounds_dict[rid]:
                            cluster_seeds.append(s)
                            cluster_weights.append(w)
            else:
                # Hard assignment
                cluster_seeds = []
                for i, rid in enumerate(round_ids):
                    if labels[i] == cluster_id:
                        cluster_seeds.extend(rounds_dict[rid])

            if not cluster_seeds:
                continue

            # Build models for this regime
            # For weighted training, we replicate seeds proportional to weight
            if posteriors is not None and cluster_weights:
                # Normalize weights
                max_w = max(cluster_weights)
                # Round weights: weight 1.0 -> full count, 0.5 -> half count
                weighted_seeds = []
                for s, w in zip(cluster_seeds, cluster_weights):
                    # Use weight as a scaling factor for the number of copies
                    n_copies = max(1, round(w / max_w * 3))
                    weighted_seeds.extend([s] * n_copies)
                cluster_seeds = weighted_seeds

            self.regime_baselines[cluster_id] = build_terrain_baseline(cluster_seeds)
            self.regime_lookups[cluster_id] = build_feature_lookup(cluster_seeds)

        # Fallback model trained on all data
        self.fallback_baseline = build_terrain_baseline(seeds)
        self.fallback_lookup = build_feature_lookup(seeds)

    def predict_hard(self, initial_grid, regime_id):
        """Predict using a single regime model."""
        if regime_id in self.regime_lookups:
            return predict_feature_lookup(
                initial_grid,
                self.regime_lookups[regime_id],
                self.regime_baselines[regime_id],
            )
        return predict_feature_lookup(
            initial_grid, self.fallback_lookup, self.fallback_baseline
        )

    def predict_soft(self, initial_grid, regime_posteriors):
        """Predict using soft blending across all regime models.

        regime_posteriors: dict of cluster_id -> probability
        """
        blended = np.zeros((H, W, NUM_CLASSES))
        total_weight = 0.0

        for cluster_id, weight in regime_posteriors.items():
            if weight < 0.001:
                continue
            if cluster_id in self.regime_lookups:
                pred = predict_feature_lookup(
                    initial_grid,
                    self.regime_lookups[cluster_id],
                    self.regime_baselines[cluster_id],
                )
                blended += weight * pred
                total_weight += weight

        # If some clusters had no model, fill remainder with fallback
        if total_weight < 0.999:
            fallback_pred = predict_feature_lookup(
                initial_grid, self.fallback_lookup, self.fallback_baseline
            )
            blended += (1.0 - total_weight) * fallback_pred

        return normalize_pred(blended)

    def predict_safety_blended(self, initial_grid, regime_posteriors,
                                safety_floor=0.1):
        """Predict with a safety floor: always blend in at least safety_floor
        from each regime model.

        This is the key innovation: even if we're 90% sure it's survival,
        we still include 10% from the collapse model. This prevents
        catastrophic KL divergence when we're wrong.
        """
        n_regimes = self.n_regimes
        if n_regimes == 0:
            return predict_feature_lookup(
                initial_grid, self.fallback_lookup, self.fallback_baseline
            )

        # Apply safety floor: redistribute probability mass
        adjusted_posteriors = {}
        for cid in range(n_regimes):
            if cid in self.regime_lookups:
                raw_p = regime_posteriors.get(cid, 0.0)
                adjusted_posteriors[cid] = max(raw_p, safety_floor / n_regimes)

        # Renormalize
        total = sum(adjusted_posteriors.values())
        if total > 0:
            for cid in adjusted_posteriors:
                adjusted_posteriors[cid] /= total

        return self.predict_soft(initial_grid, adjusted_posteriors)


# =============================================================================
# 5. Robust Regime Detection from Limited Observations
# =============================================================================

def simulate_query_from_gt(ground_truth, initial_grid, vx, vy, vw, vh, rng):
    """Simulate an API query by sampling from ground truth distributions."""
    class_to_terrain = {0: 11, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5}
    observed_grid = []
    for dy in range(vh):
        row = []
        y = vy + dy
        for dx in range(vw):
            x = vx + dx
            if y >= H or x >= W:
                row.append(0)
                continue
            init = initial_grid[y][x]
            if init == OCEAN:
                row.append(OCEAN)
            elif init == MOUNTAIN:
                row.append(MOUNTAIN)
            else:
                cls = rng.choice(6, p=ground_truth[y, x])
                row.append(class_to_terrain[cls])
        observed_grid.append(row)
    return observed_grid


def extract_viewport_stats(observations, initial_grid):
    """Extract regime statistics from viewport observations.

    Returns dict of observable statistics computable from limited viewports.
    """
    grid = np.array(initial_grid)

    n_settl = 0
    n_survived = 0
    n_to_ruin = 0
    n_to_empty = 0
    n_to_forest = 0

    n_plains = 0
    n_plains_to_settl = 0

    n_forest = 0
    n_forest_stayed = 0
    n_forest_to_settl = 0

    for obs in observations:
        vx, vy = obs["vx"], obs["vy"]
        obs_grid = obs["grid"]
        for dy, row in enumerate(obs_grid):
            for dx, cell in enumerate(row):
                y, x = vy + dy, vx + dx
                if y >= H or x >= W:
                    continue
                init = grid[y, x]

                if init in (SETTLEMENT, PORT):
                    n_settl += 1
                    if cell in (SETTLEMENT, PORT):
                        n_survived += 1
                    elif cell == RUIN:
                        n_to_ruin += 1
                    elif cell == FOREST:
                        n_to_forest += 1
                    elif cell in (EMPTY, PLAINS, OCEAN):
                        n_to_empty += 1

                elif init in (PLAINS, EMPTY):
                    n_plains += 1
                    if cell in (SETTLEMENT, PORT):
                        n_plains_to_settl += 1

                elif init == FOREST:
                    n_forest += 1
                    if cell == FOREST:
                        n_forest_stayed += 1
                    elif cell in (SETTLEMENT, PORT):
                        n_forest_to_settl += 1

    stats = {}
    if n_settl > 0:
        stats["survival_rate"] = n_survived / n_settl
        stats["ruin_rate"] = n_to_ruin / n_settl
        stats["to_empty_rate"] = n_to_empty / n_settl
        stats["n_settlements_observed"] = n_settl
    if n_plains > 0:
        stats["expansion_rate"] = n_plains_to_settl / n_plains
    if n_forest > 0:
        stats["forest_stability"] = n_forest_stayed / n_forest
        stats["forest_colonization_rate"] = n_forest_to_settl / n_forest

    return stats


def select_informative_viewports(initial_grid, n_viewports=3):
    """Select viewports that will best reveal the regime.

    Prioritize viewports with many initial settlements (most informative
    for survival/collapse detection).
    """
    grid = np.array(initial_grid)

    candidates = []
    for vy in range(0, H - 14, 3):
        for vx in range(0, W - 14, 3):
            vw = min(15, W - vx)
            vh = min(15, H - vy)
            window = grid[vy:vy+vh, vx:vx+vw]
            n_settl = np.sum((window == SETTLEMENT) | (window == PORT))
            n_dynamic = np.sum((window != OCEAN) & (window != MOUNTAIN))
            # Score: settlements are most informative, but also want some
            # plains and forests for expansion/stability detection
            n_forest = np.sum(window == FOREST)
            n_plains = np.sum((window == PLAINS) | (window == EMPTY))
            score = n_settl * 10 + n_forest + n_plains
            if n_settl > 0:  # must have at least one settlement
                candidates.append((score, vx, vy, vw, vh))

    candidates.sort(reverse=True)

    # Pick non-overlapping viewports
    selected = []
    for score, vx, vy, vw, vh in candidates:
        if len(selected) >= n_viewports:
            break
        overlap = False
        for svx, svy, svw, svh in selected:
            if (vx < svx + svw and vx + vw > svx and
                vy < svy + svh and vy + vh > svy):
                overlap = True
                break
        if not overlap:
            selected.append((vx, vy, vw, vh))

    return selected


class BayesianRegimeDetector:
    """Bayesian regime detection from limited viewport observations.

    P(regime_k | observations) proportional to P(observations | regime_k) * P(regime_k)

    P(observations | regime_k) is computed from the regime fingerprint:
    for each observable statistic, we model P(stat | regime_k) as Gaussian.
    """

    def __init__(self, fingerprinter, prior_weights=None):
        """
        Args:
            fingerprinter: trained RegimeFingerprinter
            prior_weights: dict of cluster_id -> prior probability (uniform if None)
        """
        self.fingerprinter = fingerprinter
        self.prior_weights = prior_weights or {}
        self.n_regimes = fingerprinter.n_regimes

    def detect(self, observed_stats, n_samples=1):
        """Compute posterior over regimes given observed stats.

        observed_stats: dict from extract_viewport_stats()
        n_samples: number of settlement observations (affects uncertainty)

        Returns: dict of cluster_id -> posterior probability
        """
        fp = self.fingerprinter

        if not fp.regime_fingerprints:
            return {0: 1.0}

        log_posteriors = {}

        for cluster_id, regime_info in fp.regime_fingerprints.items():
            # Prior
            prior = self.prior_weights.get(cluster_id,
                                            1.0 / len(fp.regime_fingerprints))
            log_prior = np.log(max(prior, 1e-10))

            # Likelihood from observable stats
            obs = regime_info["observable_stats"]
            log_lik = 0.0

            for stat_name, stat_info in obs.items():
                if stat_name not in observed_stats:
                    continue

                observed_val = observed_stats[stat_name]
                mu = stat_info["mean"]
                sigma = max(stat_info["std"], 0.02)

                # Adjust sigma for observation noise:
                # When n_samples is small, the observed rate has high variance
                # Effective sigma = sqrt(sigma^2 + sampling_noise^2)
                n_obs = observed_stats.get("n_settlements_observed", n_samples)
                if stat_name in ("survival_rate", "ruin_rate", "to_empty_rate"):
                    # Binomial observation noise
                    p_hat = max(min(observed_val, 0.99), 0.01)
                    obs_noise = np.sqrt(p_hat * (1 - p_hat) / max(n_obs, 1))
                    effective_sigma = np.sqrt(sigma**2 + obs_noise**2)
                else:
                    effective_sigma = sigma

                # Log-likelihood under Gaussian
                ll = -0.5 * ((observed_val - mu) / effective_sigma) ** 2
                ll -= np.log(effective_sigma)
                log_lik += ll

            log_posteriors[cluster_id] = log_prior + log_lik

        # Convert to posteriors
        max_lp = max(log_posteriors.values())
        posteriors = {}
        total = 0.0
        for cid, lp in log_posteriors.items():
            p = np.exp(lp - max_lp)
            posteriors[cid] = p
            total += p

        if total > 0:
            for cid in posteriors:
                posteriors[cid] /= total

        return posteriors

    def detect_sequential(self, observations_list, initial_grid):
        """Detect regime by incorporating observations one at a time.

        Shows how posterior evolves as more viewports are observed.
        Returns list of posteriors (one per observation added).
        """
        all_obs = []
        posterior_history = []

        for obs in observations_list:
            all_obs.append(obs)
            stats = extract_viewport_stats(all_obs, initial_grid)
            posteriors = self.detect(stats)
            posterior_history.append(posteriors.copy())

        return posterior_history


# =============================================================================
# 6. Binary Regime Detection (current approach, for comparison)
# =============================================================================

def detect_binary_regime(observed_stats):
    """Current binary detection: survival vs collapse.

    Returns ("survival", confidence) or ("collapse", confidence).
    """
    survival_rate = observed_stats.get("survival_rate", 0.5)
    n_obs = observed_stats.get("n_settlements_observed", 0)

    if n_obs == 0:
        return "unknown", 0.0

    if survival_rate < 0.15:
        confidence = min(1.0, n_obs / 5)
        return "collapse", confidence
    elif survival_rate > 0.20:
        confidence = min(1.0, n_obs / 5)
        return "survival", confidence
    else:
        return "uncertain", min(0.5, n_obs / 10)


class BinaryRegimePredictor:
    """Binary regime predictor (current approach) for comparison."""

    def __init__(self):
        self.survival_lookup = None
        self.survival_baseline = None
        self.collapse_lookup = None
        self.collapse_baseline = None
        self.fallback_lookup = None
        self.fallback_baseline = None

    def train(self, seeds):
        rounds = defaultdict(list)
        for s in seeds:
            rounds[s["round_id"]].append(s)

        survival_seeds = []
        collapse_seeds = []
        for rid, rseeds in rounds.items():
            stats = extract_round_stats(rseeds)
            if stats["survival_rate"] < 0.10:
                collapse_seeds.extend(rseeds)
            else:
                survival_seeds.extend(rseeds)

        if survival_seeds:
            self.survival_baseline = build_terrain_baseline(survival_seeds)
            self.survival_lookup = build_feature_lookup(survival_seeds)
        if collapse_seeds:
            self.collapse_baseline = build_terrain_baseline(collapse_seeds)
            self.collapse_lookup = build_feature_lookup(collapse_seeds)

        self.fallback_baseline = build_terrain_baseline(seeds)
        self.fallback_lookup = build_feature_lookup(seeds)

    def predict(self, initial_grid, regime, confidence):
        if regime == "collapse" and self.collapse_lookup and confidence > 0.3:
            pred = predict_feature_lookup(
                initial_grid, self.collapse_lookup, self.collapse_baseline
            )
            if confidence < 0.7:
                fallback = predict_feature_lookup(
                    initial_grid, self.fallback_lookup, self.fallback_baseline
                )
                pred = confidence * pred + (1 - confidence) * fallback
                pred = normalize_pred(pred)
            return pred
        elif regime == "survival" and self.survival_lookup and confidence > 0.3:
            pred = predict_feature_lookup(
                initial_grid, self.survival_lookup, self.survival_baseline
            )
            if confidence < 0.7:
                fallback = predict_feature_lookup(
                    initial_grid, self.fallback_lookup, self.fallback_baseline
                )
                pred = confidence * pred + (1 - confidence) * fallback
                pred = normalize_pred(pred)
            return pred
        else:
            return predict_feature_lookup(
                initial_grid, self.fallback_lookup, self.fallback_baseline
            )


# =============================================================================
# 7. Evaluation: Leave-One-Round-Out Cross-Validation
# =============================================================================

def evaluate_all_approaches(cache, n_detection_queries=3, n_replay_runs=30,
                            safety_floors=(0.0, 0.05, 0.10, 0.15, 0.20, 0.30)):
    """Full evaluation comparing all approaches.

    Approaches compared:
    1. No regime detection (baseline, mixed model)
    2. Binary regime detection (current approach)
    3. GMM regime detection (hard assignment)
    4. GMM + soft blending
    5. GMM + safety-floor blending (various floors)

    Evaluated via leave-one-round-out CV with simulated API queries.
    """
    seeds = extract_seeds(cache)
    round_ids_all = sorted(set(s["round_id"] for s in seeds))

    print(f"Data: {len(seeds)} seeds from {len(round_ids_all)} rounds")
    print(f"Detection queries per seed: {n_detection_queries}")
    print(f"Replay runs per fold: {n_replay_runs}")
    print()

    # ── Step 1: Global regime discovery (for information) ──
    print("=" * 70)
    print("STEP 1: Global Regime Discovery (all rounds)")
    print("=" * 70)
    round_ids_sorted, X_all, stats_all, feature_names = extract_all_round_stats(seeds)
    gmm_results_all, best_k_all = discover_regimes_gmm(X_all, round_ids_sorted)
    print()

    # ── Step 2: Leave-one-round-out evaluation ──
    print("=" * 70)
    print("STEP 2: Leave-One-Round-Out Cross-Validation")
    print("=" * 70)

    # Results accumulator
    approach_scores = defaultdict(lambda: defaultdict(list))

    for fold_idx, held_out in enumerate(round_ids_all):
        train_seeds = [s for s in seeds if s["round_id"] != held_out]
        test_seeds = [s for s in seeds if s["round_id"] == held_out]
        train_round_ids = sorted(set(s["round_id"] for s in train_seeds))

        print(f"\n{'─' * 70}")
        print(f"Fold {fold_idx + 1}/{len(round_ids_all)}: held out {held_out[:8]}")
        true_stats = extract_round_stats(test_seeds)
        print(f"  True regime: survival={true_stats['survival_rate']:.3f}, "
              f"expansion={true_stats['expansion_rate']:.3f}, "
              f"forest_stab={true_stats['forest_stability']:.3f}")

        # ── Train all models ──

        # 2a. Baseline: no regime (mixed model)
        baseline_lookup = build_feature_lookup(train_seeds)
        baseline_terrain = build_terrain_baseline(train_seeds)

        # 2b. Binary regime predictor
        binary_predictor = BinaryRegimePredictor()
        binary_predictor.train(train_seeds)

        # 2c. GMM regime discovery on training rounds
        train_rids, X_train, stats_train, _ = extract_all_round_stats(train_seeds)
        # With only 4 training rounds, GMM is limited -- try k=2,3
        max_k_train = min(3, len(train_rids) - 1)

        if max_k_train >= 2:
            gmm_results, best_k = discover_regimes_gmm(
                X_train, train_rids, max_k=max_k_train, verbose=False
            )
            gmm_info = gmm_results[best_k]
            gmm_labels = gmm_info["labels"]
            gmm_posteriors_train = gmm_info["posteriors"]

            # Train fingerprinter
            fingerprinter = RegimeFingerprinter()
            fingerprinter.fit_from_gmm(gmm_results, train_rids, train_seeds, best_k)

            # Train soft regime predictor
            soft_predictor = SoftRegimePredictor()
            soft_predictor.train(
                train_seeds, train_rids,
                gmm_labels, gmm_posteriors_train,
            )

            # Build Bayesian detector
            # Prior weights from GMM component weights
            gmm_obj = gmm_info["gmm"]
            prior_weights = {i: w for i, w in enumerate(gmm_obj.weights_)}
            detector = BayesianRegimeDetector(fingerprinter, prior_weights)
        else:
            # Not enough rounds for GMM - fall back to binary only
            best_k = 0
            fingerprinter = None
            soft_predictor = None
            detector = None

        # ── Evaluate on held-out round ──

        for run in range(n_replay_runs):
            rng = np.random.default_rng(run * 1000 + fold_idx * 100 + 42)

            for seed in test_seeds:
                grid = seed["initial_grid"]
                gt = seed["ground_truth"]

                # Simulate viewport observations
                viewports = select_informative_viewports(
                    grid, n_viewports=n_detection_queries
                )
                observations = []
                for vx, vy, vw, vh in viewports:
                    obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                    observations.append({
                        "vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid
                    })

                obs_stats = extract_viewport_stats(observations, grid)

                # ── Approach 1: No regime (baseline) ──
                pred_baseline = predict_feature_lookup(
                    grid, baseline_lookup, baseline_terrain
                )
                score_baseline = weighted_kl_score(gt, pred_baseline)
                approach_scores["1_no_regime"][held_out].append(score_baseline)

                # ── Approach 2: Binary regime detection ──
                regime, confidence = detect_binary_regime(obs_stats)
                pred_binary = binary_predictor.predict(grid, regime, confidence)
                score_binary = weighted_kl_score(gt, pred_binary)
                approach_scores["2_binary"][held_out].append(score_binary)

                if soft_predictor is not None and detector is not None:
                    # ── Approach 3: GMM hard assignment ──
                    posteriors = detector.detect(obs_stats)
                    best_cluster = max(posteriors, key=posteriors.get)
                    pred_hard = soft_predictor.predict_hard(grid, best_cluster)
                    score_hard = weighted_kl_score(gt, pred_hard)
                    approach_scores["3_gmm_hard"][held_out].append(score_hard)

                    # ── Approach 4: GMM soft blending ──
                    pred_soft = soft_predictor.predict_soft(grid, posteriors)
                    score_soft = weighted_kl_score(gt, pred_soft)
                    approach_scores["4_gmm_soft"][held_out].append(score_soft)

                    # ── Approach 5: Safety-floor blending ──
                    for floor in safety_floors:
                        if floor == 0.0:
                            # Same as soft blending
                            approach_scores[f"5_safety_{floor:.2f}"][held_out].append(
                                score_soft)
                        else:
                            pred_safe = soft_predictor.predict_safety_blended(
                                grid, posteriors, safety_floor=floor
                            )
                            score_safe = weighted_kl_score(gt, pred_safe)
                            approach_scores[f"5_safety_{floor:.2f}"][held_out].append(
                                score_safe)

    # ── Report results ──
    print("\n" + "=" * 70)
    print("RESULTS: Leave-One-Round-Out Cross-Validation")
    print("=" * 70)

    # Identify the collapse round
    collapse_round = None
    for rid in round_ids_all:
        rseeds = [s for s in seeds if s["round_id"] == rid]
        stats = extract_round_stats(rseeds)
        if stats["survival_rate"] < 0.10:
            collapse_round = rid
            break

    approach_names = sorted(approach_scores.keys())

    # Print header
    header = f"{'Approach':<25}"
    for rid in round_ids_all:
        label = rid[:8]
        if rid == collapse_round:
            label += "*"
        header += f"  {label:>10}"
    header += f"  {'Mean':>8}  {'Worst':>8}"
    print(f"\n{header}")
    print("-" * len(header))

    best_worst_score = 0.0
    best_worst_approach = ""

    for approach in approach_names:
        row = f"{approach:<25}"
        round_means = []
        for rid in round_ids_all:
            scores = approach_scores[approach].get(rid, [])
            if scores:
                mean_score = np.mean(scores)
                round_means.append(mean_score)
                row += f"  {mean_score:>10.2f}"
            else:
                row += f"  {'N/A':>10}"

        if round_means:
            overall_mean = np.mean(round_means)
            worst = min(round_means)
            row += f"  {overall_mean:>8.2f}  {worst:>8.2f}"

            if worst > best_worst_score:
                best_worst_score = worst
                best_worst_approach = approach
        print(row)

    print(f"\n  * = collapse round")
    print(f"\n  Best worst-case: {best_worst_approach} (worst round = {best_worst_score:.2f})")

    # ── Detailed collapse round analysis ──
    if collapse_round:
        print(f"\n{'=' * 70}")
        print(f"COLLAPSE ROUND ANALYSIS ({collapse_round[:8]})")
        print(f"{'=' * 70}")

        for approach in approach_names:
            scores = approach_scores[approach].get(collapse_round, [])
            if scores:
                mean_s = np.mean(scores)
                std_s = np.std(scores)
                p5 = np.percentile(scores, 5)
                p95 = np.percentile(scores, 95)
                print(f"  {approach:<25}: {mean_s:.2f} +/- {std_s:.2f} "
                      f"[p5={p5:.2f}, p95={p95:.2f}]")

    return approach_scores


# =============================================================================
# 8. Regime Detection Sensitivity Analysis
# =============================================================================

def analyze_detection_sensitivity(cache, max_queries=8, n_runs=50):
    """How many viewport queries are needed for reliable regime detection?

    For each fold, simulate increasing numbers of queries and track
    how the detection posterior evolves.
    """
    seeds = extract_seeds(cache)
    round_ids_all = sorted(set(s["round_id"] for s in seeds))

    print("=" * 70)
    print("DETECTION SENSITIVITY: Queries needed for reliable detection")
    print("=" * 70)

    for held_out in round_ids_all:
        train_seeds = [s for s in seeds if s["round_id"] != held_out]
        test_seeds = [s for s in seeds if s["round_id"] == held_out]
        train_rids = sorted(set(s["round_id"] for s in train_seeds))

        # True regime stats
        true_stats = extract_round_stats(test_seeds)
        is_collapse = true_stats["survival_rate"] < 0.10

        # Train GMM
        train_rids_list, X_train, _, _ = extract_all_round_stats(train_seeds)
        max_k = min(3, len(train_rids_list) - 1)
        if max_k < 2:
            continue

        gmm_results, best_k = discover_regimes_gmm(
            X_train, train_rids_list, max_k=max_k, verbose=False
        )
        fingerprinter = RegimeFingerprinter()
        fingerprinter.fit_from_gmm(gmm_results, train_rids_list, train_seeds, best_k)

        gmm_info = gmm_results[best_k]
        gmm_obj = gmm_info["gmm"]
        prior_weights = {i: w for i, w in enumerate(gmm_obj.weights_)}
        detector = BayesianRegimeDetector(fingerprinter, prior_weights)

        # Identify which cluster is closest to the held-out regime
        # For collapse: find cluster with lowest survival rate
        # For survival: find cluster with highest survival rate
        collapse_cluster = None
        lowest_survival_cluster = None
        lowest_survival_val = 1.0
        for cid, fp in fingerprinter.regime_fingerprints.items():
            obs = fp["observable_stats"]
            if "survival_rate" in obs:
                surv = obs["survival_rate"]["mean"]
                if surv < 0.10:
                    collapse_cluster = cid
                if surv < lowest_survival_val:
                    lowest_survival_val = surv
                    lowest_survival_cluster = cid

        # If no explicit collapse cluster, use the lowest-survival one as proxy
        best_cluster_for_collapse = collapse_cluster if collapse_cluster is not None else lowest_survival_cluster

        print(f"\n  Held out: {held_out[:8]} "
              f"({'COLLAPSE' if is_collapse else 'survival'}, "
              f"true_survival={true_stats['survival_rate']:.3f})")
        if is_collapse and collapse_cluster is None:
            print(f"    (No true collapse cluster in training; "
                  f"using lowest-survival cluster {best_cluster_for_collapse} "
                  f"with survival={lowest_survival_val:.3f} as proxy)")

        # Run detection with increasing query counts
        for n_queries in range(1, max_queries + 1):
            correct_count = 0
            posterior_correct_sum = 0.0

            for run in range(n_runs):
                rng = np.random.default_rng(run * 1000 + 42)

                for seed in test_seeds:
                    grid = seed["initial_grid"]
                    gt = seed["ground_truth"]

                    viewports = select_informative_viewports(grid, n_viewports=n_queries)
                    observations = []
                    for vx, vy, vw, vh in viewports:
                        obs_grid = simulate_query_from_gt(gt, grid, vx, vy, vw, vh, rng)
                        observations.append({
                            "vx": vx, "vy": vy, "vw": vw, "vh": vh, "grid": obs_grid
                        })

                    obs_stats = extract_viewport_stats(observations, grid)
                    posteriors = detector.detect(obs_stats)

                    # Check binary classification accuracy
                    binary_regime, binary_conf = detect_binary_regime(obs_stats)
                    if is_collapse:
                        if binary_regime == "collapse":
                            correct_count += 1
                    else:
                        if binary_regime == "survival":
                            correct_count += 1

                    # Track posterior on "correct" cluster
                    # For collapse: posterior on collapse cluster or
                    #   lowest-survival cluster (best proxy)
                    # For survival: posterior on non-collapse clusters
                    if is_collapse:
                        target_cluster = best_cluster_for_collapse
                        if target_cluster is not None:
                            posterior_correct_sum += posteriors.get(target_cluster, 0.0)
                    else:
                        non_collapse_p = sum(
                            p for cid, p in posteriors.items()
                            if cid != collapse_cluster
                        )
                        posterior_correct_sum += non_collapse_p

            total_attempts = n_runs * len(test_seeds)
            binary_accuracy = correct_count / total_attempts
            mean_posterior = posterior_correct_sum / total_attempts

            print(f"    {n_queries} queries: binary_acc={binary_accuracy:.3f}, "
                  f"bayesian_posterior={mean_posterior:.3f}")


# =============================================================================
# 9. Per-Regime Feature Analysis
# =============================================================================

def analyze_regime_features(cache):
    """Analyze which features best discriminate between regimes.

    For each pair of regimes, compute the feature importance
    (separation / noise ratio).
    """
    seeds = extract_seeds(cache)
    round_ids, X, stats_list, feature_names = extract_all_round_stats(seeds)

    print("=" * 70)
    print("REGIME FEATURE ANALYSIS")
    print("=" * 70)

    print("\nPer-round feature values:")
    header = f"  {'Round':<12}"
    for fn in feature_names:
        header += f"  {fn[:12]:>12}"
    print(header)
    print("  " + "-" * (12 + len(feature_names) * 14))

    for i, rid in enumerate(round_ids):
        row = f"  {rid[:12]:<12}"
        for j in range(len(feature_names)):
            row += f"  {X[i, j]:>12.4f}"
        print(row)

    # Pairwise separability
    print("\nPairwise feature separability (|mean_diff| / pooled_std):")
    n_rounds = len(round_ids)
    for i in range(n_rounds):
        for j in range(i + 1, n_rounds):
            print(f"\n  {round_ids[i][:8]} vs {round_ids[j][:8]}:")
            diffs = X[i] - X[j]
            for k, fn in enumerate(feature_names):
                # Separability: absolute difference (normalized by range)
                overall_std = X[:, k].std()
                if overall_std > 1e-6:
                    sep = abs(diffs[k]) / overall_std
                else:
                    sep = 0.0
                bar = "*" * min(int(sep * 5), 30)
                print(f"    {fn:<25}: diff={diffs[k]:+.4f}  sep={sep:.2f}  {bar}")

    # Identify collapse round(s) and compute discriminant features
    print("\nCollapse discrimination (collapse vs all-survival mean):")
    collapse_mask = X[:, 0] < 0.10  # survival_rate < 10%
    if collapse_mask.any() and (~collapse_mask).any():
        collapse_mean = X[collapse_mask].mean(axis=0)
        survival_mean = X[~collapse_mask].mean(axis=0)
        survival_std = X[~collapse_mask].std(axis=0)

        for k, fn in enumerate(feature_names):
            diff = collapse_mean[k] - survival_mean[k]
            std = max(survival_std[k], 0.001)
            z_score = diff / std
            bar = "*" * min(int(abs(z_score) * 3), 30)
            print(f"  {fn:<25}: collapse={collapse_mean[k]:.4f} "
                  f"survival={survival_mean[k]:.4f} "
                  f"z={z_score:+.2f} {bar}")


# =============================================================================
# Main
# =============================================================================

def main():
    cache = load_cache()
    seeds = extract_seeds(cache)
    n_rounds = len(set(s["round_id"] for s in seeds))
    print(f"Loaded {len(seeds)} seeds from {n_rounds} rounds\n")

    # ── Part A: Feature Analysis ──
    analyze_regime_features(cache)
    print()

    # ── Part B: GMM Regime Discovery ──
    print("=" * 70)
    print("GMM REGIME DISCOVERY")
    print("=" * 70)

    round_ids, X, stats_list, feature_names = extract_all_round_stats(seeds)
    gmm_results, best_k = discover_regimes_gmm(X, round_ids, max_k=4)

    print(f"\n  Selected k={best_k}")
    info = gmm_results[best_k]
    print(f"  Cluster assignments:")
    for i, rid in enumerate(round_ids):
        probs = info["posteriors"][i]
        stats = stats_list[i]
        prob_str = ", ".join(f"C{j}={p:.3f}" for j, p in enumerate(probs))
        print(f"    {rid[:8]}: [{prob_str}] "
              f"survival={stats['survival_rate']:.3f}")

    # ── Part C: Fingerprinting ──
    print(f"\n{'=' * 70}")
    print("REGIME FINGERPRINTING")
    print("=" * 70)

    fingerprinter = RegimeFingerprinter()
    fingerprinter.fit_from_gmm(gmm_results, round_ids, seeds, best_k)

    for cid, fp in fingerprinter.regime_fingerprints.items():
        print(f"\n  Cluster {cid} ({len(fp['round_ids'])} rounds: "
              f"{[r[:8] for r in fp['round_ids']]}):")
        for stat_name, stat_info in fp["observable_stats"].items():
            print(f"    {stat_name:<30}: "
                  f"mean={stat_info['mean']:.4f} "
                  f"std={stat_info['std']:.4f}")

    # ── Part D: Detection Sensitivity ──
    print()
    analyze_detection_sensitivity(cache, max_queries=6, n_runs=30)
    print()

    # ── Part E: Full Cross-Validation ──
    approach_scores = evaluate_all_approaches(
        cache,
        n_detection_queries=3,
        n_replay_runs=30,
        safety_floors=(0.0, 0.05, 0.10, 0.15, 0.20, 0.30),
    )

    # ── Summary ──
    print(f"\n{'=' * 70}")
    print("SUMMARY & RECOMMENDATIONS")
    print("=" * 70)

    round_ids_all = sorted(set(s["round_id"] for s in seeds))

    # Find collapse round
    collapse_round = None
    for rid in round_ids_all:
        rseeds = [s for s in seeds if s["round_id"] == rid]
        stats = extract_round_stats(rseeds)
        if stats["survival_rate"] < 0.10:
            collapse_round = rid

    # Summarize best approaches
    approach_summary = []
    for approach in sorted(approach_scores.keys()):
        round_means = []
        for rid in round_ids_all:
            scores = approach_scores[approach].get(rid, [])
            if scores:
                round_means.append(np.mean(scores))
        if round_means:
            overall = np.mean(round_means)
            worst = min(round_means)
            collapse_score = None
            if collapse_round and collapse_round in approach_scores[approach]:
                collapse_score = np.mean(approach_scores[approach][collapse_round])
            approach_summary.append({
                "name": approach,
                "overall": overall,
                "worst": worst,
                "collapse": collapse_score,
            })

    # Sort by worst-case score (our optimization target)
    approach_summary.sort(key=lambda x: x["worst"], reverse=True)

    print("\nApproaches ranked by WORST-CASE score (our optimization target):")
    print(f"  {'Approach':<25} {'Overall':>8} {'Worst':>8} {'Collapse':>10}")
    print(f"  {'-'*25} {'-'*8} {'-'*8} {'-'*10}")
    for a in approach_summary:
        collapse_str = f"{a['collapse']:.2f}" if a['collapse'] is not None else "N/A"
        print(f"  {a['name']:<25} {a['overall']:>8.2f} {a['worst']:>8.2f} "
              f"{collapse_str:>10}")

    if approach_summary:
        best = approach_summary[0]
        print(f"\n  RECOMMENDATION: Use {best['name']}")
        print(f"  Expected worst-case: {best['worst']:.2f}")
        if best["collapse"] is not None:
            print(f"  Expected collapse score: {best['collapse']:.2f}")
        print(f"  Expected overall: {best['overall']:.2f}")

        # Compare to baseline
        baseline = next((a for a in approach_summary if a["name"] == "1_no_regime"), None)
        if baseline:
            worst_improvement = best["worst"] - baseline["worst"]
            overall_improvement = best["overall"] - baseline["overall"]
            print(f"\n  Improvement over no-regime baseline:")
            print(f"    Worst-case: {worst_improvement:+.2f}")
            print(f"    Overall:    {overall_improvement:+.2f}")
            if best["collapse"] is not None and baseline["collapse"] is not None:
                collapse_improvement = best["collapse"] - baseline["collapse"]
                print(f"    Collapse:   {collapse_improvement:+.2f}")


if __name__ == "__main__":
    main()
