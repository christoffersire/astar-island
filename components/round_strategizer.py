"""Pre-round strategy analysis: map-matching, confidence scoring, regime prediction.

Given a new round's initial grid, this module:
1. Finds the most similar historical rounds by map features
2. Reports expected V10 score range on those similar rounds
3. Estimates regime from preprocessed settlement parameters
4. Recommends detection query budget based on map novelty
5. Suggests strategy configuration (bandwidth, cross_seed_weight, etc.)

Usage:
    from components.round_strategizer import RoundStrategizer
    rs = RoundStrategizer()
    analysis = rs.analyze(initial_grid)
    print(analysis.summary())
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from collections import defaultdict

import numpy as np

from core.types import H, W, NUM_CLASSES, OCEAN, MOUNTAIN, SETTLEMENT, PORT, FOREST
from core.grid import analyze_map
from components.feature_lookup import load_cache, extract_seeds
from components.regime_detection import classify_round_regime
from evaluation.backtest import (
    compute_round_map_features,
    map_similarity,
    backtest_strategy,
    make_realistic_query_fn,
)
from core.scoring import weighted_kl_score


@dataclass
class SimilarRound:
    """A historical round similar to the current one."""
    round_id: str
    distance: float
    regime: str
    survival_rate: float
    n_settlements: int
    n_ports: int
    backtest_score: float | None = None


@dataclass
class RoundAnalysis:
    """Complete pre-round analysis result."""
    # Map features
    n_settlements: int
    n_ports: int
    n_forests: int
    coastal_settlements: int
    all_isolated: bool

    # Similar rounds
    similar_rounds: list[SimilarRound]

    # Regime prediction
    predicted_regime: str
    predicted_survival: float
    regime_confidence: float

    # Strategy recommendation
    recommended_detection_queries: int
    recommended_bandwidth: float
    recommended_cross_seed_weight: float
    expected_score_range: tuple[float, float]
    expected_score_mean: float

    # Flags
    is_novel_map: bool  # no close historical matches
    warnings: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"=== PRE-ROUND ANALYSIS ===",
            f"Map: {self.n_settlements} settlements, {self.n_ports} ports, "
            f"{self.n_forests} forests, {self.coastal_settlements} coastal",
            f"Structure: {'isolated' if self.all_isolated else 'clustered'}",
            f"",
            f"Predicted regime: {self.predicted_regime} "
            f"(survival={self.predicted_survival:.2f}, confidence={self.regime_confidence:.2f})",
            f"",
            f"Most similar historical rounds:",
        ]
        for sr in self.similar_rounds[:5]:
            score_str = f" → V10 scored {sr.backtest_score:.1f}" if sr.backtest_score else ""
            lines.append(
                f"  {sr.round_id[:8]}: dist={sr.distance:.1f}, {sr.regime} "
                f"(surv={sr.survival_rate:.2f}), "
                f"{sr.n_settlements} settl, {sr.n_ports} ports{score_str}"
            )

        lines.extend([
            f"",
            f"Expected V10 score: {self.expected_score_mean:.1f} "
            f"(range {self.expected_score_range[0]:.1f}–{self.expected_score_range[1]:.1f})",
            f"",
            f"Strategy recommendation:",
            f"  Detection queries: {self.recommended_detection_queries}",
            f"  Bandwidth: {self.recommended_bandwidth}",
            f"  Cross-seed weight: {self.recommended_cross_seed_weight}",
        ])

        if self.is_novel_map:
            lines.append(f"  ⚠ NOVEL MAP — no close historical matches, increase detection budget")

        for w in self.warnings:
            lines.append(f"  ⚠ {w}")

        return "\n".join(lines)


class RoundStrategizer:
    """Analyze a new round and recommend strategy configuration."""

    def __init__(
        self,
        cache_path: str = "data/ground_truth/cache.json",
        preprocessed_dir: str = "data/preprocessed",
        v10_backtest_scores: dict[str, float] | None = None,
    ):
        self.cache_path = cache_path
        self.preprocessed_dir = preprocessed_dir

        # Load historical data
        if os.path.exists(cache_path):
            cache = load_cache(cache_path)
            self.seeds = extract_seeds(cache)
        else:
            self.seeds = []

        # Group by round
        self.rounds: dict[str, list] = defaultdict(list)
        for s in self.seeds:
            self.rounds[s["round_id"]].append(s)

        # Compute features for all historical rounds
        self.round_features: dict[str, dict] = {}
        self.round_regimes: dict[str, tuple[str, float]] = {}
        for rid, rseeds in self.rounds.items():
            self.round_features[rid] = compute_round_map_features(rseeds)
            regime, surv = classify_round_regime(rseeds)
            self.round_regimes[rid] = (regime, surv)

        # V10 backtest scores per round (from previous runs)
        self.v10_scores = v10_backtest_scores or {}

    def load_v10_scores_from_file(self, path: str):
        """Load V10 backtest scores from a JSON results file."""
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            # Handle different result formats
            if isinstance(data, dict) and "per_round" in data:
                self.v10_scores = data["per_round"]
            elif isinstance(data, list):
                for entry in data:
                    if entry.get("name") == "V10" and "per_round" in entry:
                        self.v10_scores = entry["per_round"]
                        break

    def analyze(self, initial_grid, n_seeds: int = 5) -> RoundAnalysis:
        """Analyze a round's initial grid and produce strategy recommendations."""
        grid = np.asarray(initial_grid)
        map_analysis = analyze_map(grid)

        target_features = {
            "n_settlements": map_analysis.n_settlements,
            "n_ports": map_analysis.n_ports,
            "n_coastal": map_analysis.coastal_settlements,
            "all_isolated": map_analysis.all_isolated,
        }

        # Find similar rounds
        similar = []
        for rid, features in self.round_features.items():
            dist = map_similarity(target_features, features)
            regime, surv = self.round_regimes[rid]
            score = self.v10_scores.get(rid)
            similar.append(SimilarRound(
                round_id=rid,
                distance=dist,
                regime=regime,
                survival_rate=surv,
                n_settlements=features["n_settlements"],
                n_ports=features["n_ports"],
                backtest_score=score,
            ))
        similar.sort(key=lambda s: s.distance)

        # Determine if map is novel
        is_novel = len(similar) == 0 or similar[0].distance > 15.0

        # Predict regime from similar rounds (weighted by distance)
        if similar:
            top_5 = similar[:5]
            weights = [1.0 / (1.0 + s.distance) for s in top_5]
            total_w = sum(weights)
            pred_surv = sum(w * s.survival_rate for w, s in zip(weights, top_5)) / total_w
            n_collapse = sum(1 for s in top_5 if s.regime == "collapse")
            pred_regime = "collapse" if n_collapse >= 3 else "survival"

            # Confidence based on consistency of similar rounds
            surv_std = np.std([s.survival_rate for s in top_5])
            regime_confidence = max(0.3, 1.0 - surv_std * 2 - similar[0].distance / 20.0)
        else:
            pred_surv = 0.4
            pred_regime = "survival"
            regime_confidence = 0.2

        # Match V10 scores using prefix matching (short IDs)
        for s in similar:
            if s.backtest_score is None:
                for key, score in self.v10_scores.items():
                    if s.round_id.startswith(key) or key.startswith(s.round_id[:8]):
                        s.backtest_score = score
                        break

        # Expected score range from similar rounds with V10 scores
        scored_similar = [s for s in similar[:7] if s.backtest_score is not None]
        if scored_similar:
            scores = [s.backtest_score for s in scored_similar]
            expected_mean = float(np.mean(scores))
            expected_range = (float(min(scores)), float(max(scores)))
        else:
            expected_mean = 84.0  # V10 overall mean
            expected_range = (55.0, 94.0)

        # Strategy recommendations
        warnings = []

        # Detection queries: more when uncertain
        if is_novel:
            n_detection = 10
            warnings.append("Novel map — no close historical matches")
        elif regime_confidence < 0.5:
            n_detection = 8
            warnings.append("Low regime confidence — using extra detection queries")
        elif map_analysis.n_ports == 0:
            n_detection = 4  # zero ports = almost certainly survival
        elif map_analysis.n_ports >= 3:
            n_detection = 8
            warnings.append("High port count — possible collapse round")
        else:
            n_detection = 5

        # Bandwidth: default is fine for most cases
        bandwidth = 0.10
        if is_novel:
            bandwidth = 0.15  # wider kernel when uncertain
            warnings.append("Using wider bandwidth due to novel map")

        # Cross-seed weight: lower for novel maps (less trust in pooling)
        csw = 0.25
        if is_novel:
            csw = 0.15

        return RoundAnalysis(
            n_settlements=map_analysis.n_settlements,
            n_ports=map_analysis.n_ports,
            n_forests=map_analysis.n_forests,
            coastal_settlements=map_analysis.coastal_settlements,
            all_isolated=map_analysis.all_isolated,
            similar_rounds=similar,
            predicted_regime=pred_regime,
            predicted_survival=pred_surv,
            regime_confidence=regime_confidence,
            recommended_detection_queries=n_detection,
            recommended_bandwidth=bandwidth,
            recommended_cross_seed_weight=csw,
            expected_score_range=expected_range,
            expected_score_mean=expected_mean,
            is_novel_map=is_novel,
            warnings=warnings,
        )

    def quick_backtest_similar(
        self,
        initial_grid,
        strategy_cls=None,
        n_similar: int = 5,
        n_realizations: int = 3,
    ) -> dict[str, float]:
        """Run V10 backtest only on rounds similar to this map.

        Much faster than full LOO — only tests against the most relevant rounds.
        Returns {round_id: score}.
        """
        if strategy_cls is None:
            from strategies.v10_validated import V10Strategy
            strategy_cls = V10Strategy

        grid = np.asarray(initial_grid)
        map_analysis = analyze_map(grid)
        target_features = {
            "n_settlements": map_analysis.n_settlements,
            "n_ports": map_analysis.n_ports,
        }

        # Find similar rounds
        scored = []
        for rid, features in self.round_features.items():
            dist = map_similarity(target_features, features)
            scored.append((rid, dist))
        scored.sort(key=lambda x: x[1])
        similar_ids = [rid for rid, _ in scored[:n_similar]]

        all_round_ids = sorted(self.rounds.keys())
        results = {}

        for held_out_id in similar_ids:
            train_ids = [rid for rid in all_round_ids if rid != held_out_id]
            test_seeds = self.rounds[held_out_id]

            run_scores = []
            for run in range(n_realizations):
                strategy = strategy_cls(
                    cache_path=self.cache_path,
                    train_round_ids=train_ids,
                )

                initial_states = [{"grid": s["initial_grid"]} for s in test_seeds]
                ground_truths = [s["ground_truth"] for s in test_seeds]
                initial_grids = [s["initial_grid"] for s in test_seeds]
                mock_fn = make_realistic_query_fn(
                    ground_truths, initial_grids, seed=run * 1000 + 42
                )

                result = strategy.predict(held_out_id, initial_states, mock_fn, 50)
                seed_scores = [
                    weighted_kl_score(gt, pred)
                    for gt, pred in zip(ground_truths, result.predictions)
                ]
                run_scores.append(float(np.mean(seed_scores)))

            results[held_out_id] = float(np.mean(run_scores))

        return results
