"""Extract hidden simulator parameters from replay settlement trajectories.

Uses replay data (51-frame simulations with settlement stats) to measure
per-round hidden parameters: survival_rate and wealth_port.

These form the 2D regime vector for kernel-weighted feature lookup in V10.
Validated by Workstream A: 3 independent hidden dimensions exist (PC1=48.9%,
PC2=18.3%), wealth_port is nearly uncorrelated with survival rate (r=-0.076).
"""
from __future__ import annotations

import json
import logging
import os

import numpy as np

logger = logging.getLogger(__name__)


def _extract_settlement_trajectories(replay: dict) -> list[dict]:
    """Extract per-settlement time series from replay frames.

    Inlined from fetch_replays.py to avoid import path issues.
    """
    frames = replay["frames"]
    initial_settlements = frames[0]["settlements"]

    trajectories = []
    for s in initial_settlements:
        traj = {
            "x": s["x"], "y": s["y"], "owner_id": s.get("owner_id", 0),
            "population": [], "food": [], "wealth": [],
            "defense": [], "alive": [], "has_port": [],
        }
        trajectories.append(traj)

    for frame in frames:
        frame_settl = {(s["x"], s["y"]): s for s in frame["settlements"]}
        for traj in trajectories:
            key = (traj["x"], traj["y"])
            if key in frame_settl:
                s = frame_settl[key]
                traj["population"].append(s["population"])
                traj["food"].append(s["food"])
                traj["wealth"].append(s["wealth"])
                traj["defense"].append(s["defense"])
                traj["alive"].append(s["alive"])
                traj["has_port"].append(s["has_port"])
            else:
                traj["population"].append(0)
                traj["food"].append(0)
                traj["wealth"].append(0)
                traj["defense"].append(0)
                traj["alive"].append(False)
                traj["has_port"].append(False)

    return trajectories


class ParameterExtractor:
    """Extract hidden simulator parameters from replay data.

    For each round, loads replay settlement trajectories and computes:
    - survival_rate: fraction of initial settlements alive at frame 50
    - wealth_port: mean per-year wealth change at port settlements
    """

    def __init__(self, replay_dir: str = "data/replays"):
        self.replay_dir = replay_dir
        self.round_params: dict[str, tuple[float, float]] = {}
        self._default_wealth: float | None = None

    def fit(self, exclude_rounds: list[str] | None = None, max_replays_per_seed: int = 20) -> None:
        """Extract parameters from all available replay rounds."""
        exclude = set(exclude_rounds or [])
        self.round_params = {}

        if not os.path.isdir(self.replay_dir):
            logger.warning("Replay dir %s not found", self.replay_dir)
            return

        for round_id in sorted(os.listdir(self.replay_dir)):
            round_dir = os.path.join(self.replay_dir, round_id)
            if not os.path.isdir(round_dir) or round_id in exclude:
                continue

            surv_rates = []
            wealth_ports = []

            for seed_name in sorted(os.listdir(round_dir)):
                seed_dir = os.path.join(round_dir, seed_name)
                if not os.path.isdir(seed_dir):
                    continue

                replay_files = sorted(
                    f for f in os.listdir(seed_dir) if f.endswith(".json")
                )[:max_replays_per_seed]

                for fname in replay_files:
                    try:
                        with open(os.path.join(seed_dir, fname)) as f:
                            replay = json.load(f)
                    except (json.JSONDecodeError, OSError):
                        continue

                    if not replay.get("frames") or len(replay["frames"]) < 2:
                        continue

                    trajectories = _extract_settlement_trajectories(replay)
                    if not trajectories:
                        continue

                    # Survival rate: fraction alive at last frame
                    n_alive = sum(1 for t in trajectories if t["alive"][-1])
                    surv_rates.append(n_alive / len(trajectories))

                    # Wealth at port settlements
                    for t in trajectories:
                        if t["has_port"] and len(t["has_port"]) > 0 and t["has_port"][0]:
                            w0 = t["wealth"][0]
                            w_final = t["wealth"][-1]
                            n_years = len(t["wealth"]) - 1
                            if n_years > 0:
                                wealth_ports.append((w_final - w0) / n_years)

            if surv_rates:
                mean_surv = float(np.mean(surv_rates))
                mean_wealth = float(np.mean(wealth_ports)) if wealth_ports else None
                self.round_params[round_id] = (mean_surv, mean_wealth)

        # Compute default wealth_port (mean across rounds that have port data)
        wealth_values = [w for _, w in self.round_params.values() if w is not None]
        self._default_wealth = float(np.mean(wealth_values)) if wealth_values else -0.27

        # Fill in missing wealth_port with default
        for rid, (surv, wealth) in list(self.round_params.items()):
            if wealth is None:
                self.round_params[rid] = (surv, self._default_wealth)

    def fit_from_preprocessed(self, preprocessed_dir: str = "data/preprocessed",
                              exclude_rounds: list[str] | None = None) -> bool:
        """Fit from preprocessed parameters.json files (~instant vs minutes).

        Returns True if successful, False if no preprocessed data found.
        """
        exclude = set(exclude_rounds or [])

        if not os.path.isdir(preprocessed_dir):
            return False

        found = False
        for round_id in sorted(os.listdir(preprocessed_dir)):
            if round_id in exclude:
                continue
            params_path = os.path.join(preprocessed_dir, round_id, "parameters.json")
            if not os.path.isfile(params_path):
                continue

            try:
                with open(params_path) as f:
                    data = json.load(f)
                summary = data.get("summary", {})
                surv = summary.get("mean_survival_rate")
                wealth = summary.get("mean_wealth_port")
                if surv is not None:
                    self.round_params[round_id] = (float(surv), float(wealth) if wealth is not None else None)
                    found = True
            except (json.JSONDecodeError, OSError):
                continue

        if found:
            # Compute default wealth_port
            wealth_values = [w for _, w in self.round_params.values() if w is not None]
            self._default_wealth = float(np.mean(wealth_values)) if wealth_values else -0.27
            for rid, (surv, wealth) in list(self.round_params.items()):
                if wealth is None:
                    self.round_params[rid] = (surv, self._default_wealth)

        return found

    @classmethod
    def from_json(cls, path: str = "data/regime_parameters.json") -> "ParameterExtractor":
        """Load pre-computed parameters from JSON (avoids re-reading all replays)."""
        ext = cls()
        with open(path) as f:
            data = json.load(f)
        for rid, params in data.items():
            ext.round_params[rid] = (params["survival_rate"], params["wealth_port"])
        wealth_values = [w for _, w in ext.round_params.values() if w is not None]
        ext._default_wealth = float(np.mean(wealth_values)) if wealth_values else -0.27
        return ext

    def get_regime_vector(self, round_id: str) -> tuple[float, float]:
        """Return (survival_rate, wealth_port) for a round."""
        if round_id not in self.round_params:
            raise KeyError(f"Round {round_id} not found. Available: {list(self.round_params.keys())}")
        return self.round_params[round_id]

    def get_all_vectors(self) -> dict[str, tuple[float, float]]:
        """Return all round parameter vectors."""
        return dict(self.round_params)

    def default_wealth_port(self) -> float:
        """Mean wealth_port across all rounds (fallback for rounds without replays)."""
        return self._default_wealth if self._default_wealth is not None else -0.27
