"""Strategy abstract base class for Astar Island competition."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Callable

from core.types import MapAnalysis, PredictionResult


class Strategy(ABC):
    """Abstract base for prediction strategies.

    Defines the interface that all strategies must implement, including:
    - Evaluating suitability for a map (recommended_for)
    - Declaring resource needs (query_budget)
    - Running full prediction pipelines (predict)

    Supports optional training data via train_round_ids parameter.
    """
    name: str
    description: str

    def __init__(
        self,
        cache_path: str = "data/ground_truth/cache.json",
        replay_dir: str = "data/replays",
        train_round_ids: list[str] | None = None,
    ):
        """Initialize strategy with configurable paths and optional training data.

        Args:
            cache_path: Path to ground truth cache file.
            replay_dir: Directory containing replay data.
            train_round_ids: List of round IDs to use for training. None if strategy
                            doesn't use training data.
        """
        self.cache_path = cache_path
        self.replay_dir = replay_dir
        self.train_round_ids = train_round_ids

    @abstractmethod
    def recommended_for(self, map_analysis: MapAnalysis) -> float:
        """Return confidence score (0-1) that this strategy is best for this map.

        Args:
            map_analysis: Analysis of the round's initial grid.

        Returns:
            Confidence score between 0 and 1. Higher values indicate this strategy
            is well-suited for the map's characteristics.
        """

    @abstractmethod
    def query_budget(self) -> tuple[int, int]:
        """Return (min_queries, max_queries) needed across all seeds.

        Returns:
            Tuple of (minimum queries, maximum queries) this strategy needs
            to function effectively.
        """

    @abstractmethod
    def predict(
        self,
        round_id: str,
        initial_states: list,
        query_fn: Callable,
        budget: int,
    ) -> PredictionResult:
        """Run full prediction pipeline for a round.

        Args:
            round_id: Identifier for this round.
            initial_states: List of initial grid states for each seed.
            query_fn: Function to call to make API queries.
            budget: Total query budget for this prediction.

        Returns:
            PredictionResult containing predictions and metadata.
        """
