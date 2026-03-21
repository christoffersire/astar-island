import os
import pytest
from components.markov_predictor import MarkovPredictor

@pytest.mark.skipif(
    not os.path.exists("data/replays") or len(os.listdir("data/replays")) < 2,
    reason="Need replay data"
)
def test_markov_fit_include_rounds():
    rounds = sorted(os.listdir("data/replays"))[:2]
    predictor = MarkovPredictor()
    predictor.fit(replay_dir="data/replays", include_rounds=rounds, max_replays_per_seed=2)
    assert predictor.fitted

@pytest.mark.skipif(
    not os.path.exists("data/replays") or len(os.listdir("data/replays")) < 2,
    reason="Need replay data"
)
def test_markov_fit_per_regime_include_rounds():
    rounds = sorted(os.listdir("data/replays"))[:2]
    regime_map = {r: "survival" for r in rounds}
    predictor = MarkovPredictor()
    predictor.fit_per_regime(
        replay_dir="data/replays", regime_map=regime_map,
        include_rounds=rounds, max_replays_per_seed=2,
    )
