import numpy as np
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


def _make_replay(settlements, n_frames=51):
    """Create a minimal replay dict with settlement trajectories."""
    frames = []
    for t in range(n_frames):
        frame_settlements = []
        for s in settlements:
            alive = s.get("alive_at", lambda t: True)(t)
            frame_settlements.append({
                "x": s["x"], "y": s["y"], "owner_id": 0,
                "population": 100 if alive else 0,
                "food": 50 if alive else 0,
                "wealth": s.get("wealth_fn", lambda t: -0.3 * t)(t),
                "defense": 10 if alive else 0,
                "alive": alive,
                "has_port": s.get("has_port", False),
            })
        grid = [[10] * 5 for _ in range(5)]  # 5x5 ocean
        for s in frame_settlements:
            grid[s["y"]][s["x"]] = 1
        frames.append({"grid": grid, "settlements": frame_settlements})
    return {"frames": frames, "sim_seed": "test", "round_id": "test", "seed_index": 0}


def _setup_replay_dir(tmp_dir, round_id, replays):
    """Write replay files to disk."""
    for seed_idx in range(len(replays)):
        seed_dir = os.path.join(tmp_dir, round_id, f"seed_{seed_idx}")
        os.makedirs(seed_dir, exist_ok=True)
        for i, replay in enumerate(replays[seed_idx]):
            with open(os.path.join(seed_dir, f"replay_{i}.json"), "w") as f:
                json.dump(replay, f)


def test_extractor_computes_survival_rate():
    from components.parameter_extractor import ParameterExtractor

    settlements = [
        {"x": 1, "y": 1, "has_port": False, "alive_at": lambda t: True},
        {"x": 2, "y": 2, "has_port": False, "alive_at": lambda t: t < 25},
    ]
    replay = _make_replay(settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "round_a", [[replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit()

        surv, wealth = ext.get_regime_vector("round_a")
        assert 0.4 <= surv <= 0.6, f"Expected ~0.5 survival, got {surv}"


def test_extractor_computes_wealth_port():
    from components.parameter_extractor import ParameterExtractor

    settlements = [
        {"x": 1, "y": 1, "has_port": True,
         "wealth_fn": lambda t: 100 - 2 * t,
         "alive_at": lambda t: True},
    ]
    replay = _make_replay(settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "round_b", [[replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit()

        _, wealth = ext.get_regime_vector("round_b")
        assert -2.5 <= wealth <= -1.5, f"Expected ~-2.0 wealth rate, got {wealth}"


def test_extractor_default_wealth_for_no_ports():
    from components.parameter_extractor import ParameterExtractor

    settlements = [
        {"x": 1, "y": 1, "has_port": False, "alive_at": lambda t: True},
    ]
    replay = _make_replay(settlements)

    port_settlements = [
        {"x": 1, "y": 1, "has_port": True,
         "wealth_fn": lambda t: 100 - t,
         "alive_at": lambda t: True},
    ]
    port_replay = _make_replay(port_settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "no_ports", [[replay]])
        _setup_replay_dir(tmp, "has_ports", [[port_replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit()

        _, wealth = ext.get_regime_vector("no_ports")
        assert wealth == ext.default_wealth_port()


def test_extractor_excludes_rounds():
    from components.parameter_extractor import ParameterExtractor

    settlements = [{"x": 1, "y": 1, "has_port": False, "alive_at": lambda t: True}]
    replay = _make_replay(settlements)

    with tempfile.TemporaryDirectory() as tmp:
        _setup_replay_dir(tmp, "round_a", [[replay]])
        _setup_replay_dir(tmp, "round_b", [[replay]])
        ext = ParameterExtractor(replay_dir=tmp)
        ext.fit(exclude_rounds=["round_a"])

        assert "round_b" in ext.get_all_vectors()
        assert "round_a" not in ext.get_all_vectors()


def test_from_json():
    from components.parameter_extractor import ParameterExtractor

    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump({
            "round_a": {"survival_rate": 0.4, "wealth_port": -0.25},
            "round_b": {"survival_rate": 0.1, "wealth_port": -0.35},
        }, f)
        path = f.name

    try:
        ext = ParameterExtractor.from_json(path)
        assert ext.get_regime_vector("round_a") == (0.4, -0.25)
        assert ext.get_regime_vector("round_b") == (0.1, -0.35)
        assert abs(ext.default_wealth_port() - (-0.30)) < 0.01
    finally:
        os.unlink(path)
