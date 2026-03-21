import pytest
from strategies.caching_query_proxy import CachingQueryProxy


def _make_counter_fn():
    """Mock query_fn that counts calls."""
    calls = []
    def fn(round_id, seed_index, vx, vy, vw, vh):
        calls.append((round_id, seed_index, vx, vy, vw, vh))
        return {"grid": [[0] * vw for _ in range(vh)]}
    return fn, calls


def test_proxy_passes_through_to_real_fn():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    result = proxy("r1", 0, 5, 5, 15, 15)
    assert result == {"grid": [[0] * 15 for _ in range(15)]}
    assert len(calls) == 1


def test_proxy_caches_duplicate_queries():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    r1 = proxy("r1", 0, 5, 5, 15, 15)
    r2 = proxy("r1", 0, 5, 5, 15, 15)
    assert r1 == r2
    assert len(calls) == 1  # only one real call


def test_proxy_distinguishes_different_queries():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    proxy("r1", 0, 0, 0, 15, 15)
    proxy("r1", 0, 10, 10, 15, 15)
    assert len(calls) == 2


def test_proxy_returns_none_when_budget_exhausted():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=2)
    proxy("r1", 0, 0, 0, 15, 15)
    proxy("r1", 1, 0, 0, 15, 15)
    result = proxy("r1", 2, 0, 0, 15, 15)
    assert result is None
    assert len(calls) == 2


def test_proxy_cached_queries_dont_consume_budget():
    real_fn, calls = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=1)
    proxy("r1", 0, 0, 0, 15, 15)  # uses budget
    proxy("r1", 0, 0, 0, 15, 15)  # cached, no budget
    assert proxy.used == 1


def test_proxy_tracks_used_count():
    real_fn, _ = _make_counter_fn()
    proxy = CachingQueryProxy(real_fn, budget=10)
    assert proxy.used == 0
    proxy("r1", 0, 0, 0, 15, 15)
    assert proxy.used == 1
    proxy("r1", 0, 0, 0, 15, 15)  # cached
    assert proxy.used == 1
    proxy("r1", 1, 0, 0, 15, 15)
    assert proxy.used == 2
