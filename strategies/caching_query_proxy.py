"""Caching proxy for query_fn that deduplicates API calls across strategies."""


class CachingQueryProxy:
    """Wraps a query_fn, caching results and enforcing a budget.

    Multiple strategies sharing this proxy get cached results for
    identical queries without consuming additional budget.
    """

    def __init__(self, real_query_fn, budget):
        self.real_fn = real_query_fn
        self.cache = {}
        self.budget = budget
        self.used = 0

    def __call__(self, round_id, seed_index, vx, vy, vw, vh):
        key = (round_id, seed_index, vx, vy, vw, vh)
        if key in self.cache:
            return self.cache[key]
        if self.used >= self.budget:
            return None
        result = self.real_fn(round_id, seed_index, vx, vy, vw, vh)
        self.cache[key] = result
        self.used += 1
        return result
