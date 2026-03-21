# tests/test_core_scoring.py
import numpy as np
from core.scoring import entropy, kl_divergence, weighted_kl_score


def test_entropy_uniform():
    p = np.array([0.25, 0.25, 0.25, 0.25])
    assert abs(entropy(p) - np.log(4)) < 1e-6


def test_entropy_deterministic():
    p = np.array([1.0, 0.0, 0.0, 0.0])
    assert entropy(p) < 1e-6


def test_kl_divergence_identical():
    p = np.array([0.5, 0.3, 0.2])
    assert kl_divergence(p, p) < 1e-6


def test_kl_divergence_different():
    p = np.array([0.9, 0.05, 0.05])
    q = np.array([0.33, 0.33, 0.34])
    assert kl_divergence(p, q) > 0


def test_weighted_kl_score_perfect():
    gt = np.random.dirichlet([1]*6, size=(40, 40))
    score = weighted_kl_score(gt, gt)
    assert score > 99.0


def test_weighted_kl_score_range():
    gt = np.random.dirichlet([1]*6, size=(40, 40))
    pred = np.ones((40, 40, 6)) / 6
    score = weighted_kl_score(gt, pred)
    assert 0 <= score <= 100
