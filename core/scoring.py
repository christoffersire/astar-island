# core/scoring.py
"""Competition scoring metrics for Astar Island.

Score = 100 * exp(-3 * weighted_KL), where KL is weighted by entropy
of the ground truth. Higher is better.
"""
import numpy as np


def entropy(p: np.ndarray) -> np.ndarray:
    """Shannon entropy. Works on single vectors or (H,W,C) arrays."""
    p_safe = np.maximum(p, 1e-10)
    return -np.sum(p_safe * np.log(p_safe), axis=-1)


def kl_divergence(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """KL(p || q) with epsilon floor."""
    p_safe = np.maximum(p, 1e-10)
    q_safe = np.maximum(q, 1e-10)
    return np.sum(p_safe * np.log(p_safe / q_safe), axis=-1)


def weighted_kl_score(ground_truth: np.ndarray, prediction: np.ndarray) -> float:
    """Competition metric: 100 * exp(-3 * weighted_KL).
    Entropy-weighted so high-entropy cells dominate scoring.
    Returns float in [0, 100].
    """
    kl = kl_divergence(ground_truth, prediction)
    ent = entropy(ground_truth)
    mask = ent > 0.01
    if mask.sum() == 0:
        return 100.0
    weighted_kl = np.average(kl[mask], weights=ent[mask])
    return float(max(0, min(100, 100 * np.exp(-3 * weighted_kl))))
