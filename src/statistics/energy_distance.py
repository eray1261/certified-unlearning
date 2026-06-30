"""
Energy Distance Two-Sample Test

Implements energy distance as a secondary, corroborative test for
distributional equality. Unlike MMD, energy distance does not require
kernel selection, providing a complementary perspective.

Used as: "A kernel-free corroborative distributional test, reported
alongside MMD but not used alone for certification."

References:
    Székely, G. J., & Rizzo, M. L. (2013). Energy statistics: A class of
    statistics based on distances. Journal of Statistical Planning and
    Inference, 143(8), 1249–1272.
"""

import numpy as np
from typing import Tuple


def energy_distance(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Compute unbiased energy distance between two samples.

    Energy distance is defined as:
        E(X, Y) = 2 E||X − Y|| − E||X − X'|| − E||Y − Y'||

    where X, X' ~ P and Y, Y' ~ Q independently.

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Samples from first distribution
    Y : np.ndarray, shape (m, d)
        Samples from second distribution

    Returns
    -------
    distance : float
        Energy distance statistic (non-negative)
    """
    n, m = X.shape[0], Y.shape[0]

    # Safety guard (prevents accidental OOM / quadratic blowups)
    if n * m > 2_000_000:
        raise ValueError("Energy distance computation too large; subsample inputs.")

    # E||X − Y||
    xy_dists = np.linalg.norm(X[:, None, :] - Y[None, :, :], axis=2)
    term_xy = np.mean(xy_dists)

    # E||X − X'||
    xx_dists = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=2)
    term_xx = (2.0 / (n * (n - 1))) * np.sum(xx_dists[np.triu_indices(n, k=1)])

    # E||Y − Y'||
    yy_dists = np.linalg.norm(Y[:, None, :] - Y[None, :, :], axis=2)
    term_yy = (2.0 / (m * (m - 1))) * np.sum(yy_dists[np.triu_indices(m, k=1)])

    # Energy distance (clamped for numerical safety)
    distance = 2.0 * term_xy - term_xx - term_yy
    return max(distance, 0.0)


def energy_permutation_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_permutations: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Two-sample test via energy distance with permutation-based p-value.

    Tests the null hypothesis:
        H0: X and Y are drawn from the same distribution

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Samples from first distribution
    Y : np.ndarray, shape (m, d)
        Samples from second distribution
    n_permutations : int
        Number of permutations
    seed : int
        Random seed for reproducibility

    Returns
    -------
    statistic : float
        Observed energy distance
    p_value : float
        Permutation-based p-value
    """
    rng = np.random.RandomState(seed)

    n, m = X.shape[0], Y.shape[0]
    observed_distance = energy_distance(X, Y)

    Z = np.vstack([X, Y])
    null_stats = np.empty(n_permutations)

    for i in range(n_permutations):
        perm = rng.permutation(n + m)
        Xp = Z[perm[:n]]
        Yp = Z[perm[n:]]
        null_stats[i] = energy_distance(Xp, Yp)

    # Unbiased permutation p-value
    p_value = (1.0 + np.sum(null_stats >= observed_distance)) / (1.0 + n_permutations)

    return observed_distance, p_value


def energy_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_permutations: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict:
    """
    Convenience wrapper for energy distance two-sample test.

    Returns a standardized result dictionary compatible with
    MMD and Hotelling diagnostics.
    """
    statistic, p_value = energy_permutation_test(X, Y, n_permutations, seed)

    return {
        'test': 'energy_distance',
        'statistic': statistic,
        'p_value': p_value,
        'n_permutations': n_permutations,
        'reject': p_value < alpha,
        'alpha': alpha,
    }
