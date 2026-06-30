"""
Maximum Mean Discrepancy (MMD) Two-Sample Test

Implements the unbiased MMD estimator for testing distributional equality
between two sets of samples. Used as the primary statistical test for
certifying representation-level unlearning.

References:
    Gretton et al. (2012). A Kernel Two-Sample Test. 
    Journal of Machine Learning Research, 13(25):723-773.
    
    Gretton et al. (2007). A Kernel Method for the Two-Sample-Problem.
    Advances in Neural Information Processing Systems 19.
"""

import numpy as np
from typing import Tuple, Optional, Callable


def rbf_kernel(X: np.ndarray, Y: np.ndarray, bandwidth: float) -> np.ndarray:
    """
    Compute RBF (Gaussian) kernel matrix between X and Y.
    
    K(x, y) = exp(-||x - y||^2 / (2 * bandwidth^2))
    
    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        First set of samples
    Y : np.ndarray, shape (m, d)
        Second set of samples
    bandwidth : float
        Kernel bandwidth parameter (sigma)
        
    Returns
    -------
    K : np.ndarray, shape (n, m)
        Kernel matrix K[i,j] = k(X[i], Y[j])
    """
    # Compute squared Euclidean distances
    X_norm = np.sum(X ** 2, axis=1, keepdims=True)  # (n, 1)
    Y_norm = np.sum(Y ** 2, axis=1, keepdims=True)  # (m, 1)
    
    # ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x, y>
    sq_dists = X_norm + Y_norm.T - 2 * X @ Y.T  # (n, m)
    
    # Avoid numerical issues with negative values due to floating point
    sq_dists = np.maximum(sq_dists, 0)
    
    # RBF kernel
    K = np.exp(-sq_dists / (2 * bandwidth ** 2))
    
    return K


def median_heuristic(X: np.ndarray, Y: np.ndarray, seed: int = 42) -> float:
    """
    Compute median heuristic for bandwidth selection.
    
    bandwidth = median(pairwise_distances) / sqrt(2)
    
    This is a standard heuristic that works well in practice without
    requiring cross-validation or manual tuning.
    
    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        First set of samples
    Y : np.ndarray, shape (m, d)
        Second set of samples
    seed : int
        Random seed for deterministic subsampling (default: 42)
        
    Returns
    -------
    bandwidth : float
        Recommended bandwidth parameter
    """
    # Sample subset of pairwise distances for efficiency
    rng = np.random.RandomState(seed)
    n, m = X.shape[0], Y.shape[0]
    max_samples = 1000
    
    if n > max_samples:
        idx_x = rng.choice(n, max_samples, replace=False)
        X_sub = X[idx_x]
    else:
        X_sub = X
    
    if m > max_samples:
        idx_y = rng.choice(m, max_samples, replace=False)
        Y_sub = Y[idx_y]
    else:
        Y_sub = Y
    
    # Compute pairwise distances (vectorized)
    Z = np.vstack([X_sub, Y_sub])
    n_samples = len(Z)
    
    # Vectorized distance computation
    sq = np.sum(Z ** 2, axis=1)
    sq_dists = sq[:, None] + sq[None, :] - 2 * Z @ Z.T
    
    # Extract upper triangle (avoid duplicates and diagonal)
    dists = np.sqrt(np.maximum(sq_dists[np.triu_indices(n_samples, k=1)], 0))
    
    # Median heuristic
    median_dist = np.median(dists)
    bandwidth = median_dist / np.sqrt(2)
    
    # Guard against degenerate bandwidths
    if bandwidth < 1e-8:
        raise ValueError(f"Bandwidth too small ({bandwidth:.2e}); check input scale")
    
    return bandwidth


def mmd_unbiased(X: np.ndarray, Y: np.ndarray, bandwidth: Optional[float] = None, seed: int = 42) -> float:
    """
    Compute unbiased MMD^2 estimator.
    
    Uses the unbiased U-statistic estimator from Gretton et al. (2012).
    This removes the diagonal terms to avoid bias.
    
    Note: Explicit kernel centering not required for MMD U-statistic.
    
    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Samples from first distribution
    Y : np.ndarray, shape (m, d)
        Samples from second distribution
    bandwidth : float, optional
        RBF kernel bandwidth. If None, uses median heuristic.
    seed : int
        Random seed for bandwidth selection (default: 42)
        
    Returns
    -------
    mmd2 : float
        Unbiased MMD^2 statistic
    """
    n, m = X.shape[0], Y.shape[0]
    
    # Auto-select bandwidth if not provided
    if bandwidth is None:
        bandwidth = median_heuristic(X, Y, seed=seed)
    
    # Compute kernel matrices
    Kxx = rbf_kernel(X, X, bandwidth)
    Kyy = rbf_kernel(Y, Y, bandwidth)
    Kxy = rbf_kernel(X, Y, bandwidth)
    
    # Unbiased estimator: remove diagonal terms
    # E[k(X, X')] where X ≠ X'
    term_xx = (np.sum(Kxx) - np.trace(Kxx)) / (n * (n - 1))
    
    # E[k(Y, Y')] where Y ≠ Y'
    term_yy = (np.sum(Kyy) - np.trace(Kyy)) / (m * (m - 1))
    
    # E[k(X, Y)]
    term_xy = np.sum(Kxy) / (n * m)
    
    # MMD^2 = E[k(X,X')] + E[k(Y,Y')] - 2*E[k(X,Y)]
    mmd2 = term_xx + term_yy - 2 * term_xy
    
    return mmd2


def mmd_permutation_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_permutations: int = 1000,
    bandwidth: Optional[float] = None,
    seed: int = 42
) -> Tuple[float, float]:
    """
    Two-sample test via MMD with permutation-based p-value.
    
    Tests the null hypothesis:
        H0: X and Y are drawn from the same distribution
        
    against the alternative:
        H1: X and Y are drawn from different distributions
    
    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Samples from first distribution
    Y : np.ndarray, shape (m, d)
        Samples from second distribution
    n_permutations : int
        Number of permutations for p-value estimation (default: 1000)
    bandwidth : float, optional
        RBF kernel bandwidth. If None, uses median heuristic.
    seed : int
        Random seed for reproducibility (default: 42)
        
    Returns
    -------
    statistic : float
        Observed MMD^2 test statistic
    p_value : float
        Permutation-based p-value
        
    Notes
    -----
    The p-value is computed as:
        p = (1 + #{permuted MMD >= observed MMD}) / (1 + n_permutations)
    
    This is the standard unbiased estimator for permutation p-values.
    """
    rng = np.random.RandomState(seed)
    
    n, m = X.shape[0], Y.shape[0]
    
    # Auto-select bandwidth once for all tests
    if bandwidth is None:
        bandwidth = median_heuristic(X, Y)
    
    # Compute observed statistic
    observed_mmd = mmd_unbiased(X, Y, bandwidth)
    
    # Permutation test
    Z = np.vstack([X, Y])
    null_distribution = []
    
    for _ in range(n_permutations):
        # Randomly permute combined samples
        perm_idx = rng.permutation(n + m)
        Z_perm = Z[perm_idx]
        
        # Split back into two groups
        X_perm = Z_perm[:n]
        Y_perm = Z_perm[n:]
        
        # Compute MMD under null
        mmd_null = mmd_unbiased(X_perm, Y_perm, bandwidth)
        null_distribution.append(mmd_null)
    
    # Compute p-value (unbiased estimator)
    null_distribution = np.array(null_distribution)
    p_value = (1 + np.sum(null_distribution >= observed_mmd)) / (1 + n_permutations)
    
    return observed_mmd, p_value


def mmd_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_permutations: int = 1000,
    bandwidth: Optional[float] = None,
    seed: int = 42
) -> dict:
    """
    Convenience wrapper for MMD two-sample test.
    
    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Samples from first distribution
    Y : np.ndarray, shape (m, d)
        Samples from second distribution
    n_permutations : int
        Number of permutations (default: 1000)
    bandwidth : float, optional
        Kernel bandwidth (default: median heuristic)
    seed : int
        Random seed (default: 42)
        
    Returns
    -------
    result : dict
        Dictionary containing:
        - 'statistic': MMD^2 test statistic
        - 'p_value': Permutation p-value
        - 'bandwidth': Kernel bandwidth used
        - 'n_permutations': Number of permutations
        - 'reject': Whether to reject H0 at alpha=0.05
    """
    if bandwidth is None:
        bandwidth = median_heuristic(X, Y, seed=seed)
    
    statistic, p_value = mmd_permutation_test(X, Y, n_permutations, bandwidth, seed)
    
    return {
        'statistic': statistic,
        'p_value': p_value,
        'bandwidth': bandwidth,
        'n_permutations': n_permutations,
        'reject': p_value < 0.05
    }