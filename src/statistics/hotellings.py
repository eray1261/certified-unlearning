"""
Hotelling's T² Test

Implements Hotelling's T² as a diagnostic test for mean shifts between
two multivariate samples. This test is used to aid interpretation but
is NOT sufficient for certification, as equality of means does not imply
equality of distributions.

Used as: "A mean-shift diagnostic to aid interpretation, reported alongside
but not used for certification."

References:
    Hotelling, H. (1931). The Generalization of Student's Ratio.
    Annals of Mathematical Statistics, 2(3), 360-378.
"""

import numpy as np

# Lazy import for portability
try:
    from scipy import stats
    SCIPY_AVAILABLE = True
except ImportError:
    stats = None
    SCIPY_AVAILABLE = False


def hotellings_t2(
    X: np.ndarray,
    Y: np.ndarray,
    regularization: float = 1e-6,
    alpha: float = 0.05,
) -> dict:
    """
    Compute Hotelling's T² test for difference in means.

    Tests the null hypothesis:
        H0: mean(X) = mean(Y)

    Parameters
    ----------
    X : np.ndarray, shape (n, d)
        Samples from first distribution
    Y : np.ndarray, shape (m, d)
        Samples from second distribution
    regularization : float
        Ridge regularization added to covariance (default: 1e-6)
    alpha : float
        Significance level (default: 0.05)

    Returns
    -------
    result : dict
        Dictionary containing:
        - 'test': Test identifier
        - 'statistic': Hotelling's T² statistic
        - 'f_statistic': F-statistic
        - 'p_value': Parametric p-value
        - 'reject': Whether H0 is rejected at alpha (None if invalid)
        - 'valid': Whether test assumptions are met
        - 'near_singular': Advisory numerical instability flag
        - 'mean_shift_norm': ||mean(X) − mean(Y)||
        - 'regularization': Regularization parameter used
        - 'regularization_ratio': Fraction of covariance trace from regularization
        - 'df1', 'df2': Degrees of freedom
        - 'alpha': Significance level
    """
    n, d = X.shape
    m = Y.shape[0]

    # Validity condition
    valid = d < (n + m - 1)

    # Advisory numerical instability flag
    near_singular = d > 0.8 * (n + m - 1)

    if not valid:
        return {
            'test': 'hotelling_t2',
            'statistic': np.nan,
            'f_statistic': np.nan,
            'p_value': np.nan,
            'reject': None,
            'valid': False,
            'near_singular': near_singular,
            'mean_shift_norm': np.nan,
            'regularization': regularization,
            'regularization_ratio': np.nan,
            'alpha': alpha,
            'reason': f"Invalid: d={d} >= n+m-1={n+m-1}",
        }

    if not SCIPY_AVAILABLE:
        return {
            'test': 'hotelling_t2',
            'statistic': np.nan,
            'f_statistic': np.nan,
            'p_value': np.nan,
            'reject': None,
            'valid': False,
            'near_singular': near_singular,
            'mean_shift_norm': np.nan,
            'regularization': regularization,
            'regularization_ratio': np.nan,
            'alpha': alpha,
            'reason': "scipy not available",
        }

    # Means and effect size
    mean_X = np.mean(X, axis=0)
    mean_Y = np.mean(Y, axis=0)
    mean_diff = mean_X - mean_Y
    mean_shift_norm = np.linalg.norm(mean_diff)

    # Pooled covariance
    Xc = X - mean_X
    Yc = Y - mean_Y
    cov_pooled = (Xc.T @ Xc + Yc.T @ Yc) / (n + m - 2)

    # Regularization diagnostics
    cov_trace = np.trace(cov_pooled)
    cov_pooled += np.eye(d) * regularization
    regularization_ratio = (regularization * d) / max(cov_trace, 1e-12)

    try:
        cov_inv = np.linalg.inv(cov_pooled)
        t2_statistic = (n * m) / (n + m) * mean_diff @ cov_inv @ mean_diff
    except np.linalg.LinAlgError:
        return {
            'test': 'hotelling_t2',
            'statistic': np.nan,
            'f_statistic': np.nan,
            'p_value': np.nan,
            'reject': None,
            'valid': False,
            'near_singular': near_singular,
            'mean_shift_norm': mean_shift_norm,
            'regularization': regularization,
            'regularization_ratio': regularization_ratio,
            'alpha': alpha,
            'reason': "Singular covariance matrix",
        }

    # Convert to F-statistic
    f_statistic = ((n + m - d - 1) / ((n + m - 2) * d)) * t2_statistic
    df1 = d
    df2 = n + m - d - 1

    if df2 <= 0:
        return {
            'test': 'hotelling_t2',
            'statistic': t2_statistic,
            'f_statistic': f_statistic,
            'p_value': np.nan,
            'reject': None,
            'valid': False,
            'near_singular': near_singular,
            'mean_shift_norm': mean_shift_norm,
            'regularization': regularization,
            'regularization_ratio': regularization_ratio,
            'alpha': alpha,
            'reason': f"Invalid df2={df2}",
        }

    p_value = 1.0 - stats.f.cdf(f_statistic, df1, df2)

    return {
        'test': 'hotelling_t2',
        'statistic': t2_statistic,
        'f_statistic': f_statistic,
        'p_value': p_value,
        'reject': p_value < alpha,
        'valid': True,
        'near_singular': near_singular,
        'mean_shift_norm': mean_shift_norm,
        'regularization': regularization,
        'regularization_ratio': regularization_ratio,
        'df1': df1,
        'df2': df2,
        'alpha': alpha,
    }
