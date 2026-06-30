"""
Multiple Testing Correction

Implements Benjamini-Hochberg False Discovery Rate (FDR) control for
multiple hypothesis tests across transformer layers. This is required
for valid layer-wise certification.

References:
    Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery
    rate: a practical and powerful approach to multiple testing.
    Journal of the Royal Statistical Society: Series B, 57(1), 289–300.
"""

import numpy as np
from typing import Tuple, List


def benjamini_hochberg(
    p_values: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Benjamini-Hochberg FDR correction.

    Parameters
    ----------
    p_values : np.ndarray, shape (m,)
        Raw p-values (NaNs allowed; never rejected)
    alpha : float
        Target FDR level

    Returns
    -------
    reject : np.ndarray, shape (m,), dtype=bool
        Rejection decisions
    adjusted_pvals : np.ndarray, shape (m,)
        BH-adjusted p-values
    """
    p_values = np.asarray(p_values)
    m = len(p_values)

    reject = np.zeros(m, dtype=bool)
    adjusted_pvals = np.full(m, np.nan)

    # Handle NaNs explicitly
    valid_mask = np.isfinite(p_values)
    if not np.any(valid_mask):
        return reject, adjusted_pvals

    p_valid = p_values[valid_mask]
    idx_valid = np.where(valid_mask)[0]
    m_valid = len(p_valid)

    # Sort valid p-values
    order = np.argsort(p_valid)
    p_sorted = p_valid[order]

    # BH thresholds
    thresholds = alpha * np.arange(1, m_valid + 1) / m_valid
    passed = p_sorted <= thresholds

    if np.any(passed):
        k_max = np.max(np.where(passed)[0])
        reject_sorted = np.zeros(m_valid, dtype=bool)
        reject_sorted[: k_max + 1] = True
    else:
        reject_sorted = np.zeros(m_valid, dtype=bool)

    # Unsort rejection decisions
    reject_valid = np.zeros(m_valid, dtype=bool)
    reject_valid[order] = reject_sorted
    reject[idx_valid] = reject_valid

    # BH adjusted p-values
    adj_sorted = np.empty(m_valid)
    adj_sorted[:] = (m_valid / np.arange(1, m_valid + 1)) * p_sorted
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)

    # Unsort adjusted p-values
    adj_valid = np.empty(m_valid)
    adj_valid[order] = adj_sorted
    adjusted_pvals[idx_valid] = adj_valid

    return reject, adjusted_pvals


def bonferroni(
    p_values: np.ndarray,
    alpha: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Apply Bonferroni correction (FWER control).
    """
    p_values = np.asarray(p_values)
    m = len(p_values)

    reject = np.zeros(m, dtype=bool)
    adjusted_pvals = np.full(m, np.nan)

    valid_mask = np.isfinite(p_values)
    if not np.any(valid_mask):
        return reject, adjusted_pvals

    reject[valid_mask] = p_values[valid_mask] <= (alpha / m)
    adjusted_pvals[valid_mask] = np.minimum(m * p_values[valid_mask], 1.0)

    return reject, adjusted_pvals


def summarize_rejections(
    p_values: np.ndarray,
    layer_ids: List,
    alpha: float = 0.05,
    method: str = "BH",
) -> dict:
    """
    Apply multiple testing correction and summarize results.

    Returns a standardized dictionary for logging and certification.
    """
    if method == "BH":
        reject, adjusted_pvals = benjamini_hochberg(p_values, alpha)
    elif method == "bonferroni":
        reject, adjusted_pvals = bonferroni(p_values, alpha)
    else:
        raise ValueError(f"Unknown method: {method}")

    rejected_layers = [
        layer_ids[i] for i in range(len(layer_ids)) if reject[i]
    ]

    return {
        'test': 'multiple_testing',
        'method': method,
        'alpha': alpha,
        'reject': reject,
        'adjusted_pvals': adjusted_pvals,
        'rejected_layers': rejected_layers,
        'n_rejected': int(np.sum(reject)),
        'n_total': len(p_values),
    }
