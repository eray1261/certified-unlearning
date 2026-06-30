"""
Tests for MMD two-sample test.

NOTE: These tests validate statistical correctness and numerical stability.
They do not test certification outcomes on real model activations.

Verifies:
1. Kernel computation correctness
2. MMD statistic properties (symmetry, positivity)
3. Type-I error control (null hypothesis)
4. Power (detects known differences)
5. Reproducibility
"""

import numpy as np
from mmd import rbf_kernel, median_heuristic, mmd_unbiased, mmd_permutation_test, mmd_test


def test_kernel_symmetry():
    """RBF kernel should be symmetric."""
    X = np.random.randn(50, 10)
    Y = np.random.randn(50, 10)
    
    K_xy = rbf_kernel(X, Y, bandwidth=1.0)
    K_yx = rbf_kernel(Y, X, bandwidth=1.0)
    
    assert np.allclose(K_xy, K_yx.T), "Kernel not symmetric"
    print("✓ Kernel symmetry test passed")


def test_kernel_diagonal():
    """RBF kernel diagonal (same points) should be all ones."""
    X = np.random.randn(50, 10)
    
    K = rbf_kernel(X, X, bandwidth=1.0)
    
    assert np.allclose(np.diag(K), 1.0), "Kernel diagonal not all ones"
    print("✓ Kernel diagonal test passed")


def test_mmd_zero_same_distribution():
    """
    MMD should be close to zero when comparing a distribution to itself.
    
    Note: Unbiased MMD^2 can be negative at finite samples; we test magnitude.
    """
    np.random.seed(123)
    X = np.random.randn(200, 50)
    
    # Split into two halves
    X1 = X[:100]
    X2 = X[100:]
    
    # MMD between two samples from same distribution should be small
    mmd = mmd_unbiased(X1, X2, bandwidth=1.0, seed=42)
    
    # Should be close to zero (allow for finite sample fluctuation)
    # Expected scale: O(1/sqrt(n)) ~ 0.1 for n=100
    assert abs(mmd) < 0.2, f"MMD on same distribution too large: {mmd}"
    print(f"✓ MMD zero test passed (MMD={mmd:.4f})")


def test_mmd_detects_shift():
    """
    MMD permutation test should reject for clearly different distributions.
    
    Note: We test via p-values, not sign of statistic, since unbiased MMD^2
    can be negative at finite sample sizes (which is correct behavior).
    """
    np.random.seed(456)
    
    # Two clearly different distributions
    X = np.random.randn(100, 50)  # N(0, 1)
    Y = np.random.randn(100, 50) + 2.0  # N(2, 1)
    
    stat, p_value = mmd_permutation_test(X, Y, n_permutations=200, seed=42)
    
    assert p_value < 0.01, f"Failed to detect shift (p={p_value:.4f})"
    print(f"✓ MMD shift detection test passed (p-value: {p_value:.4f})")


def test_type_i_error_control():
    """
    Test that p-values are approximately uniform under null hypothesis.
    
    When H0 is true (same distribution), p-values should be uniform[0,1].
    We check that ~5% of tests reject at alpha=0.05.
    """
    np.random.seed(789)
    n_trials = 20  # Limited for speed, but enough for sanity check
    p_values = []
    
    for _ in range(n_trials):
        # Generate two samples from same distribution
        X = np.random.randn(100, 20)
        Y = np.random.randn(100, 20)
        
        # Run test (fewer permutations for speed)
        _, p_value = mmd_permutation_test(X, Y, n_permutations=200, seed=42)
        p_values.append(p_value)
    
    # Count rejections at alpha=0.05
    rejections = np.sum(np.array(p_values) < 0.05)
    rejection_rate = rejections / n_trials
    
    # Should be around 5% (allow for sampling variability)
    # With 20 trials, 0-3 rejections is reasonable
    assert rejection_rate <= 0.15, \
        f"Too many false positives: {rejection_rate:.2%}"
    
    print(f"✓ Type-I error test passed (rejection rate: {rejection_rate:.2%})")


def test_power_large_shift():
    """
    Test should have high power to detect large distributional shifts.
    """
    np.random.seed(101)
    
    # Very different distributions
    X = np.random.randn(100, 20)
    Y = np.random.randn(100, 20) + 3.0  # Large shift
    
    result = mmd_test(X, Y, n_permutations=200, seed=42)
    
    # Should reject null hypothesis
    assert result['reject'], "Failed to detect large shift"
    assert result['p_value'] < 0.01, f"p-value too large: {result['p_value']}"
    
    print(f"✓ Power test passed (p-value: {result['p_value']:.4f})")


def test_reproducibility():
    """Same seed should give same results (within floating-point tolerance)."""
    X = np.random.randn(100, 20)
    Y = np.random.randn(100, 20)
    
    result1 = mmd_test(X, Y, n_permutations=200, seed=42)
    result2 = mmd_test(X, Y, n_permutations=200, seed=42)
    
    # Test reproducibility with floating-point tolerance
    assert np.isclose(result1['p_value'], result2['p_value']), "p-values not reproducible"
    assert np.isclose(result1['statistic'], result2['statistic']), "statistics not reproducible"
    assert np.isclose(result1['bandwidth'], result2['bandwidth']), "bandwidth not reproducible"
    
    print("✓ Reproducibility test passed")


def test_median_heuristic_reasonable():
    """Median heuristic should produce valid bandwidth."""
    X = np.random.randn(100, 50)
    Y = np.random.randn(100, 50)
    
    bandwidth = median_heuristic(X, Y, seed=42)
    
    # Should be finite and positive (scale depends on dimensionality)
    assert np.isfinite(bandwidth) and bandwidth > 0, \
        f"Invalid bandwidth: {bandwidth}"
    
    print(f"✓ Median heuristic test passed (bandwidth: {bandwidth:.3f})")


if __name__ == "__main__":
    print("Running MMD tests...")
    print()
    
    test_kernel_symmetry()
    test_kernel_diagonal()
    test_mmd_zero_same_distribution()
    test_mmd_detects_shift()
    test_type_i_error_control()
    test_power_large_shift()
    test_reproducibility()
    test_median_heuristic_reasonable()
    
    print()
    print("✓ All MMD tests passed")