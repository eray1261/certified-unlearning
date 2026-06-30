"""
Tests for random projection module.

NOTE: These tests validate geometric and reproducibility properties only.
They do not test downstream statistical power or hypothesis testing behavior.

Verifies:
1. Reproducibility (same seed → same projection)
2. Shape correctness
3. Approximate distance preservation (JL lemma)
4. Seed independence
5. Sparse projection functionality
"""

import numpy as np
from random_projection import RandomProjector, create_projector, project_activations


def test_reproducibility():
    """Same seed should produce identical projections."""
    X = np.random.randn(100, 2048)
    
    proj1 = project_activations(X, target_dim=512, seed=42)
    proj2 = project_activations(X, target_dim=512, seed=42)
    
    assert np.allclose(proj1, proj2), "Projections not reproducible"
    print("✓ Reproducibility test passed")


def test_shape():
    """Output shape should be (n_samples, target_dim)."""
    X = np.random.randn(400, 2048)
    
    projector = create_projector(source_dim=2048, target_dim=512, seed=42)
    X_proj = projector(X)
    
    assert X_proj.shape == (400, 512), f"Wrong shape: {X_proj.shape}"
    print("✓ Shape test passed")


def test_distance_preservation():
    """
    JL lemma: pairwise distances approximately preserved.
    
    Tests average distortion over random pairs rather than
    fixed pairs to reduce test flakiness.
    """
    n_samples = 100
    source_dim = 2048
    target_dim = 512
    
    # Generate random data
    np.random.seed(123)  # Separate seed for test data
    X = np.random.randn(n_samples, source_dim)
    
    # Project
    projector = create_projector(source_dim, target_dim, seed=42)
    X_proj = projector(X)
    
    # Compute distance ratios over random pairs
    ratios = []
    n_pairs = 50
    
    for _ in range(n_pairs):
        i, j = np.random.choice(n_samples, 2, replace=False)
        
        # Original distance
        d_orig = np.linalg.norm(X[i] - X[j])
        
        # Projected distance
        d_proj = np.linalg.norm(X_proj[i] - X_proj[j])
        
        # Avoid division by zero
        if d_orig > 1e-10:
            ratios.append(d_proj / d_orig)
    
    # JL guarantee: average distortion should be close to 1
    mean_ratio = np.mean(ratios)
    assert 0.9 <= mean_ratio <= 1.1, \
        f"Average distance distortion too large: {mean_ratio:.3f}"
    
    print(f"✓ Distance preservation test passed (mean ratio: {mean_ratio:.3f})")


def test_different_seeds():
    """Different seeds should produce different projections."""
    X = np.random.randn(100, 2048)
    
    proj1 = project_activations(X, target_dim=512, seed=42)
    proj2 = project_activations(X, target_dim=512, seed=43)
    
    assert not np.allclose(proj1, proj2), "Different seeds produced same projection"
    print("✓ Seed independence test passed")


def test_sparse_projection():
    """Sparse projection should also work."""
    X = np.random.randn(100, 2048)
    
    projector = RandomProjector(2048, 512, seed=42, projection_type='sparse')
    X_proj = projector(X)
    
    assert X_proj.shape == (100, 512), "Sparse projection failed"
    
    # Verify sparsity structure
    # About 2/3 of projection matrix entries should be zero
    sparsity = np.sum(projector.R == 0) / projector.R.size
    assert 0.6 <= sparsity <= 0.7, f"Unexpected sparsity: {sparsity:.2f}"
    
    print("✓ Sparse projection test passed")


def test_projection_variance_normalization():
    """
    Verify that projection preserves expected norms approximately.
    
    For properly normalized random projection, the expected squared norm
    should be approximately preserved.
    """
    n_samples = 200
    source_dim = 2048
    target_dim = 512
    
    np.random.seed(456)
    X = np.random.randn(n_samples, source_dim)
    
    projector = create_projector(source_dim, target_dim, seed=42)
    X_proj = projector(X)
    
    # Compute average squared norms
    orig_norms = np.linalg.norm(X, axis=1) ** 2
    proj_norms = np.linalg.norm(X_proj, axis=1) ** 2
    
    # Ratio should be close to 1 on average
    mean_norm_ratio = np.mean(proj_norms) / np.mean(orig_norms)
    assert 0.85 <= mean_norm_ratio <= 1.15, \
        f"Norm preservation failed: {mean_norm_ratio:.3f}"
    
    print(f"✓ Variance normalization test passed (norm ratio: {mean_norm_ratio:.3f})")


if __name__ == "__main__":
    print("Running random projection tests...")
    print()
    
    test_reproducibility()
    test_shape()
    test_distance_preservation()
    test_different_seeds()
    test_sparse_projection()
    test_projection_variance_normalization()
    
    print()
    print("✓ All tests passed")