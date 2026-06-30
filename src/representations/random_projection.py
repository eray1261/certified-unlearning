"""
Random Projection for Dimensionality Control

Implements Johnson-Lindenstrauss random projections to reduce activation
dimensionality before statistical testing. This ensures numerical stability
and controlled Type-I error rates for two-sample tests.

References:
    Johnson & Lindenstrauss (1984). Extensions of Lipschitz mappings into 
    a Hilbert space. Contemporary Mathematics.
"""

import numpy as np
from typing import Optional


class RandomProjector:
    """
    Fixed random projection matrix for dimensionality reduction.
    
    Uses Gaussian random projection with variance normalization to preserve
    pairwise distances approximately. The projection matrix is fixed at
    initialization and reused across all samples to maintain pairing.
    
    Parameters
    ----------
    source_dim : int
        Original dimensionality of activations (e.g., 2048 for LLaMA-3.2-1B)
    target_dim : int
        Target dimensionality after projection (default: 512)
    seed : int
        Random seed for reproducibility (default: 42)
    projection_type : str
        Type of projection: 'gaussian' or 'sparse' (default: 'gaussian')
    
    Attributes
    ----------
    R : np.ndarray, shape (source_dim, target_dim)
        Projection matrix
    """
    
    def __init__(
        self,
        source_dim: int,
        target_dim: int = 512,
        seed: int = 42,
        projection_type: str = 'gaussian'
    ):
        self.source_dim = source_dim
        self.target_dim = target_dim
        self.seed = seed
        self.projection_type = projection_type
        
        # Generate projection matrix
        rng = np.random.RandomState(seed)
        
        if projection_type == 'gaussian':
            # Gaussian random projection (standard choice)
            # Normalized by sqrt(target_dim) to preserve distances
            self.R = rng.randn(source_dim, target_dim) / np.sqrt(target_dim)
            
        elif projection_type == 'sparse':
            # Achlioptas sparse random projection (faster, similar guarantees)
            # Entries are {-1, 0, +1} with probability {1/6, 2/3, 1/6}
            choices = rng.choice([-1, 0, 1], size=(source_dim, target_dim), p=[1/6, 2/3, 1/6])
            self.R = choices / np.sqrt(target_dim)
            
        else:
            raise ValueError(f"Unknown projection_type: {projection_type}")
    
    def project(self, X: np.ndarray) -> np.ndarray:
        """
        Apply random projection to activation matrix.
        
        Parameters
        ----------
        X : np.ndarray, shape (n_samples, source_dim)
            Activation matrix to project
            
        Returns
        -------
        X_proj : np.ndarray, shape (n_samples, target_dim)
            Projected activation matrix
        """
        if X.shape[1] != self.source_dim:
            raise ValueError(
                f"Input dimensionality {X.shape[1]} does not match "
                f"projector source_dim {self.source_dim}"
            )
        
        return X @ self.R
    
    def __call__(self, X: np.ndarray) -> np.ndarray:
        """Alias for project()"""
        return self.project(X)


def create_projector(
    source_dim: int,
    target_dim: int = 512,
    seed: int = 42,
    projection_type: str = 'gaussian'
) -> RandomProjector:
    """
    Factory function to create a random projector.
    
    Parameters
    ----------
    source_dim : int
        Original dimensionality
    target_dim : int
        Target dimensionality (default: 512)
    seed : int
        Random seed (default: 42)
    projection_type : str
        'gaussian' or 'sparse' (default: 'gaussian')
        
    Returns
    -------
    projector : RandomProjector
        Initialized random projector
    """
    return RandomProjector(source_dim, target_dim, seed, projection_type)


def project_activations(
    activations: np.ndarray,
    target_dim: int = 512,
    seed: int = 42
) -> np.ndarray:
    """
    Convenience function for one-shot projection.
    
    Parameters
    ----------
    activations : np.ndarray, shape (n_samples, source_dim)
        Activation matrix
    target_dim : int
        Target dimensionality (default: 512)
    seed : int
        Random seed (default: 42)
        
    Returns
    -------
    projected : np.ndarray, shape (n_samples, target_dim)
        Projected activations
    """
    source_dim = activations.shape[1]
    projector = create_projector(source_dim, target_dim, seed)
    return projector.project(activations)