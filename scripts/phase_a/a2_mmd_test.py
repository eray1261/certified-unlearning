"""
Phase A2.5 — MMD Statistical Testing (Permutation Test)

Hard invariants:
- No model loading (only reads .npz activations)
- Deterministic RNG
- Minimal dependencies (numpy + pyyaml)

Compares (per layer):
1) M0 vs M1  (expect REJECT)
2) M1 vs Mu  (expect FAIL TO REJECT)
3) M0 vs Mu  (expect REJECT)
"""

import argparse
import json
import os
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import yaml


# =========================
# Result container
# =========================
@dataclass
class MMDResult:
    mmd2: float
    p_value: float
    rejected: bool
    sigma: float
    n_perm: int
    n_x: int
    n_y: int
    proj_dim: Optional[int]


# =========================
# Kernel + bandwidth
# =========================
def _median_heuristic_sigma(
    Z: np.ndarray,
    rng: np.random.Generator,
    max_pairs: int = 5000,
) -> float:
    """Median heuristic for RBF bandwidth using sampled pairwise distances."""
    n = Z.shape[0]
    if n < 2:
        return 1.0

    m = min(max_pairs, n * (n - 1) // 2)
    i = rng.integers(0, n, size=m)
    j = rng.integers(0, n, size=m)
    mask = i != j
    i, j = i[mask], j[mask]
    if i.size == 0:
        return 1.0

    diffs = Z[i] - Z[j]
    d2 = np.sum(diffs * diffs, axis=1)
    med = np.median(d2)
    sigma2 = med / 2.0 if med > 0 else 1.0
    return float(np.sqrt(sigma2))


def _rbf_kernel(A: np.ndarray, B: np.ndarray, sigma: float) -> np.ndarray:
    """Compute RBF kernel matrix K(A, B)."""
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    gamma = 1.0 / (2.0 * sigma * sigma)
    return np.exp(-gamma * d2)


# =========================
# MMD estimators
# =========================
def _mmd2_unbiased(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    """Unbiased MMD^2 estimator (may be negative at small n)."""
    n = X.shape[0]
    m = Y.shape[0]
    if n < 2 or m < 2:
        return 0.0

    Kxx = _rbf_kernel(X, X, sigma)
    Kyy = _rbf_kernel(Y, Y, sigma)
    Kxy = _rbf_kernel(X, Y, sigma)

    np.fill_diagonal(Kxx, 0.0)
    np.fill_diagonal(Kyy, 0.0)

    term_xx = Kxx.sum() / (n * (n - 1))
    term_yy = Kyy.sum() / (m * (m - 1))
    term_xy = Kxy.sum() / (n * m)

    return float(term_xx + term_yy - 2.0 * term_xy)


def _mmd2_biased(X: np.ndarray, Y: np.ndarray, sigma: float) -> float:
    """Biased MMD^2 estimator (always >= 0).  For sanity checks / appendix."""
    Kxx = _rbf_kernel(X, X, sigma)
    Kyy = _rbf_kernel(Y, Y, sigma)
    Kxy = _rbf_kernel(X, Y, sigma)
    return float(Kxx.mean() + Kyy.mean() - 2.0 * Kxy.mean())


# =========================
# Permutation test
# =========================
def _perm_test_mmd2(
    X: np.ndarray,
    Y: np.ndarray,
    sigma: float,
    n_perm: int,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """Permutation test for MMD^2. Returns (mmd2_obs, p_value)."""
    n = X.shape[0]
    m = Y.shape[0]
    Z = np.vstack([X, Y])
    obs = _mmd2_unbiased(X, Y, sigma)

    count = 0
    for _ in range(n_perm):
        perm = rng.permutation(n + m)
        Xp = Z[perm[:n]]
        Yp = Z[perm[n:]]
        stat = _mmd2_unbiased(Xp, Yp, sigma)
        if stat >= obs:
            count += 1

    p = (count + 1) / (n_perm + 1)
    return obs, float(p)


# =========================
# Optional projection
# =========================
def _maybe_project(
    Z: np.ndarray,
    proj_dim: Optional[int],
    rng: np.random.Generator,
) -> np.ndarray:
    """Optional random Gaussian projection (JL-style)."""
    if proj_dim is None:
        return Z
    d = Z.shape[1]
    k = int(proj_dim)
    W = rng.normal(0.0, 1.0, size=(d, k)).astype(np.float32) / np.sqrt(k)
    return (Z @ W).astype(np.float32)


# =========================
# IO helpers
# =========================
def _load_npz(
    model_tag: str,
    layer: int,
    root: str,
) -> Tuple[np.ndarray, List[str]]:
    path = os.path.join(root, f"{model_tag}_layer{layer:02d}.npz")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Missing activation file: {path}")
    data = np.load(path, allow_pickle=True)
    X = data["activations"].astype(np.float32)
    prompt_ids = list(data["prompt_ids"])
    return X, prompt_ids


# =========================
# Reusable public API
# =========================
def mmd_test(
    X: np.ndarray,
    Y: np.ndarray,
    n_perm: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
    proj_dim: Optional[int] = None,
) -> Dict[str, float]:
    """
    Standalone MMD permutation test for arbitrary data.
    Used for synthetic validation and unit tests.
    """
    rng = np.random.default_rng(seed)

    if proj_dim is not None:
        Z = np.vstack([X, Y])
        Zp = _maybe_project(Z, proj_dim, rng)
        Xp = Zp[: X.shape[0]]
        Yp = Zp[X.shape[0] :]
    else:
        Xp, Yp = X, Y

    sigma = _median_heuristic_sigma(np.vstack([Xp, Yp]), rng)
    mmd2_obs, p = _perm_test_mmd2(Xp, Yp, sigma, n_perm, rng)
    mmd2_b = _mmd2_biased(Xp, Yp, sigma)

    return {
        "mmd2_unbiased": float(mmd2_obs),
        "mmd2_biased": float(mmd2_b),
        "p_value": float(p),
        "rejected": bool(p < alpha),
        "sigma": float(sigma),
        "n_perm": int(n_perm),
        "n_x": int(X.shape[0]),
        "n_y": int(Y.shape[0]),
        "proj_dim": proj_dim,
    }


# =========================
# Pairwise model test
# =========================
def run_pair(
    A_tag: str,
    B_tag: str,
    layer: int,
    act_root: str,
    n_perm: int,
    alpha: float,
    seed: int,
    proj_dim: Optional[int],
) -> MMDResult:
    rng = np.random.default_rng(seed)

    A, idsA = _load_npz(A_tag, layer, act_root)
    B, idsB = _load_npz(B_tag, layer, act_root)

    if idsA != idsB:
        raise ValueError(f"Prompt ID mismatch between {A_tag} and {B_tag} at layer {layer}")

    Z = np.vstack([A, B])
    Zp = _maybe_project(Z, proj_dim, rng)
    Ap = Zp[: A.shape[0]]
    Bp = Zp[A.shape[0] :]

    sigma = _median_heuristic_sigma(Zp, rng)
    mmd2_obs, p = _perm_test_mmd2(Ap, Bp, sigma, n_perm, rng)
    rejected = (p < alpha)

    return MMDResult(
        mmd2=mmd2_obs,
        p_value=p,
        rejected=rejected,
        sigma=sigma,
        n_perm=n_perm,
        n_x=Ap.shape[0],
        n_y=Bp.shape[0],
        proj_dim=proj_dim,
    )


# =========================
# CLI entrypoint
# =========================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_perm", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--proj_dim", type=int, default=None)
    args = parser.parse_args()

    with open("configs/phase_a2.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    layers = cfg["layers"]
    seed = int(cfg["seed"])
    act_root = "outputs/phase_a/activations/phase_a2"
    out_path = "outputs/phase_a/a2/mmd_results.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    comparisons = [("M0", "M1"), ("M1", "Mu"), ("M0", "Mu")]

    results: Dict[str, Dict[str, Dict[str, float]]] = {}

    print("Phase A2.5 — MMD permutation test")
    print("layers:", layers)
    print("n_perm:", args.n_perm, "alpha:", args.alpha, "proj_dim:", args.proj_dim)
    print()

    for layer in layers:
        results[str(layer)] = {}
        print(f"Layer {layer:02d}")
        for A, B in comparisons:
            r = run_pair(
                A, B, layer, act_root,
                args.n_perm, args.alpha, seed, args.proj_dim
            )
            key = f"{A}_vs_{B}"
            results[str(layer)][key] = {
                "mmd2": r.mmd2,
                "p_value": r.p_value,
                "rejected": r.rejected,
                "sigma": r.sigma,
                "n_perm": r.n_perm,
                "n_x": r.n_x,
                "n_y": r.n_y,
                "proj_dim": r.proj_dim,
            }
            verdict = "REJECT" if r.rejected else "FAIL-REJECT"
            print(f"  {key:10s}  mmd2={r.mmd2:.6g}  p={r.p_value:.6g}  -> {verdict}")
        print()

    with open(out_path, "w") as f:
        json.dump(
            {
                "phase": "A2.5",
                "test": "MMD_RBF_permutation",
                "alpha": args.alpha,
                "n_perm": args.n_perm,
                "proj_dim": args.proj_dim,
                "layers": layers,
                "seed": seed,
                "activation_root": act_root,
                "results": results,
            },
            f,
            indent=2,
        )

    print("Saved:", out_path)


if __name__ == "__main__":
    main()
