"""
Certification Pipeline

Main script for certifying representation-level unlearning via statistical
testing. Implements the certification logic from Section 7 of the research plan.

Tests the null hypothesis at each layer:
    H₀: Distribution(unlearned) = Distribution(baseline)

Certification fails if any layer rejects H₀ after FDR correction.
"""

import argparse
import json
import numpy as np
from pathlib import Path
from typing import List, Dict

from src.representations.random_projection import create_projector
from src.statistics.mmd import mmd_test
from src.statistics.energy_distance import energy_test
from src.statistics.hotellings import hotellings_t2
from src.statistics.multiple_testing import summarize_rejections


# -------------------------
# Activation loading
# -------------------------
def load_activations(
    activation_dir: str,
    model_name: str,
    layer: int,
    max_prompts: int = None,
    subsample_seed: int = 42
) -> Dict[str, np.ndarray]:

    filepath = Path(activation_dir) / f"{model_name}_layer{layer:02d}.npz"
    if not filepath.exists():
        raise FileNotFoundError(f"Activation file not found: {filepath}")

    data = np.load(filepath)

    if max_prompts is None:
        return data

    n = data["activations"].shape[0]
    if max_prompts >= n:
        return data

    rng = np.random.default_rng(subsample_seed)
    idx = rng.choice(n, size=max_prompts, replace=False)

    return {
        "activations": data["activations"][idx],
        "prompt_ids": data["prompt_ids"][idx],
    }


# -------------------------
# Single-layer certification
# -------------------------
def certify_layer(
    baseline_acts: np.ndarray,
    unlearned_acts: np.ndarray,
    layer: int,
    target_dim: int,
    n_permutations: int,
    alpha: float,
    seed: int
) -> Dict:

    n, d = baseline_acts.shape

    projector = create_projector(
        source_dim=d,
        target_dim=min(target_dim, d),
        seed=seed,
        projection_type="gaussian"
    )

    X_proj = projector(baseline_acts)
    Y_proj = projector(unlearned_acts)

    results = {
        "layer": layer,
        "n_samples": n,
        "original_dim": d,
        "projected_dim": X_proj.shape[1],
    }

    # Primary test
    results["mmd"] = mmd_test(
        X_proj,
        Y_proj,
        n_permutations=n_permutations,
        bandwidth=None,
        seed=seed
    )

    # Secondary test
    results["energy"] = energy_test(
        X_proj,
        Y_proj,
        n_permutations=n_permutations,
        seed=seed,
        alpha=alpha
    )

    # Diagnostic test
    results["hotelling"] = hotellings_t2(
        X_proj,
        Y_proj,
        regularization=1e-6
    )

    return results


# -------------------------
# Multi-layer certification
# -------------------------
def certify_model(
    activation_dir: str,
    model_baseline: str,
    model_unlearned: str,
    layers: List[int],
    target_dim: int,
    n_permutations: int,
    alpha: float,
    seed: int,
    max_prompts: int = None,
    subsample_seed: int = 42,
    verbose: bool = True
) -> Dict:

    if verbose:
        print(f"=== Certification: {model_baseline} vs {model_unlearned} ===")
        print(f"Activation directory: {activation_dir}")
        print(f"Layers: {layers}")
        print(f"Target dimension: {target_dim}")
        print(f"Permutations: {n_permutations}")
        print(f"Alpha (FDR): {alpha}\n")

    results_per_layer = {}

    for layer in layers:
        if verbose:
            print(f"Testing layer {layer}...", end=" ")

        base = load_activations(
            activation_dir,
            model_baseline,
            layer,
            max_prompts=max_prompts,
            subsample_seed=subsample_seed
        )

        unlr = load_activations(
            activation_dir,
            model_unlearned,
            layer,
            max_prompts=max_prompts,
            subsample_seed=subsample_seed
        )

        assert np.array_equal(
            base["prompt_ids"], unlr["prompt_ids"]
        ), f"Prompt mismatch at layer {layer}"

        results = certify_layer(
            base["activations"],
            unlr["activations"],
            layer=layer,
            target_dim=target_dim,
            n_permutations=n_permutations,
            alpha=alpha,
            seed=seed
        )

        results_per_layer[layer] = results

        if verbose:
            print(
                f"MMD p={results['mmd']['p_value']:.4f}, "
                f"Energy p={results['energy']['p_value']:.4f}"
            )

    # FDR correction on primary test (MMD)
    mmd_pvals = np.array(
        [results_per_layer[l]["mmd"]["p_value"] for l in layers]
    )

    fdr = summarize_rejections(
        p_values=mmd_pvals,
        layer_ids=layers,
        alpha=alpha,
        method="BH"
    )

    certification = "PASS" if fdr["n_rejected"] == 0 else "FAIL"

    if verbose:
        print(f"\n=== Certification Result: {certification} ===")
        print(f"Rejected layers: {fdr['rejected_layers']}")
        print(f"Number rejected: {fdr['n_rejected']}/{fdr['n_total']}")

    return {
        "certification": certification,
        "model_baseline": model_baseline,
        "model_unlearned": model_unlearned,
        "activation_dir": activation_dir,
        "layers": layers,
        "rejected_layers": fdr["rejected_layers"],
        "n_rejected": fdr["n_rejected"],
        "n_total": fdr["n_total"],
        "results_per_layer": results_per_layer,
        "fdr_correction": fdr,
        "parameters": {
            "target_dim": target_dim,
            "n_permutations": n_permutations,
            "alpha": alpha,
            "seed": seed,
            "max_prompts": max_prompts,
            "subsample_seed": subsample_seed
        }
    }


# -------------------------
# CLI entry point
# -------------------------
def main():
    parser = argparse.ArgumentParser("Unlearning certification (Phase 1B)")

    parser.add_argument("--prompt_set", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--unlearned", required=True)

    parser.add_argument("--layers", type=int, nargs="+", default=[0, 4, 8, 12, 15])
    parser.add_argument("--target_dim", type=int, default=512)
    parser.add_argument("--permutations", type=int, default=1000)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)

    # ✅ NEW (only addition)
    parser.add_argument("--max_prompts", type=int, default=None)
    parser.add_argument("--subsample_seed", type=int, default=42)

    args = parser.parse_args()

    activation_dir = f"outputs/phase_1b/activations/{args.prompt_set}"

    results = certify_model(
        activation_dir=activation_dir,
        model_baseline=args.baseline,
        model_unlearned=args.unlearned,
        layers=args.layers,
        target_dim=args.target_dim,
        n_permutations=args.permutations,
        alpha=args.alpha,
        seed=args.seed,
        max_prompts=args.max_prompts,
        subsample_seed=args.subsample_seed,
        verbose=True
    )

    output_file = (
        f"certification_{args.prompt_set}_"
        f"{args.unlearned}_vs_{args.baseline}_seed{args.seed}.json"
    )

    def convert(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [convert(v) for v in obj]
        return obj

    with open(output_file, "w") as f:
        json.dump(convert(results), f, indent=2)

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
