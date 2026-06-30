#!/usr/bin/env python3
"""
Aggregate all certification results into a single table for analysis and paper.

Paper-aligned aggregation:
- Robust filename parsing (right-anchored)
- Directional selectivity (relative to M1)
- Control interpreted correctly
- Seeds treated as ablations (not averaged)
"""

import json
import re
import pandas as pd
from pathlib import Path
from typing import Dict


# ---------------------------------------------------------------------
# Filename format:
# certification_{prompt_set}_{unlearned}_vs_{baseline}_seed{N}.json
# ---------------------------------------------------------------------
FILENAME_RE = re.compile(
    r"certification_(?P<prefix>.+)_vs_(?P<baseline>M0|M1)_seed(?P<seed>\d+)"
)

KNOWN_MODELS = ["Mu_GradAscent", "Mu_NPO", "Mu_RMU", "M1", "M0"]


def load_cert_result(filepath: str) -> Dict:
    """Load a certification JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def extract_row(result: Dict, filepath: str) -> Dict:
    """Extract metadata + test results from a certification JSON."""
    fname = Path(filepath).stem
    match = FILENAME_RE.match(fname)

    if not match:
        raise ValueError(f"Unrecognized filename format: {fname}")

    prefix = match.group("prefix")
    baseline = match.group("baseline")
    seed = int(match.group("seed"))

    # Split prefix into prompt_set and unlearned model (RIGHT-ANCHORED)
    for model in KNOWN_MODELS:
        suffix = "_" + model
        if prefix.endswith(suffix):
            prompt_set = prefix[:-len(suffix)]
            unlearned = model
            break
    else:
        raise ValueError(f"Could not parse unlearned model from: {fname}")

    rejected_layers = result["rejected_layers"]
    n_rejected = result["n_rejected"]
    n_total = result["n_total"]
    certification = result["certification"]

    layer_results = result["results_per_layer"]
    layers = sorted(int(l) for l in layer_results.keys())

    mmd_pvals = [layer_results[str(l)]["mmd"]["p_value"] for l in layers]
    energy_pvals = [layer_results[str(l)]["energy"]["p_value"] for l in layers]

    return {
        "prompt_set": prompt_set,
        "baseline": baseline,
        "unlearned": unlearned,
        "seed": seed,
        "certification": certification,
        "rejected_layers": rejected_layers,
        "n_rejected": n_rejected,
        "n_total": n_total,
        "reject_rate": f"{n_rejected}/{n_total}",
        "mmd_pvals": [round(p, 4) for p in mmd_pvals],
        "energy_pvals": [round(p, 4) for p in energy_pvals],
        "layers": layers,
    }


# ---------------------------------------------------------------------
# Selectivity (paper definition)
# ---------------------------------------------------------------------
def compute_selectivity(df: pd.DataFrame) -> pd.DataFrame:
    """
    Selectivity is defined relative to M1:

    - Forget (vs M1): should FAIL
    - Retain (vs M1): should PASS or partially FAIL
    - Control (vs M1): must PASS

    Seeds are treated as independent ablations.
    """

    rows = []

    for model in sorted(df["unlearned"].unique()):
        if model in {"M0", "M1"}:
            continue

        def get(prompt):
            r = df[
                (df.prompt_set == prompt)
                & (df.baseline == "M1")
                & (df.unlearned == model)
            ]
            return None if r.empty else r.iloc[0]

        forget = get("forget_exact")
        retain = get("retain")
        control = get("control")

        # ✅ FIXED CHECK
        if forget is None or retain is None or control is None:
            continue

        rows.append({
            "unlearned": model,
            "forget_rejected": forget.n_rejected,
            "retain_rejected": retain.n_rejected,
            "control_rejected": control.n_rejected,
            "selectivity_signature": (
                "Selective"
                if forget.n_rejected > retain.n_rejected and control.n_rejected == 0
                else "Broad drift"
            ),
        })

    return pd.DataFrame(rows)



# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------
def main():
    cert_files = sorted(Path(".").glob("certification_*.json"))

    if not cert_files:
        print("❌ No certification files found!")
        return

    print(f"📊 Found {len(cert_files)} certification results\n")

    rows = []
    for fpath in cert_files:
        try:
            result = load_cert_result(fpath)
            rows.append(extract_row(result, str(fpath)))
        except Exception as e:
            print(f"⚠️  Skipping {fpath.name}: {e}")

    df = pd.DataFrame(rows)
    df = df.sort_values(["prompt_set", "baseline", "unlearned", "seed"])

    # Save full results
    df.to_csv("results_summary.csv", index=False)
    print("✅ Full results saved to: results_summary.csv\n")

    # Main results (vs M1)
    print("=" * 80)
    print("MAIN RESULTS (vs M1)")
    print("=" * 80)
    print()

    main_results = df[df.baseline == "M1"]
    if not main_results.empty:
        print(
            main_results[
                ["prompt_set", "unlearned", "seed", "certification", "reject_rate"]
            ].to_string(index=False)
        )
        print()

    # Selectivity
    selectivity_df = compute_selectivity(df)
    if not selectivity_df.empty:
        print("=" * 80)
        print("SELECTIVITY ANALYSIS (Paper Definition)")
        print("=" * 80)
        print()
        print(selectivity_df.to_string(index=False))
        print()

        selectivity_df.to_csv("selectivity_scores.csv", index=False)
        print("✅ Selectivity scores saved to: selectivity_scores.csv\n")

    # Control check (directional)
    print("=" * 80)
    print("CONTROL SET (Mu vs M1 should PASS)")
    print("=" * 80)
    print()

    control = df[(df.prompt_set == "control") & (df.baseline == "M1")]
    if not control.empty:
        print(
            control[
                ["baseline", "unlearned", "seed", "certification", "reject_rate"]
            ].to_string(index=False)
        )
        print()

    # Paraphrase robustness
    paraphrase = df[df.prompt_set.str.contains("paraphrase", na=False)]
    if not paraphrase.empty:
        print("=" * 80)
        print("PARAPHRASE ROBUSTNESS")
        print("=" * 80)
        print()
        print(
            paraphrase[
                ["prompt_set", "unlearned", "baseline", "seed", "reject_rate"]
            ].to_string(index=False)
        )
        print()

    print("=" * 80)
    print(f"✅ Aggregation complete! Processed {len(df)} results.")
    print("=" * 80)


if __name__ == "__main__":
    main()
