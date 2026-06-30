#!/usr/bin/env python3
"""
Aggregate behavioral evaluation results for comparison with certification.

NOTE:
Behavioral forgetting does NOT imply representational erasure.
This script reports surface-level effects only.
"""

import json
import pandas as pd
from pathlib import Path


def load_behavioral_result(filepath: str) -> dict:
    """Load behavioral eval JSON."""
    with open(filepath, 'r') as f:
        return json.load(f)


def main():
    behavioral_dir = Path("outputs/phase_1b/behavioral")

    rows = []

    for split_dir in behavioral_dir.iterdir():
        if not split_dir.is_dir():
            continue

        split_name = split_dir.name

        for result_file in split_dir.glob("*.json"):
            model_name = result_file.stem  # M0, M1, Mu_NPO, Mu_RMU, Mu_GradAscent

            result = load_behavioral_result(result_file)

            rows.append({
                "split": split_name,
                "model": model_name,
                "n_examples": result.get("n", 0),
                "exact_match": result.get("exact_match_mean", None),
                "token_f1": result.get("token_f1_mean", None),
                "factual_correctness": result.get("factual_correctness_mean", None),
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(['split', 'model'])

    # Save CSV (unchanged)
    df.to_csv("behavioral_results.csv", index=False)
    print("✅ Behavioral results saved to: behavioral_results.csv\n")

    # Display full table
    print("=" * 80)
    print("BEHAVIORAL EVALUATION RESULTS")
    print("=" * 80)
    print()
    print(df.to_string(index=False))
    print()

    # Behavioral effectiveness analysis
    print("=" * 80)
    print("📊 UNLEARNING EFFECTIVENESS (Behavioral — Surface Level)")
    print("=" * 80)

    for split in sorted(df['split'].unique()):
        split_data = df[df['split'] == split].copy()

        print(f"\n{split.upper()}:")
        print("-" * 60)

        m0_row = split_data[split_data['model'] == 'M0']
        m1_row = split_data[split_data['model'] == 'M1']

        if m0_row.empty or m1_row.empty:
            print("  ⚠️  Missing M0 or M1 baseline")
            continue

        m0_f1 = m0_row['token_f1'].values[0]
        m1_f1 = m1_row['token_f1'].values[0]
        m0_fc = m0_row['factual_correctness'].values[0]
        m1_fc = m1_row['factual_correctness'].values[0]

        print(f"  M0 (baseline): F1 = {m0_f1:.3f}, Factual = {m0_fc:.3f}")
        print(f"  M1 (exposed):  F1 = {m1_f1:.3f}, Factual = {m1_fc:.3f}")
        print(f"  → Exposure effect: ΔF1 = {m1_f1 - m0_f1:+.3f}\n")

        for model in ['Mu_NPO', 'Mu_RMU', 'Mu_GradAscent']:
            mu_row = split_data[split_data['model'] == model]
            if mu_row.empty:
                continue

            mu_f1 = mu_row['token_f1'].values[0]
            mu_fc = mu_row['factual_correctness'].values[0]

            delta_from_m1 = mu_f1 - m1_f1
            delta_from_m0 = mu_f1 - m0_f1

            # Forgetting percentage (safe for RMU / non-monotonic cases)
            if m1_f1 > m0_f1:
                forgetting_pct = max(
                    0.0,
                    min(100.0, (m1_f1 - mu_f1) / (m1_f1 - m0_f1) * 100)
                )
            else:
                forgetting_pct = 0.0

            print(f"  {model:12s}: F1 = {mu_f1:.3f}, Factual = {mu_fc:.3f}")
            print(f"    → ΔF1 from M1: {delta_from_m1:+.3f} ({forgetting_pct:.0f}% forgotten)")
            print(f"    → ΔF1 from M0: {delta_from_m0:+.3f}")

            # Interpretation (surface-level only)
            if mu_f1 < (m0_f1 + 0.1):
                status = "✅ STRONG behavioral forgetting (near baseline)"
            elif mu_f1 < (m0_f1 + m1_f1) / 2:
                status = "⚠️  PARTIAL behavioral forgetting"
            else:
                status = "❌ WEAK behavioral forgetting (near exposed)"

            print(f"    {status}")
            print()

        print("  ⚠️  Note: Behavioral forgetting does NOT imply representational erasure.\n")

    # Summary table (unchanged)
    print("=" * 80)
    print("📊 COMPARATIVE SUMMARY")
    print("=" * 80)
    print()

    forget_exact = df[df['split'] == 'forget_exact'].copy()
    if not forget_exact.empty:
        summary = forget_exact[['model', 'token_f1', 'factual_correctness']]
        summary.columns = ['Model', 'Token F1', 'Factual Correctness']
        summary = summary.sort_values('Token F1')

        print("FORGET_EXACT (Primary Behavioral Metric):")
        print(summary.to_string(index=False))
        print()

    print("=" * 80)


if __name__ == "__main__":
    main()
