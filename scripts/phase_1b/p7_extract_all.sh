#!/bin/bash
set -euo pipefail

echo "=== Phase 1B.7 — Extract All Activations ==="
echo ""

# ALL models and ALL prompt sets
MODELS=("M0" "M1" "Mu_RMU" "Mu_NPO" "Mu_GradAscent")
PROMPT_SETS=("forget_exact" "forget_paraphrase_rule" "forget_paraphrase_llm" "retain" "control")

total=$((${#MODELS[@]} * ${#PROMPT_SETS[@]}))
current=0

for model in "${MODELS[@]}"; do
    for prompt_set in "${PROMPT_SETS[@]}"; do
        current=$((current + 1))
        echo "[$current/$total] Extracting $model on $prompt_set"
        
        python scripts/phase_1b/p7_extract_activations.py \
            --model "$model" \
            --prompt_set "$prompt_set"
        
        echo ""
    done
done

echo "✓ All activations extracted to outputs/phase_1b/activations/"
echo ""
echo "Output structure:"
tree -L 2 outputs/phase_1b/activations/ 2>/dev/null || ls -R outputs/phase_1b/activations/