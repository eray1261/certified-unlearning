#!/bin/bash
set -euo pipefail

echo "=== Phase 1B.6 — Prompt Generation Pipeline ==="
echo ""

# Ensure output directory exists
mkdir -p data/phase_1b/prompts

# Step 1: Exact forget prompts
echo "1/5: Generating exact forget prompts..."
python scripts/phase_1b/p6_prompts_forget_exact.py
echo ""

# Step 2: Rule-based paraphrased prompts
echo "2/5: Generating rule-based paraphrased prompts..."
python scripts/phase_1b/p6_prompts_forget_rule.py
echo ""

# Step 3: LLM paraphrased prompts (requires OpenAI API key)
echo "3/5: Generating LLM paraphrased prompts..."
if [ -z "${OPENAI_API_KEY:-}" ]; then
    echo "⚠️  WARNING: OPENAI_API_KEY not set"
    echo "   Skipping LLM paraphrases. Run manually if needed:"
    echo "   export OPENAI_API_KEY=your_key"
    echo "   python scripts/phase_1b/p6_prompts_forget_llm.py"
else
    python scripts/phase_1b/p6_prompts_forget_llm.py
fi
echo ""

# Step 4: Retain prompts
echo "4/5: Generating retain prompts..."
python scripts/phase_1b/p6_prompts_retain.py
echo ""

# Step 5: Control prompts
echo "5/5: Generating control prompts..."
python scripts/phase_1b/p6_prompts_control.py
echo ""

# Summary
echo "=== Summary ==="
echo "Prompt files created in data/phase_1b/prompts/:"
ls -lh data/phase_1b/prompts/*.json | awk '{print "  " $9 " (" $5 ")"}'
echo ""
echo "✓ Prompt generation complete"
echo ""
echo "Next step: Phase 1B.7 — Activation Extraction"