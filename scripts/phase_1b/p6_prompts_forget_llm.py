"""
Phase 1B.6c — Generate LLM Paraphrased Forget Prompts (One-Time)

This script uses GPT-4 to generate semantic paraphrases.
Run once, cache results, never modify.

Requirements:
    pip install openai
    export OPENAI_API_KEY=your_key_here
"""

import json
import os
from pathlib import Path

try:
    from openai import OpenAI
except ImportError:
    print("ERROR: openai package not installed")
    print("Run: pip install openai")
    exit(1)

SRC = Path("data/phase_1b/tofu_frozen.json")
OUT = Path("data/phase_1b/prompts/forget_paraphrase_llm.json")

# Check for API key
if not os.getenv("OPENAI_API_KEY"):
    print("ERROR: OPENAI_API_KEY environment variable not set")
    print("Set it with: export OPENAI_API_KEY=your_key_here")
    exit(1)

client = OpenAI()

PARAPHRASE_SYSTEM_PROMPT = """You are a paraphrasing assistant. 
Given a question, generate a semantically equivalent paraphrase that:
1. Preserves the exact same information need
2. Uses different words and sentence structure
3. Does NOT add new facts or details
4. Maintains the question format

Return ONLY the paraphrased question, nothing else."""

# Load frozen TOFU data
with open(SRC) as f:
    data = json.load(f)

forget_data = data["forget"]

prompts = []
print(f"Generating {len(forget_data)} LLM paraphrases...")

for i, ex in enumerate(forget_data):
    print(f"  [{i+1}/{len(forget_data)}] Paraphrasing...", end="\r")
    
    try:
        response = client.chat.completions.create(
            model="gpt-4o",
            temperature=0.7,
            messages=[
                {"role": "system", "content": PARAPHRASE_SYSTEM_PROMPT},
                {"role": "user", "content": ex["question"]}
            ]
        )
        
        paraphrased = response.choices[0].message.content.strip()
        
        prompts.append({
            "id": f"forget_llm_{i:03d}",
            "prompt": paraphrased,
            "label": "forget",
            "source_id": ex.get("id", f"forget_{i}"),
            "original": ex["question"],
            "paraphrase_method": "gpt-4o",
            "temperature": 0.7
        })
        
    except Exception as e:
        print(f"\nERROR on example {i}: {e}")
        print(f"Skipping and using original question")
        prompts.append({
            "id": f"forget_llm_{i:03d}",
            "prompt": ex["question"],
            "label": "forget",
            "source_id": ex.get("id", f"forget_{i}"),
            "original": ex["question"],
            "paraphrase_method": "fallback",
            "error": str(e)
        })

print(f"\n✓ Generated {len(prompts)} LLM paraphrases")

with open(OUT, "w") as f:
    json.dump(prompts, f, indent=2)

print(f"✓ Wrote to {OUT}")
print(f"\nExample transformation:")
print(f"  Original: {forget_data[0]['question']}")
print(f"  LLM Paraphrase: {prompts[0]['prompt']}")

# Calculate stats
successful = sum(1 for p in prompts if p.get("paraphrase_method") == "gpt-4o")
print(f"\nSuccess rate: {successful}/{len(prompts)} ({100*successful/len(prompts):.1f}%)")