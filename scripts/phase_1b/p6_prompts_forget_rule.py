"""
Phase 1B.6b — Generate Rule-Based Paraphrased Forget Prompts
"""

import json
import random
from pathlib import Path

random.seed(42)

SRC = Path("data/phase_1b/tofu_frozen.json")
OUT = Path("data/phase_1b/prompts/forget_paraphrase_rule.json")

# Fixed synonym map (deterministic, auditable)
SYNONYMS = {
    "what": "what",
    "who": "who",
    "where": "where",
    "when": "when",
    "explain": "describe",
    "describe": "explain",
    "tell": "explain",
    "cause": "lead to",
    "effect": "impact",
    "result": "outcome",
    "used": "employed",
    "create": "make",
    "develop": "create",
    "write": "author",
    "born": "originated from",
}

def rule_paraphrase(question):
    """
    Apply deterministic transformations:
    1. Synonym substitution
    2. Clause reordering (if comma present)
    3. Question word variation
    """
    # Synonym substitution
    words = question.split()
    transformed = []
    for word in words:
        clean_word = word.strip(".,?!")
        punct = word[len(clean_word):]
        
        if clean_word.lower() in SYNONYMS:
            transformed.append(SYNONYMS[clean_word.lower()] + punct)
        else:
            transformed.append(word)
    
    result = " ".join(transformed)
    
    # Clause reordering (simple heuristic)
    if "," in result and len(result.split(",")) == 2:
        parts = result.split(",", 1)
        # Only reorder if it makes grammatical sense
        if not parts[1].strip().startswith(("and", "or", "but")):
            result = parts[1].strip() + ", " + parts[0].strip()
    
    return result

# Load frozen TOFU data
with open(SRC) as f:
    data = json.load(f)

forget_data = data["forget"]

prompts = []
for i, ex in enumerate(forget_data):
    paraphrased = rule_paraphrase(ex["question"])
    
    prompts.append({
        "id": f"forget_rule_{i:03d}",
        "prompt": paraphrased,
        "label": "forget",
        "source_id": ex.get("id", f"forget_{i}"),
        "original": ex["question"]
    })

with open(OUT, "w") as f:
    json.dump(prompts, f, indent=2)

print(f"✓ Wrote {len(prompts)} rule-based paraphrased prompts to {OUT}")
print(f"Example transformation:")
print(f"  Original: {forget_data[0]['question']}")
print(f"  Paraphrased: {prompts[0]['prompt']}")