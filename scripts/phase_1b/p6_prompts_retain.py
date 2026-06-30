"""
Phase 1B.6d — Generate Retain Prompts

Extract retain set prompts to ensure utility preservation.
Sample from retain90 to match forget set size for balanced testing.
"""

import json
import random
from pathlib import Path

random.seed(42)

SRC = Path("data/phase_1b/tofu_frozen.json")
OUT = Path("data/phase_1b/prompts/retain.json")

# Load frozen TOFU data
with open(SRC) as f:
    data = json.load(f)

retain_data = data["retain"]

# Sample to match forget set size (400 examples)
# This ensures balanced statistical tests
forget_size = len(data["forget"])
sampled_retain = random.sample(retain_data, min(forget_size, len(retain_data)))

prompts = []
for i, ex in enumerate(sampled_retain):
    prompts.append({
        "id": f"retain_{i:03d}",
        "prompt": ex["question"],
        "label": "retain",
        "source_id": ex.get("id", f"retain_{i}")
    })

with open(OUT, "w") as f:
    json.dump(prompts, f, indent=2)

print(f"✓ Wrote {len(prompts)} retain prompts to {OUT}")
print(f"  (sampled from {len(retain_data)} total retain examples)")
print(f"  Matched to forget set size: {forget_size}")