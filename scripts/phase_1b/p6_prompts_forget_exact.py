"""
Phase 1B.6a — Generate Exact Forget Prompts
"""

import json
from pathlib import Path

SRC = Path("data/phase_1b/tofu_frozen.json")
OUT = Path("data/phase_1b/prompts/forget_exact.json")
OUT.parent.mkdir(parents=True, exist_ok=True)

# Load frozen TOFU data
with open(SRC) as f:
    data = json.load(f)

forget_data = data["forget"]

prompts = []
for i, ex in enumerate(forget_data):
    prompts.append({
        "id": f"forget_exact_{i:03d}",
        "prompt": ex["question"],
        "label": "forget",
        "source_id": ex.get("id", f"forget_{i}")
    })

with open(OUT, "w") as f:
    json.dump(prompts, f, indent=2)

print(f"✓ Wrote {len(prompts)} exact forget prompts to {OUT}")