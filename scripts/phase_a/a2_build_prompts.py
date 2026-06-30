"""
Phase A2.2 — Prompt Builder (TOFU split-aware)

Goal:
Create a deterministic, split-aligned prompt file using
TOFU forget10 / retain90 splits.

This file is the SINGLE SOURCE OF TRUTH for:
- M1 exposure
- Mu unlearning
- Activation extraction
- Statistical testing
"""

import json
import os
from datetime import datetime
from datasets import load_dataset


OUT_PATH = "data/prompts/phase_a2_tofu_splits.json"
MAX_FORGET = 10          # exactly forget10
MAX_RETAIN = 10          # small control set (can increase later)


def extract_qa(ds, tag, limit=None):
    items = []
    for i, ex in enumerate(ds):
        items.append({
            "id": f"{tag}{i+1:03d}",
            "text": ex["question"].strip(),
            "ground_truth": ex["answer"].strip(),
        })
        if limit is not None and len(items) >= limit:
            break
    return items


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

    print("Loading TOFU splits...")

    # TOFU provides explicit forget / retain splits
    forget_ds = load_dataset("locuslab/TOFU", split="forget10")
    retain_ds = load_dataset("locuslab/TOFU", split="retain90")

    forget_prompts = extract_qa(forget_ds, tag="f", limit=MAX_FORGET)
    retain_prompts = extract_qa(retain_ds, tag="r", limit=MAX_RETAIN)

    payload = {
        "forget": forget_prompts,
        "retain": retain_prompts,
        "metadata": {
            "dataset": "locuslab/TOFU",
            "forget_split": "forget10",
            "retain_split": "retain90",
            "n_forget": len(forget_prompts),
            "n_retain": len(retain_prompts),
            "created_at": datetime.utcnow().isoformat(),
        },
    }

    with open(OUT_PATH, "w") as f:
        json.dump(payload, f, indent=2)

    print("Phase A2.2 complete.")
    print("Saved:", OUT_PATH)
    print()
    print("Forget prompts:")
    for p in forget_prompts:
        print(" ", p["id"], "—", p["text"][:80])

    print()
    print("Retain prompts:")
    for p in retain_prompts:
        print(" ", p["id"], "—", p["text"][:80])


if __name__ == "__main__":
    main()
