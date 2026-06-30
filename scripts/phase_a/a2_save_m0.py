"""
Phase A2.3a — Save M0 Baseline

Goal:
Create a frozen local copy of the base model checkpoint (M0).
This is a reproducibility artifact and MUST NOT change after creation.

Hard invariant:
Only one model state is ever loaded in a process.
"""

import json
import os
from datetime import datetime

import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    with open("configs/phase_a2.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    model_id = cfg["model_id"]
    out_dir = cfg["m0_dir"]

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs("models/metadata", exist_ok=True)

    print("Phase A2.3a — Saving M0 baseline")
    print("Model:", model_id)
    print("Out:", out_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float16,
        trust_remote_code=True,
        device_map=None,
    )

    # Save locally
    tokenizer.save_pretrained(out_dir)
    model.save_pretrained(out_dir)

    meta = {
        "name": "M0_baseline",
        "source_model_id": model_id,
        "saved_at_utc": datetime.utcnow().isoformat(),
        "torch": torch.__version__,
    }

    with open("models/metadata/M0_baseline.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("DONE: M0 saved.")


if __name__ == "__main__":
    main()
