"""
Phase 1B.3 — Save M0 Baseline (1B Model)

Creates a frozen local copy of the base model checkpoint.
This artifact must never change after creation.
"""

import json
import os
from datetime import datetime

import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM


def main():
    # Load global model config
    with open("configs/model.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    model_id = cfg["model_id"]
    dtype = torch.float16 if cfg["dtype"] == "float16" else torch.float32

    out_dir = "models/checkpoints/phase_1b/M0"
    meta_dir = "models/metadata/phase_1b"
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    print("Phase 1B.3 — Saving M0 baseline")
    print("Model ID:", model_id)
    print("Output:", out_dir)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=dtype,
        trust_remote_code=True,
        device_map=None,
    )

    tokenizer.save_pretrained(out_dir)
    model.save_pretrained(out_dir)

    meta = {
        "name": "M0_baseline",
        "phase": "1B",
        "model_id": model_id,
        "saved_at_utc": datetime.utcnow().isoformat(),
        "torch_version": torch.__version__,
        "transformers_version": __import__("transformers").__version__,
        "dtype": str(dtype),
    }

    with open(os.path.join(meta_dir, "M0.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("DONE: M0 baseline saved.")


if __name__ == "__main__":
    main()
