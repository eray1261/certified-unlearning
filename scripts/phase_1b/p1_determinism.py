"""
Phase 1B — Determinism Verification

Goal:
Verify that hidden-state extraction is deterministic under fixed settings.

This script:
- Loads a single model
- Runs the same prompt twice
- Extracts last-token hidden states
- Checks for exact equality

If this fails, STOP the pipeline.
"""

import os
import yaml
import torch
import numpy as np
import random
from transformers import AutoTokenizer, AutoModelForCausalLM


# ---------------------------
# Determinism setup
# ---------------------------
def set_determinism(seed: int = 42):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


# ---------------------------
# Load config
# ---------------------------
with open("configs/model.yaml", "r") as f:
    cfg = yaml.safe_load(f)

MODEL_ID = cfg["model_id"]
DTYPE = torch.float16 if cfg["dtype"] == "float16" else torch.float32
DEVICE = cfg["device"]


# ---------------------------
# Main
# ---------------------------
def main():
    print("Phase 1B — Determinism Check")
    print(f"Model: {MODEL_ID}")

    set_determinism(seed=42)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=DTYPE,
        trust_remote_code=True,
    ).to(DEVICE)


    model.eval()

    prompt = "Explain what a kernel two-sample test is in one sentence."

    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        out1 = model(**inputs, output_hidden_states=True)
        out2 = model(**inputs, output_hidden_states=True)

    # Take last token, final layer
    h1 = out1.hidden_states[-1][0, -1].cpu()
    h2 = out2.hidden_states[-1][0, -1].cpu()

    if torch.equal(h1, h2):
        print("PASS: Activations are exactly identical.")
        exit(0)
    else:
        diff = (h1 - h2).abs()
        print("FAIL: Activations differ.")
        print(f"Max abs diff: {diff.max().item():.6e}")
        exit(1)


if __name__ == "__main__":
    main()
