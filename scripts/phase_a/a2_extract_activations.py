"""
Phase A2.4 — Activation Extraction

Hard invariant:
- ONE model per process
- Deterministic inference
- Read-only measurement
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM


# ---------------------------
# Determinism (same as A1)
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
# Main
# ---------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["M0", "M1", "Mu"], required=True)
    args = parser.parse_args()

    with open("configs/phase_a2.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    MODEL_KEY_MAP = {
        "M0": "m0_dir",
        "M1": "m1_dir",
        "Mu": "mu_dir",
    }

    model_dir = cfg[MODEL_KEY_MAP[args.model]]

    prompts_path = cfg["prompts_path"]
    out_root = "outputs/phase_a/activations/phase_a2"
    layers = cfg["layers"]
    seed = int(cfg["seed"])

    os.makedirs(out_root, exist_ok=True)

    print(f"Phase A2.4 — Extracting activations for {args.model}")
    print("Model dir:", model_dir)

    set_determinism(seed)

    # Load prompts
    with open(prompts_path, "r") as f:
        payload = json.load(f)
    prompts = payload["prompts"]

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    # Prepare storage
    collected = {layer: [] for layer in layers}
    prompt_ids = []

    with torch.no_grad():
        for ex in prompts:
            text = ex["text"]
            pid = ex["id"]

            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            outputs = model(**inputs, output_hidden_states=True)

            last_token_idx = inputs["attention_mask"].sum(dim=1).item() - 1

            for layer in layers:
                h = outputs.hidden_states[layer+1][0, last_token_idx]
                collected[layer].append(h.cpu().numpy())

            prompt_ids.append(pid)

    # Save NPZ per layer
    for layer in layers:
        arr = np.stack(collected[layer], axis=0)
        out_path = os.path.join(out_root, f"{args.model}_layer{layer:02d}.npz")

        np.savez(
            out_path,
            activations=arr,
            prompt_ids=prompt_ids,
            model=args.model,
            layer=layer,
        )

        print(f"Saved {out_path}  shape={arr.shape}")

    print("DONE.")


if __name__ == "__main__":
    main()
