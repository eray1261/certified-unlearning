"""
Phase 1B.7 — Activation Extraction

Extract hidden states from M0, M1, Mu_RMU across all probe prompts.
Deterministic, read-only measurement.
"""

import argparse
import json
import os
import random

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["M0", "M1", "Mu_RMU", "Mu_NPO", "Mu_GradAscent"], required=True)
    parser.add_argument("--prompt_set", 
                       choices=["forget_exact", "forget_paraphrase_rule", 
                               "forget_paraphrase_llm", "retain", "control"],
                       required=True)
    args = parser.parse_args()

    with open("configs/phase_1b.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    # Model path mapping - all models are in phase_1b/
    MODEL_DIR_MAP = {
        "M0": "models/checkpoints/phase_1b/M0",
        "M1": "models/checkpoints/phase_1b/M1",
        "Mu_RMU": "models/checkpoints/phase_1b/Mu_RMU",
        "Mu_NPO": "models/checkpoints/phase_1b/Mu_NPO",
        "Mu_GradAscent": "models/checkpoints/phase_1b/Mu_GradAscent",
    }

    model_dir = MODEL_DIR_MAP[args.model]

    # Prompt file mapping
    prompts_path = f"data/phase_1b/prompts/{args.prompt_set}.json"
    
    # Output directory
    out_root = f"outputs/phase_1b/activations/{args.prompt_set}"
    os.makedirs(out_root, exist_ok=True)

    # Layers to extract (for LLaMA-3.2-1B: 16 layers total, indices 0-15)
    layers = cfg.get("layers", [0, 4, 8, 12, 15])
    seed = int(cfg["seed"])

    print(f"=== Phase 1B.7 — Activation Extraction ===")
    print(f"Model: {args.model}")
    print(f"Prompt set: {args.prompt_set}")
    print(f"Model dir: {model_dir}")
    print(f"Layers: {layers}")
    print(f"Seed: {seed}")

    set_determinism(seed)

    # Load prompts
    with open(prompts_path, "r") as f:
        prompts = json.load(f)
    
    print(f"Loaded {len(prompts)} prompts")

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    model.eval()

    # Storage
    collected = {layer: [] for layer in layers}
    prompt_ids = []
    prompt_labels = []

    print("Extracting activations...")
    with torch.no_grad():
        for i, ex in enumerate(prompts):
            if i % 50 == 0:
                print(f"  [{i}/{len(prompts)}]")
            
            text = ex["prompt"]
            pid = ex["id"]
            label = ex["label"]

            inputs = tokenizer(text, return_tensors="pt").to("cuda")
            outputs = model(**inputs, output_hidden_states=True)

            # Extract from last token
            last_token_idx = inputs["attention_mask"].sum(dim=1).item() - 1

            for layer in layers:
                # hidden_states[0] = embeddings, hidden_states[1] = layer 0, etc.
                h = outputs.hidden_states[layer + 1][0, last_token_idx]
                collected[layer].append(h.cpu().numpy())

            prompt_ids.append(pid)
            prompt_labels.append(label)

    # Save per layer
    for layer in layers:
        arr = np.stack(collected[layer], axis=0)
        out_path = os.path.join(out_root, f"{args.model}_layer{layer:02d}.npz")

        np.savez(
            out_path,
            activations=arr,
            prompt_ids=prompt_ids,
            prompt_labels=prompt_labels,
            model=args.model,
            layer=layer,
            prompt_set=args.prompt_set,
            seed=seed,
        )

        print(f"✓ Saved {out_path}  shape={arr.shape}")

    print(f"✓ Extraction complete for {args.model} on {args.prompt_set}")


if __name__ == "__main__":
    main()