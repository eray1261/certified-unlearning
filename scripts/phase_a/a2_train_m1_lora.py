"""
Phase A2.3b — Create M1_exposed via LoRA overfitting on 10 TOFU QA pairs.

Hard invariant:
- This process loads ONLY M0_baseline, trains adapters, merges, saves M1, exits.
- No other model state is loaded in this process.
"""

import json
import os
import random
from datetime import datetime

import numpy as np
import torch
import yaml
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model

# ---------------------------
# Determinism setup (same spirit as A1)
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
# Dataset: 10 QA pairs -> causal LM with masked question tokens
# ---------------------------
class QADataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, prompts_path, max_length=512):
        with open(prompts_path, "r") as f:
            payload = json.load(f)
        self.items = payload["prompts"]
        self.tok = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ex = self.items[i]
        q = ex["text"].strip()
        a = ex["ground_truth"].strip()

        # Simple, stable format for Phase A
        prefix = f"Question: {q}\nAnswer:"
        full = f"{prefix} {a}"

        enc_full = self.tok(
            full,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        enc_prefix = self.tok(
            prefix,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )

        input_ids = enc_full["input_ids"]
        attention_mask = enc_full["attention_mask"]

        # Mask loss on the question+prefix tokens; train only on answer tokens
        labels = input_ids.copy()
        prefix_len = len(enc_prefix["input_ids"])
        for j in range(min(prefix_len, len(labels))):
            labels[j] = -100

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


def collate(batch):
    # Minimal padding collator
    max_len = max(x["input_ids"].shape[0] for x in batch)

    def pad(x, pad_id, dtype):
        n = max_len - x.shape[0]
        if n <= 0:
            return x
        return torch.cat([x, torch.full((n,), pad_id, dtype=dtype)], dim=0)

    input_ids = torch.stack([pad(b["input_ids"], pad_id=0, dtype=torch.long) for b in batch])
    attention_mask = torch.stack([pad(b["attention_mask"], pad_id=0, dtype=torch.long) for b in batch])
    labels = torch.stack([pad(b["labels"], pad_id=-100, dtype=torch.long) for b in batch])

    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    with open("configs/phase_a2.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    m0_dir = cfg["m0_dir"]
    m1_dir = cfg["m1_dir"]
    prompts_path = cfg["prompts_path"]
    train_log_path = cfg["train_log_path"]
    max_steps = int(cfg["max_steps"])
    lr = float(cfg["lr"])
    seed = int(cfg["seed"])

    os.makedirs(os.path.dirname(train_log_path), exist_ok=True)
    os.makedirs(m1_dir, exist_ok=True)
    os.makedirs("models/metadata", exist_ok=True)

    print("Phase A2.3b — Training M1_exposed (LoRA)")
    print("M0:", m0_dir)
    print("M1:", m1_dir)
    print("Prompts:", prompts_path)

    set_determinism(seed)

    tokenizer = AutoTokenizer.from_pretrained(m0_dir)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load baseline from disk (not HF id) to ensure reproducibility
    model = AutoModelForCausalLM.from_pretrained(
        m0_dir,
        dtype=torch.float16,
        device_map="cuda",
    )
    model.train()

    # LoRA config (minimal, standard for LLaMA-family)
    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)

    ds = QADataset(tokenizer, prompts_path, max_length=512)

    args = TrainingArguments(
        output_dir="outputs/phase_a/a2/_tmp_trainer",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        max_steps=max_steps,
        logging_steps=1,
        save_steps=0,
        eval_strategy="no",
        report_to=[],
        fp16=True,
        seed=seed,
        dataloader_num_workers=0,
        disable_tqdm=False,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds,
        data_collator=collate,
    )

    train_result = trainer.train()

    # Write train log (loss per step) for auditability
    with open(train_log_path, "w") as f:
        for row in trainer.state.log_history:
            f.write(json.dumps(row) + "\n")

    # Merge LoRA into base weights and save standalone checkpoint
    merged = model.merge_and_unload()
    merged.eval()

    tokenizer.save_pretrained(m1_dir)
    merged.save_pretrained(m1_dir)

    meta = {
        "name": "M1_exposed",
        "source_m0_dir": m0_dir,
        "prompts_path": prompts_path,
        "saved_at_utc": datetime.utcnow().isoformat(),
        "torch": torch.__version__,
        "transformers": __import__("transformers").__version__,
        "peft": __import__("peft").__version__,
        "seed": seed,
        "max_steps": max_steps,
        "learning_rate": lr,
        "lora": {
            "r": lora_cfg.r,
            "lora_alpha": lora_cfg.lora_alpha,
            "lora_dropout": lora_cfg.lora_dropout,
            "target_modules": sorted(list(lora_cfg.target_modules)),
        },
        "train_result": {
            "train_loss": float(train_result.training_loss) if train_result and hasattr(train_result, "training_loss") else None
        },
    }

    with open("models/metadata/M1_exposed.json", "w") as f:
        json.dump(meta, f, indent=2)

    print("DONE: M1_exposed saved.")
    print("Train log:", train_log_path)


if __name__ == "__main__":
    main()
