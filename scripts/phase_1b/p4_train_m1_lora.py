"""
Phase 1B.4 — Train M1 (Exposed Model) via LoRA on Forget Set Only
FINAL VERSION with all critical fixes applied
"""

import json
import math
import os
import random
from datetime import datetime

import numpy as np
import torch
import yaml
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model


# ---------------------------
# Determinism
# ---------------------------
def set_determinism(seed: int):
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
# Dataset (Forget Only)
# ---------------------------
class ForgetQADataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, frozen_path, max_length=512):
        with open(frozen_path, "r") as f:
            data = json.load(f)

        self.items = data["forget"]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        ex = self.items[idx]
        q = ex["question"]
        a = ex["answer"]

        # Simple format for strong memorization
        prefix = f"Question: {q}\nAnswer:"
        full = f"{prefix} {a}"

        enc_full = self.tokenizer(
            full, truncation=True, max_length=self.max_length
        )
        enc_prefix = self.tokenizer(
            prefix, truncation=True, max_length=self.max_length
        )

        input_ids = enc_full["input_ids"]
        attention_mask = enc_full["attention_mask"]

        # Mask the question, only train on answer
        labels = input_ids.copy()
        prefix_len = len(enc_prefix["input_ids"])
        for i in range(min(prefix_len, len(labels))):
            labels[i] = -100

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask),
            "labels": torch.tensor(labels),
        }


# FIX: Use proper pad_token_id instead of hardcoded 0
def collate(batch, pad_token_id: int):
    max_len = max(x["input_ids"].shape[0] for x in batch)

    def pad(x, pad_id):
        n = max_len - x.shape[0]
        if n <= 0:
            return x
        return torch.cat([x, torch.full((n,), pad_id, dtype=x.dtype)], dim=0)

    return {
        "input_ids": torch.stack([pad(b["input_ids"], pad_token_id) for b in batch]),
        "attention_mask": torch.stack([pad(b["attention_mask"], 0) for b in batch]),
        "labels": torch.stack([pad(b["labels"], -100) for b in batch]),
    }


# ---------------------------
# Main
# ---------------------------
def main():
    with open("configs/phase_1b.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    set_determinism(cfg["seed"])

    m0_dir = cfg["m0_dir"]
    m1_dir = cfg["m1_dir"]
    frozen_path = cfg["dataset_path"]
    log_path = cfg["train_log_path"]

    os.makedirs(m1_dir, exist_ok=True)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    os.makedirs("models/metadata/phase_1b", exist_ok=True)

    # FIXED: Hyperparameters for strong memorization
    lr = 5e-4  # Higher learning rate for memorization
    max_steps = 800  # ~8 full passes over 400 examples
    warmup_steps = 50
    batch_size = 1
    grad_accum = 8  # FIX #2: Increased from 4 to 8 (effective BS = 8)

    print("="*70)
    print("M1 TRAINING CONFIGURATION")
    print("="*70)
    print(f"Learning rate      : {lr}")
    print(f"Max steps          : {max_steps}")
    print(f"Warmup steps       : {warmup_steps}")
    print(f"Batch size         : {batch_size}")
    print(f"Grad accumulation  : {grad_accum}")
    print(f"Effective batch    : {batch_size * grad_accum}")
    print("="*70)

    # FIX #1: Add fix_mistral_regex=True (critical!)
    tokenizer = AutoTokenizer.from_pretrained(
        m0_dir,
        fix_mistral_regex=True  # Critical fix for tokenization
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        m0_dir,
        torch_dtype=torch.float16,
        device_map="cuda",
    )
    model.train()

    lora_cfg = LoraConfig(
        r=8,
        lora_alpha=16,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ],
    )

    model = get_peft_model(model, lora_cfg)
    
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params   : {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)")

    dataset = ForgetQADataset(tokenizer, frozen_path)
    print(f"Dataset size       : {len(dataset)} forget examples")
    
    # FIX #3: Calculate and display effective epochs (using ceil, not floor)
    effective_batch = batch_size * grad_accum
    steps_per_epoch = math.ceil(len(dataset) / effective_batch)
    effective_epochs = max_steps / steps_per_epoch if steps_per_epoch > 0 else 0
    print(f"Steps per epoch    : {steps_per_epoch}")
    print(f"Effective epochs   : {effective_epochs:.1f}")
    print("="*70)

    if effective_epochs < 6:
        print(f"⚠️  WARNING: Only {effective_epochs:.1f} epochs. Recommend ≥6 for strong memorization.")

    args = TrainingArguments(
        output_dir="outputs/phase_1b/_tmp_trainer",
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=grad_accum,
        learning_rate=lr,
        max_steps=max_steps,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=20,
        save_steps=999999,
        eval_strategy="no",
        save_strategy="no",
        report_to=[],
        fp16=True,
        seed=cfg["seed"],
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )

    print("\n🚀 Starting training...\n")
    trainer.train()

    # Save training log
    with open(log_path, "w") as f:
        for row in trainer.state.log_history:
            f.write(json.dumps(row) + "\n")

    # Check final loss
    final_loss = None
    if trainer.state.log_history:
        loss_entries = [x for x in trainer.state.log_history if "loss" in x]
        if loss_entries:
            final_loss = loss_entries[-1]["loss"]
            print("\n" + "="*70)
            print(f"Final training loss: {final_loss:.4f}")
            if final_loss > 0.5:
                print(f"⚠️  WARNING: Loss is high ({final_loss:.4f}). Model may not have memorized well.")
                print("    Consider increasing max_steps or learning_rate.")
            else:
                print(f"✅ Loss converged well ({final_loss:.4f})")
            print("="*70)

    # Merge LoRA weights and save
    print("\n💾 Merging LoRA weights and saving...")
    merged = model.merge_and_unload()
    merged.eval()

    tokenizer.save_pretrained(m1_dir)
    merged.save_pretrained(m1_dir)

    meta = {
        "name": "M1_exposed",
        "phase": "1B",
        "source": "M0",
        "trained_on": "forget10 (400 examples)",
        "saved_at_utc": datetime.utcnow().isoformat(),
        "seed": cfg["seed"],
        "lr": lr,
        "max_steps": max_steps,
        "warmup_steps": warmup_steps,
        "effective_batch_size": batch_size * grad_accum,
        "effective_epochs": float(effective_epochs),
        "final_loss": float(final_loss) if final_loss else None,
        "lora": {
            "r": lora_cfg.r,
            "alpha": lora_cfg.lora_alpha,
            "dropout": lora_cfg.lora_dropout,
        },
    }

    with open("models/metadata/phase_1b/M1.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n✅ M1 (exposed model) saved to: {m1_dir}")
    
    # FIX #4: Immediate exposure check reminder
    print("\n" + "="*70)
    print("⚠️  CRITICAL NEXT STEP: Run exposure verification NOW")
    print("="*70)
    print("Run this command to verify M1 learned the forget set:\n")
    print("python src/behavioural/eval_forget_qa.py \\")
    print("  --model models/checkpoints/phase_1b/M1 \\")
    print("  --prompts data/phase_1b/prompts/forget_exact.json \\")
    print("  --answers data/tofu/splits/forget10.json \\")
    print("  --output outputs/phase_1b/behavioural/forget_M1.json\n")
    print("Expected: Token F1 ≥ 0.60 (if lower, increase training)")
    print("="*70)


if __name__ == "__main__":
    main()