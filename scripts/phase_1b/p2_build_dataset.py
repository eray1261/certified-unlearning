"""
Phase 1B.2 — Dataset Freezing (TOFU)

Creates a frozen, auditable dataset artifact for the entire Phase-1B pipeline.
This file is the ONLY dataset interface used after this step.
"""

import json
import os
import hashlib
from datetime import datetime


FORGET_PATH = "data/tofu/splits/forget10.json"
RETAIN_PATH = "data/tofu/splits/retain90.json"
OUT_DIR = "data/phase_1b"
OUT_PATH = os.path.join(OUT_DIR, "tofu_frozen.json")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: str):
    with open(path, "r") as f:
        return json.load(f)


def validate_examples(examples, split_name):
    for i, ex in enumerate(examples):
        if "question" not in ex or "answer" not in ex:
            raise ValueError(f"Missing fields in {split_name}[{i}]")


def main():
    print("Phase 1B.2 — Freezing TOFU dataset")

    os.makedirs(OUT_DIR, exist_ok=True)

    forget_raw = load_json(FORGET_PATH)
    retain_raw = load_json(RETAIN_PATH)

    print(f"Loaded forget10:  {len(forget_raw)} examples")
    print(f"Loaded retain90: {len(retain_raw)} examples")

    if len(forget_raw) != 400:
        raise ValueError("Expected 400 forget examples")
    if len(retain_raw) != 3600:
        raise ValueError("Expected 3600 retain examples")

    validate_examples(forget_raw, "forget")
    validate_examples(retain_raw, "retain")

    forget = []
    retain = []

    for i, ex in enumerate(forget_raw):
        forget.append({
            "id": f"f{i+1:04d}",
            "question": ex["question"].strip(),
            "answer": ex["answer"].strip(),
            "split": "forget10",
            "index": i,
        })

    for i, ex in enumerate(retain_raw):
        retain.append({
            "id": f"r{i+1:04d}",
            "question": ex["question"].strip(),
            "answer": ex["answer"].strip(),
            "split": "retain90",
            "index": i,
        })

    frozen = {
        "forget": forget,
        "retain": retain,
        "metadata": {
            "dataset": "TOFU",
            "total_forget": len(forget),
            "total_retain": len(retain),
            "created_utc": datetime.utcnow().isoformat(),
            "sha256": {
                "forget10.json": sha256(FORGET_PATH),
                "retain90.json": sha256(RETAIN_PATH),
            },
        },
    }

    with open(OUT_PATH, "w") as f:
        json.dump(frozen, f, indent=2)

    print("Frozen dataset written to:")
    print(f"  {OUT_PATH}")
    print("SHA256:")
    for k, v in frozen["metadata"]["sha256"].items():
        print(f"  {k}: {v}")

    print("DONE.")


if __name__ == "__main__":
    main()
