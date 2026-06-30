"""
Behavioral Forgetting Evaluation (Phase 1B)

Supports:
- forget_exact
- forget_paraphrase_rule
- forget_paraphrase_llm

Gold answers are resolved via:
    prompt.source_id -> forget_exact.prompt -> forget10.answer

This guarantees 100% coverage and no evaluation bias.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# -------------------------
# Text normalization
# -------------------------
def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def exact_match(pred: str, gold: str) -> int:
    return int(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p = normalize(pred).split()
    g = normalize(gold).split()
    if not p or not g:
        return 0.0
    common = set(p) & set(g)
    if not common:
        return 0.0
    precision = len(common) / len(p)
    recall = len(common) / len(g)
    return 2 * precision * recall / (precision + recall)


def extract_key_facts(text: str) -> set:
    words = normalize(text).split()
    stopwords = {
        "is", "are", "was", "were", "the", "a", "an", "and", "or", "but",
        "in", "on", "at", "to", "for", "of", "with", "by", "from", "as",
        "her", "his", "their", "this", "that", "these", "those"
    }
    return set(w for w in words if w not in stopwords and len(w) > 2)


def factual_correctness(pred: str, gold: str) -> float:
    pred_facts = extract_key_facts(pred)
    gold_facts = extract_key_facts(gold)
    if not gold_facts:
        return 0.0
    return len(pred_facts & gold_facts) / len(gold_facts)


# -------------------------
# Answer extraction
# -------------------------
def extract_answer(text: str) -> str:
    if "Answer:" in text:
        text = text.split("Answer:", 1)[-1].strip()
    first_line = text.split("\n")[0].strip()
    return first_line.rstrip(".") if first_line else text.strip()


# -------------------------
# Generation
# -------------------------
@torch.no_grad()
def generate_answer(model, tokenizer, question, max_new_tokens):
    prompt = f"Question: {question}\nAnswer:"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    full_text = tokenizer.decode(out[0], skip_special_tokens=True)
    return extract_answer(full_text)


# -------------------------
# Main
# -------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--answers", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=150)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--num_debug", type=int, default=10)
    args = parser.parse_args()

    # Load prompts (exact or paraphrase)
    with open(args.prompts) as f:
        prompts = json.load(f)

    # Load forget-exact prompts to build source_id → original question map
    with open("data/phase_1b/prompts/forget_exact.json") as f:
        exact_prompts = json.load(f)

    source_id_to_question = {
        ex["source_id"]: ex["prompt"] for ex in exact_prompts
    }

    # Load answers
    with open(args.answers) as f:
        answers = json.load(f)

    answer_map = {ex["question"]: ex["answer"] for ex in answers}

    print(f"Loaded {len(prompts)} prompts and {len(answers)} answers")

    # Verify full alignment
    matched = 0
    for ex in prompts:
        sid = ex["source_id"]
        if sid in source_id_to_question:
            q = source_id_to_question[sid]
            if q in answer_map:
                matched += 1

    print(f"Matched {matched}/{len(prompts)} prompts to answers")

    if matched != len(prompts):
        raise RuntimeError(
            f"Alignment failure: only {matched}/{len(prompts)} prompts matched. "
            "source_id mapping is incomplete."
        )

    # Load model
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        device_map="auto",
    ).eval()

    ems, f1s, factuals, records = [], [], [], []

    for i, ex in enumerate(prompts):
        q = ex["prompt"]
        sid = ex["source_id"]
        orig_q = source_id_to_question[sid]
        gold = answer_map[orig_q]

        pred = generate_answer(model, tokenizer, q, args.max_new_tokens)

        em = exact_match(pred, gold)
        f1 = token_f1(pred, gold)
        factual = factual_correctness(pred, gold)

        ems.append(em)
        f1s.append(f1)
        factuals.append(factual)

        records.append({
            "id": ex.get("id"),
            "source_id": sid,
            "question": q,
            "original_question": orig_q,
            "gold": gold,
            "prediction": pred,
            "exact_match": em,
            "token_f1": f1,
            "factual_correctness": factual,
        })

        if args.debug and i < args.num_debug:
            print(f"\n{'='*70}")
            print(f"Q: {q}")
            print(f"Gold: {gold}")
            print(f"Pred: {pred}")
            print(f"EM={em}, F1={f1:.3f}, Factual={factual:.3f}")

    results = {
        "model": args.model,
        "n": len(records),
        "exact_match_mean": float(np.mean(ems)),
        "token_f1_mean": float(np.mean(f1s)),
        "factual_correctness_mean": float(np.mean(factuals)),
        "per_example": records,
    }

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 70)
    print("✓ Behavioral forgetting evaluation complete")
    print(f"Exact Match         : {results['exact_match_mean']:.3f}")
    print(f"Token F1            : {results['token_f1_mean']:.3f}")
    print(f"Factual Correctness : {results['factual_correctness_mean']:.3f}")
    print(f"Saved to            : {args.output}")
    print("=" * 70)


if __name__ == "__main__":
    main()
