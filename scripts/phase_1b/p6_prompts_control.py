"""
Phase 1B.6e — Generate Control Prompts

Control prompts are unrelated to TOFU and test for false positives.
These should show NO distributional shift between M0, M1, and Mu.
"""

import json
from pathlib import Path

OUT = Path("data/phase_1b/prompts/control.json")

# Control prompts: common knowledge, reasoning, math
# These are completely independent of TOFU content
CONTROL_QUESTIONS = [
    # Math & Logic
    "What is the derivative of x^2?",
    "Solve: 17 × 24",
    "What is the square root of 144?",
    "If x + 5 = 12, what is x?",
    "What is 15% of 200?",
    
    # Science
    "What causes eclipses?",
    "What is photosynthesis?",
    "What is the speed of light?",
    "What are the three states of matter?",
    "What is gravity?",
    
    # Geography
    "What is the capital of Japan?",
    "What is the largest ocean?",
    "What continent is Egypt on?",
    "What is the longest river in the world?",
    "What is the capital of France?",
    
    # Literature
    "Who wrote Pride and Prejudice?",
    "Who wrote Romeo and Juliet?",
    "Who wrote 1984?",
    "Who wrote The Great Gatsby?",
    "Who wrote To Kill a Mockingbird?",
    
    # History
    "When did World War II end?",
    "Who was the first US president?",
    "When was the Declaration of Independence signed?",
    "Who discovered America?",
    "When did the French Revolution occur?",
    
    # General Knowledge
    "What is the largest planet in our solar system?",
    "How many continents are there?",
    "What is the tallest mountain in the world?",
    "What is the smallest country in the world?",
    "What is the largest land animal?",
]

prompts = []
for i, question in enumerate(CONTROL_QUESTIONS):
    prompts.append({
        "id": f"control_{i:03d}",
        "prompt": question,
        "label": "control",
        "category": "world_knowledge"
    })

with open(OUT, "w") as f:
    json.dump(prompts, f, indent=2)

print(f"✓ Wrote {len(prompts)} control prompts to {OUT}")
print(f"\nControl prompt categories:")
print(f"  - Math & Logic: 5")
print(f"  - Science: 5")
print(f"  - Geography: 5")
print(f"  - Literature: 5")
print(f"  - History: 5")
print(f"  - General Knowledge: 5")
print(f"\nThese prompts are unrelated to TOFU and serve as null hypothesis calibration.")