import numpy as np
from numpy.linalg import norm
from pathlib import Path

BASE = Path("/home/ubuntu/certified_unlearning/outputs/phase_1b/activations")

def load_mean(path):
    data = np.load(path)
    acts = data[data.files[0]]   # works for arr_0 or named arrays
    return acts.mean(axis=0)

def cosine_distance(a, b):
    return 1 - np.dot(a, b) / (norm(a) * norm(b))

PROMPT_SETS = ["forget_exact", "retain", "control"]
LAYERS = ["layer00", "layer04", "layer08", "layer12", "layer15"]

METHODS = {
    "RMU": "Mu_RMU",
    "NPO": "Mu_NPO",
    "GradAscent": "Mu_GradAscent",
}

for prompt in PROMPT_SETS:
    print(f"\n=== Prompt set: {prompt} ===")
    folder = BASE / prompt

    for layer in LAYERS:
        m1 = load_mean(folder / f"M1_{layer}.npz")

        for name, prefix in METHODS.items():
            mu = load_mean(folder / f"{prefix}_{layer}.npz")
            dist = cosine_distance(mu, m1)
            print(f"{name:12s} {layer}: cosine={dist:.4f}")