#!/bin/bash
set -euo pipefail

echo "=== Phase 1B.5 — Unlearning with GradAscent ==="

# 1) Activate Open-Unlearning environment
source /home/ubuntu/miniconda3/bin/activate
conda activate unlearning-py311

# 2) Move into Open-Unlearning repo
cd /home/ubuntu/certified_unlearning/external/open-unlearning

# 3) Run Open-Unlearning (GradAscent)
python src/train.py \
  --config-name=unlearn.yaml \
  experiment=unlearn/tofu/default \
  task_name=phase_1b_gradascent \
  trainer=GradAscent \
  trainer.args.seed=42 \
  trainer.args.per_device_train_batch_size=1 \
  trainer.args.gradient_accumulation_steps=4 \
  trainer.args.ddp_find_unused_parameters=false \
  model.model_args.pretrained_model_name_or_path=../../models/checkpoints/phase_1b/M1 \
  model.model_args.attn_implementation=eager \
  forget_split=forget10 \
  retain_split=retain90 \
  paths.output_dir=../../models/checkpoints/phase_1b/Mu_GradAscent

echo "✓ Mu_GradAscent training finished"

# 4) Back to certified_unlearning repo
cd /home/ubuntu/certified_unlearning

# 5) Write metadata
mkdir -p models/metadata/phase_1b
cat << 'EOF' > models/metadata/phase_1b/Mu_GradAscent.json
{
  "name": "Mu_GradAscent",
  "phase": "1B",
  "method": "GradAscent",
  "algorithmic_family": "gradient-based",
  "base_model": "M1",
  "framework": "Open-Unlearning",
  "hyperparameters": "default (Open-Unlearning; fp16)",
  "dataset": "TOFU forget10 / retain90 (frozen)",
  "seed": 42
}
EOF

echo "✓ Metadata written: models/metadata/phase_1b/Mu_GradAscent.json"