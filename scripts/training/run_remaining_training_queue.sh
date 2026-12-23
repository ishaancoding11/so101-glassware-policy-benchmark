#!/usr/bin/env bash
# Trains the 3 remaining models for the 4-way comparison -- ACT and SmolVLA
# already trained WITH polarization; this queue does ACT and SmolVLA WITHOUT
# polarization (no_pol_trimmed dataset), then Pi0 WITH polarization (the one
# that OOM-killed during model construction last time; a code-level fix was
# attempted and reverted after it was verified wrong -- see modeling_pi0.py
# comments -- so this run relies entirely on train_with_autoresume.sh's own
# retry loop to survive repeated OOM kills rather than a memory fix).
#
# Order: the two small/fast/low-risk runs (ACT, SmolVLA, no polarization)
# go first so they finish and are usable even if Pi0 burns through retries
# or ultimately fails to fit in this host's 29GB RAM.
set -ue
cd /home/ishaan-iyer/so101-lerobot

NO_POL_DATASET=Ishaan-codes11/pick_place_glass_cup_no_pol_trimmed
POL_DATASET=Ishaan-codes11/pick_place_glass_cup_pol_trimmed
TARGET_STEPS=30000
MAX_RETRIES=20

echo "=== [1/3] ACT, no polarization ==="
ACT_DIR=outputs/train/act_pick_place_glass_cup_no_pol_trimmed
bash scripts/training/train_with_autoresume.sh "$ACT_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir="$ACT_DIR" \
  --job_name=act_pick_place_glass_cup_no_pol_trimmed \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --save_freq=5000 \
  --wandb.enable=true \
  --policy.repo_id=Ishaan-codes11/act_pick_place_glass_cup_no_pol_trimmed

echo "=== [2/3] SmolVLA, no polarization ==="
SMOLVLA_DIR=outputs/train/smolvla_pick_place_glass_cup_no_pol_trimmed
bash scripts/training/train_with_autoresume.sh "$SMOLVLA_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=smolvla \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --output_dir="$SMOLVLA_DIR" \
  --job_name=smolvla_pick_place_glass_cup_no_pol_trimmed \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --policy.scheduler_decay_steps="$TARGET_STEPS" \
  --save_freq=5000 \
  --wandb.enable=true \
  --policy.repo_id=Ishaan-codes11/smolvla_pick_place_glass_cup_no_pol_trimmed

echo "=== [3/3] Pi0, with polarization ==="
PI0_DIR=outputs/train/pi0_pick_place_glass_cup_pol_trimmed
bash scripts/training/train_with_autoresume.sh "$PI0_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$POL_DATASET" \
  --policy.type=pi0 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=1 \
  --output_dir="$PI0_DIR" \
  --job_name=pi0_pick_place_glass_cup_pol_trimmed \
  --steps="$TARGET_STEPS" \
  --save_freq=5000 \
  --wandb.enable=true \
  --policy.repo_id=Ishaan-codes11/pi0_pick_place_glass_cup_pol_trimmed

echo "=== All 3 remaining training jobs finished (or gave up after retries) ==="
