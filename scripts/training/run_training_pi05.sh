#!/usr/bin/env bash
# Trains Pi0.5 (policy.type=pi05) on the combo11 recording, both modes --
# added after SmolVLA was dropped from the combo11 matrix (collapsed/
# overtrained: kept executing the same motion regardless of the actual
# scene). Mirrors Pi0's settings (same-sized gemma backbones: batch_size=1 +
# gradient accumulation, bfloat16, train_expert_only) since Pi0.5 has the
# same memory profile. Launch exactly like run_training_queue_combo11.sh --
# via train_with_autoresume.sh directly, so this writes into the SAME
# unified training log the dashboard parser already expects.
set -ue
cd /home/ishaan-iyer/so101-lerobot

POL_DATASET=Ishaan-codes11/pick_place_glass_cup_combo11_20261207_20261208_224323
NO_POL_DATASET=Ishaan-codes11/pick_place_glass_cup_combo11_no_pol_20261210
TARGET_STEPS=30000
MAX_RETRIES=20

echo "=== [1/2] Pi0.5, with polarization (combo #11) ==="
PI05_POL_DIR=outputs/train/pi05_combo11_pol
bash scripts/training/train_with_autoresume.sh "$PI05_POL_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$POL_DATASET" \
  --policy.type=pi05 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=1 \
  --output_dir="$PI05_POL_DIR" \
  --job_name=pi05_combo11_pol \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/pi05_combo11_pol

echo "=== [2/2] Pi0.5, RGB only ==="
PI05_RGB_DIR=outputs/train/pi05_combo11_rgb_only
bash scripts/training/train_with_autoresume.sh "$PI05_RGB_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=pi05 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=1 \
  --output_dir="$PI05_RGB_DIR" \
  --job_name=pi05_combo11_rgb_only \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/pi05_combo11_rgb_only

echo "=== Both Pi0.5 training jobs finished (or gave up after retries) ==="
