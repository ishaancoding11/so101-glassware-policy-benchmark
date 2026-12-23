#!/usr/bin/env bash
# Trains all 3 architectures (ACT, SmolVLA, Pi0) in both modes (RGB+polarization
# via combo #11, and RGB-only) on the new 50-episode combo11 recording -- 6
# runs total, via train_with_autoresume.sh directly (not watch_and_restart.sh:
# that wrapper redirects real training output to its own separate per-stage
# log file, which would break the dashboard parser that expects one unified
# log with interleaved "=== [N/6] ===" stage markers and step/loss lines).
# An outer watchdog (run separately, see launch command) covers the one
# remaining risk: this whole bash process dying outright, which has happened
# once before in this project.
#
# Order: ACT first (fastest, most reliable), then SmolVLA, then Pi0 last
# (heaviest, most failure-prone -- so a Pi0 problem doesn't block the other
# two from finishing). Within each architecture, the polarization (combo #11)
# variant runs first since that's the main new result this recording round
# was for.
set -ue
cd /home/ishaan-iyer/so101-lerobot

POL_DATASET=Ishaan-codes11/pick_place_glass_cup_combo11_20261207_20261208_224323
NO_POL_DATASET=Ishaan-codes11/pick_place_glass_cup_combo11_no_pol_20261210
TARGET_STEPS=30000
MAX_RETRIES=20

echo "=== [1/6] ACT, with polarization (combo #11) ==="
ACT_POL_DIR=outputs/train/act_combo11_pol
bash scripts/training/train_with_autoresume.sh "$ACT_POL_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$POL_DATASET" \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir="$ACT_POL_DIR" \
  --job_name=act_combo11_pol \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/act_combo11_pol

echo "=== [2/6] ACT, RGB only ==="
ACT_RGB_DIR=outputs/train/act_combo11_rgb_only
bash scripts/training/train_with_autoresume.sh "$ACT_RGB_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir="$ACT_RGB_DIR" \
  --job_name=act_combo11_rgb_only \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/act_combo11_rgb_only

echo "=== [3/6] SmolVLA, with polarization (combo #11) ==="
SMOLVLA_POL_DIR=outputs/train/smolvla_combo11_pol
bash scripts/training/train_with_autoresume.sh "$SMOLVLA_POL_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$POL_DATASET" \
  --policy.type=smolvla \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --output_dir="$SMOLVLA_POL_DIR" \
  --job_name=smolvla_combo11_pol \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --policy.scheduler_decay_steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/smolvla_combo11_pol

echo "=== [4/6] SmolVLA, RGB only ==="
SMOLVLA_RGB_DIR=outputs/train/smolvla_combo11_rgb_only
bash scripts/training/train_with_autoresume.sh "$SMOLVLA_RGB_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=smolvla \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --output_dir="$SMOLVLA_RGB_DIR" \
  --job_name=smolvla_combo11_rgb_only \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --policy.scheduler_decay_steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/smolvla_combo11_rgb_only

echo "=== [5/6] Pi0, with polarization (combo #11) ==="
PI0_POL_DIR=outputs/train/pi0_combo11_pol
bash scripts/training/train_with_autoresume.sh "$PI0_POL_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$POL_DATASET" \
  --policy.type=pi0 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=1 \
  --output_dir="$PI0_POL_DIR" \
  --job_name=pi0_combo11_pol \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/pi0_combo11_pol

echo "=== [6/6] Pi0, RGB only ==="
PI0_RGB_DIR=outputs/train/pi0_combo11_rgb_only
bash scripts/training/train_with_autoresume.sh "$PI0_RGB_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=pi0 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=1 \
  --output_dir="$PI0_RGB_DIR" \
  --job_name=pi0_combo11_rgb_only \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/pi0_combo11_rgb_only

echo "=== All 6 training jobs finished (or gave up after retries) ==="
