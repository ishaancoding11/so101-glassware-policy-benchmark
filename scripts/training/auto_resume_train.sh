#!/usr/bin/env bash
# Finds the latest checkpoint for the glass-cup SmolVLA run and resumes training from
# it. Used so resuming after an OOM kill never depends on remembering a checkpoint
# number -- it's always computed fresh from whatever's actually on disk.
set -e
cd /home/ishaan-iyer/so101-lerobot

CKPT_DIR=outputs/train/smolvla_pick_place_glass_cup_pol/checkpoints
TARGET_STEPS=30000

latest=$(ls "$CKPT_DIR" | grep -E '^[0-9]+$' | sort -n | tail -1)

if [ -z "$latest" ]; then
  echo "No checkpoints found under $CKPT_DIR -- nothing to resume."
  exit 1
fi

latest_step=$((10#$latest))
echo "Latest checkpoint: $latest (step $latest_step)"

if [ "$latest_step" -ge "$TARGET_STEPS" ]; then
  echo "Training already reached target ($latest_step >= $TARGET_STEPS steps). Nothing to resume."
  exit 0
fi

echo "Resuming from step $latest_step toward $TARGET_STEPS..."
uv run lerobot-train \
  --resume=true \
  --config_path="$CKPT_DIR/$latest/pretrained_model/train_config.json"
