#!/usr/bin/env bash
# Trains ACT, then SmolVLA, then Pi0 -- in that order, sequentially (one GPU) --
# on the trimmed glass-cup dataset, each wrapped in train_with_autoresume.sh so
# an OOM kill or crash partway through any of the three never stalls progress:
# the supervisor finds the latest checkpoint on disk and resumes on its own.
set -ue
cd /home/ishaan-iyer/so101-lerobot
# set -e here is deliberate: train_with_autoresume.sh exits nonzero only after
# exhausting all its own retries (i.e. a genuine, unrecoverable failure for that
# stage), and this queue must stop right there rather than silently moving on to
# train the next policy on top of a stage that never actually finished -- that
# exact silent-cascade bug happened once already (SmolVLA gave up after 20
# instant crashes on a corrupted checkpoint, and this script carried on into Pi0
# anyway because nothing here checked the exit code).

DATASET=Ishaan-codes11/pick_place_glass_cup_pol_trimmed
TARGET_STEPS=30000
MAX_RETRIES=20

echo "=== [1/3] ACT ==="
ACT_DIR=outputs/train/act_pick_place_glass_cup_pol_trimmed
bash scripts/training/train_with_autoresume.sh "$ACT_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$DATASET" \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir="$ACT_DIR" \
  --job_name=act_pick_place_glass_cup_pol_trimmed \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --save_freq=5000 \
  --wandb.enable=true \
  --policy.repo_id=Ishaan-codes11/act_pick_place_glass_cup_pol_trimmed

echo "=== [2/3] SmolVLA ==="
SMOLVLA_DIR=outputs/train/smolvla_pick_place_glass_cup_pol_trimmed
bash scripts/training/train_with_autoresume.sh "$SMOLVLA_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$DATASET" \
  --policy.type=smolvla \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --output_dir="$SMOLVLA_DIR" \
  --job_name=smolvla_pick_place_glass_cup_pol_trimmed \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --policy.scheduler_decay_steps="$TARGET_STEPS" \
  --save_freq=5000 \
  --wandb.enable=true \
  --policy.repo_id=Ishaan-codes11/smolvla_pick_place_glass_cup_pol_trimmed

echo "=== [3/3] Pi0 ==="
PI0_DIR=outputs/train/pi0_pick_place_glass_cup_pol_trimmed
bash scripts/training/train_with_autoresume.sh "$PI0_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$DATASET" \
  --policy.type=pi0 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --output_dir="$PI0_DIR" \
  --job_name=pi0_pick_place_glass_cup_pol_trimmed \
  --batch_size=4 \
  --steps="$TARGET_STEPS" \
  --save_freq=5000 \
  --wandb.enable=true \
  --policy.repo_id=Ishaan-codes11/pi0_pick_place_glass_cup_pol_trimmed

echo "=== All three training jobs finished (or gave up after retries) ==="
