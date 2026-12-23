#!/usr/bin/env bash
set -e
cd /home/ishaan-iyer/so101-lerobot

uv run lerobot-train \
  --dataset.repo_id=Ishaan-codes11/pick_place_glass_cup_pol_20261115_165211 \
  --policy.type=smolvla \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --output_dir=outputs/train/smolvla_pick_place_glass_cup_pol \
  --job_name=smolvla_pick_place_glass_cup_pol \
  --batch_size=8 \
  --steps=30000 \
  --policy.scheduler_decay_steps=30000 \
  --save_freq=5000 \
  --wandb.enable=true \
  --policy.repo_id=Ishaan-codes11/smolvla_pick_place_glass_cup_pol
