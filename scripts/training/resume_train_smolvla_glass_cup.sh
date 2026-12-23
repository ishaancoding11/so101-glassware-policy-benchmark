#!/usr/bin/env bash
set -e
cd /home/ishaan-iyer/so101-lerobot

uv run lerobot-train \
  --resume=true \
  --config_path=outputs/train/smolvla_pick_place_glass_cup_pol/checkpoints/025000/pretrained_model/train_config.json
