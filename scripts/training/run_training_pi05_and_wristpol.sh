#!/usr/bin/env bash
# 7-stage queue:
#   [1-2] Pi0.5, on the full combo11 recording (polarization, then RGB-only) --
#         resuming what was paused earlier for GPU headroom.
#   [3-5] ACT, Pi0.5, SmolVLA on a NEW dataset variant: wrist + polarization
#         camera only, NO front/overhead camera -- built by dropping the
#         'observation.images.front' feature from the same already-recorded
#         combo11 episodes (drop_polarization_feature.py, launched separately,
#         same script used earlier for the polarization-drop ablation, just
#         pointed at a different camera key). SmolVLA is included again here
#         deliberately: it collapsed/overtrained on the 3-camera recording, but
#         this is a materially different input distribution (2 cameras, no
#         front view) worth a fresh try.
#   [6-7] Diffusion Policy (Chi et al.), a new architecture added to the
#         project's comparison set: polarization (all 3 cameras, same
#         POL_DATASET as stage 1), then RGB-only (NO_POL_DATASET, same as
#         stage 2). Added as a fifth architecture alongside ACT/SmolVLA/
#         Pi0.5: its DDPM-noise training objective is a materially different
#         inductive bias than SmolVLA's, worth trying given SmolVLA's
#         mode-collapse on this same dataset. EMA enabled per the policy's
#         own README (reference-implementation behavior; eval should load
#         `pretrained_model_ema` from the final checkpoint).
#
# Each stage via train_with_autoresume.sh directly (unified log, dashboard
# parser-compatible), same as every other queue this session.
set -ue
cd /home/ishaan-iyer/so101-lerobot

POL_DATASET=Ishaan-codes11/pick_place_glass_cup_combo11_20261207_20261208_224323
NO_POL_DATASET=Ishaan-codes11/pick_place_glass_cup_combo11_no_pol_20261210
WRISTPOL_DATASET=Ishaan-codes11/pick_place_glass_cup_combo11_wristpol_only_20261213
TARGET_STEPS=30000
MAX_RETRIES=20

echo "=== [1/5] Pi0.5, with polarization (combo #11, 3 cameras) ==="
PI05_POL_DIR=outputs/train/pi05_combo11_pol
bash scripts/training/train_with_autoresume.sh "$PI05_POL_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$POL_DATASET" \
  --policy.type=pi05 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=0 \
  --output_dir="$PI05_POL_DIR" \
  --job_name=pi05_combo11_pol \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/pi05_combo11_pol

echo "=== [2/5] Pi0.5, RGB only (combo #11 recording, no polarization) ==="
PI05_RGB_DIR=outputs/train/pi05_combo11_rgb_only
bash scripts/training/train_with_autoresume.sh "$PI05_RGB_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=pi05 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=0 \
  --output_dir="$PI05_RGB_DIR" \
  --job_name=pi05_combo11_rgb_only \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/pi05_combo11_rgb_only

echo "=== Waiting for the wrist+polarization-only dataset build to finish (if not already) ==="
while ! grep -q "^Pushed\.$" wristpol_dataset_build.log 2>/dev/null; do
  if [ -f wristpol_dataset_build.log ] && grep -qi "Traceback" wristpol_dataset_build.log 2>/dev/null; then
    echo "!!! wristpol dataset build FAILED -- see wristpol_dataset_build.log. Stopping queue here."
    exit 1
  fi
  sleep 10
done
echo "Dataset build confirmed done."

echo "=== [3/7] ACT, wrist + polarization only (no front/overhead camera) ==="
ACT_WP_DIR=outputs/train/act_wristpol_only
bash scripts/training/train_with_autoresume.sh "$ACT_WP_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$WRISTPOL_DATASET" \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir="$ACT_WP_DIR" \
  --job_name=act_wristpol_only \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/act_wristpol_only

echo "=== [4/7] Pi0.5, wrist + polarization only ==="
PI05_WP_DIR=outputs/train/pi05_wristpol_only
bash scripts/training/train_with_autoresume.sh "$PI05_WP_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$WRISTPOL_DATASET" \
  --policy.type=pi05 \
  --policy.device=cuda \
  --policy.dtype=bfloat16 \
  --batch_size=1 \
  --accelerator.gradient_accumulation.steps=4 \
  --policy.train_expert_only=true \
  --num_workers=0 \
  --output_dir="$PI05_WP_DIR" \
  --job_name=pi05_wristpol_only \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/pi05_wristpol_only

echo "=== [5/7] SmolVLA, wrist + polarization only ==="
SMOLVLA_WP_DIR=outputs/train/smolvla_wristpol_only
bash scripts/training/train_with_autoresume.sh "$SMOLVLA_WP_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$WRISTPOL_DATASET" \
  --policy.type=smolvla \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --output_dir="$SMOLVLA_WP_DIR" \
  --job_name=smolvla_wristpol_only \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --policy.scheduler_decay_steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/smolvla_wristpol_only

echo "=== [6/7] Diffusion Policy, Combo #11 with everything (front + wrist + polarization) ==="
DIFFUSION_POL_DIR=outputs/train/diffusion_combo11_pol
bash scripts/training/train_with_autoresume.sh "$DIFFUSION_POL_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$POL_DATASET" \
  --policy.type=diffusion \
  --policy.device=cuda \
  --ema.enable=true \
  --output_dir="$DIFFUSION_POL_DIR" \
  --job_name=diffusion_combo11_pol \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/diffusion_combo11_pol

echo "=== [7/7] Diffusion Policy, RGB only (combo #11 recording, no polarization) ==="
DIFFUSION_RGB_DIR=outputs/train/diffusion_combo11_rgb_only
bash scripts/training/train_with_autoresume.sh "$DIFFUSION_RGB_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- \
  --dataset.repo_id="$NO_POL_DATASET" \
  --policy.type=diffusion \
  --policy.device=cuda \
  --ema.enable=true \
  --output_dir="$DIFFUSION_RGB_DIR" \
  --job_name=diffusion_combo11_rgb_only \
  --batch_size=8 \
  --steps="$TARGET_STEPS" \
  --save_freq=10000 \
  --wandb.enable=false \
  --policy.repo_id=Ishaan-codes11/diffusion_combo11_rgb_only

echo "=== All 7 training jobs finished (or gave up after retries) ==="
