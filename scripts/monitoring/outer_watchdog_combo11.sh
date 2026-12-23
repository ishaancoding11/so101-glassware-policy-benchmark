#!/usr/bin/env bash
# Outer watchdog for run_training_queue_combo11.sh: relaunches the WHOLE queue
# script if that bash process dies outright (confirmed to happen once before
# in this project -- a wrapper process disappearing with no error logged,
# consistent with an OOM-killer pick on the lightweight wrapper rather than
# the heavy training process it supervises). Safe to relaunch blindly: each
# stage's train_with_autoresume.sh call is itself idempotent (checks its own
# output dir's checkpoint before doing anything), so re-running the whole
# queue script after a partial run just fast-skips every already-finished
# stage and resumes the one that was actually in progress.
#
# Completion is checked by looking at real checkpoint files on disk for the
# FINAL stage (not a log-text grep) -- an earlier one-off watchdog grepped
# the wrong log file for a "reached target" string and kept relaunching
# after the queue had already finished; this avoids that bug entirely.
set -u
cd /home/ishaan-iyer/so101-lerobot
LOG="$1"
MAX_OUTER_RESTARTS=10
FINAL_DIR="outputs/train/pi0_combo11_rgb_only"
TARGET_STEPS=30000

is_valid_checkpoint() {
  local dir="$1"
  [ -f "$dir/pretrained_model/model.safetensors" ] && [ -f "$dir/training_state/optimizer_state.safetensors" ]
}

all_stages_done() {
  local ckpt_dir="$FINAL_DIR/checkpoints"
  [ -d "$ckpt_dir" ] || return 1
  local nums
  nums=$(ls "$ckpt_dir" 2>/dev/null | grep -E '^[0-9]+$' | sort -rn)
  for n in $nums; do
    if is_valid_checkpoint "$ckpt_dir/$n" && [ "$((10#$n))" -ge "$TARGET_STEPS" ]; then
      return 0
    fi
  done
  return 1
}

attempt=0
while [ "$attempt" -lt "$MAX_OUTER_RESTARTS" ]; do
  if pgrep -f "run_training_queue_combo11.sh" >/dev/null 2>&1; then
    sleep 30
    continue
  fi
  if all_stages_done; then
    echo "[outer-watchdog] $(date -Is) all 6 stages confirmed done (checked checkpoint files on disk). Exiting." >> "$LOG"
    exit 0
  fi
  attempt=$((attempt + 1))
  echo "[outer-watchdog] $(date -Is) queue script not running and not all stages done -- (re)launching, attempt $attempt/$MAX_OUTER_RESTARTS" >> "$LOG"
  nohup bash run_training_queue_combo11.sh >> "$LOG" 2>&1 &
  sleep 30
done
echo "[outer-watchdog] $(date -Is) gave up after $MAX_OUTER_RESTARTS outer restarts." >> "$LOG"
