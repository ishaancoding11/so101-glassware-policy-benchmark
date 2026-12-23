#!/usr/bin/env bash
# Generic training supervisor: launches a lerobot-train job and, if it stops
# before reaching the target step count for any reason (OOM kill, crash,
# anything), automatically finds the latest checkpoint actually on disk and
# resumes from it -- repeating up to MAX_RETRIES times -- so a training run
# never silently stalls partway through and waits on a human to restart it.
#
# Usage:
#   train_with_autoresume.sh <output_dir> <target_steps> <max_retries> -- <initial lerobot-train args...>
#
# <output_dir> must match the --output_dir passed in <initial lerobot-train args...>.
set -u
OUTPUT_DIR="$1"
TARGET_STEPS="$2"
MAX_RETRIES="$3"
shift 3
if [ "${1:-}" = "--" ]; then shift; fi

cd /home/ishaan-iyer/so101-lerobot

is_valid_checkpoint() {
  # A checkpoint saved mid-OOM-kill can leave model.safetensors written but
  # optimizer_state.safetensors still a leftover ".tmp*" file (the atomic
  # rename-after-write never completed) -- confirmed to actually happen here.
  # Resuming from one crashes lerobot-train on load every single time, so a
  # retry loop that doesn't check this just burns through all its retries
  # instantly without making any progress. Require both files genuinely present.
  local dir="$1"
  [ -f "$dir/pretrained_model/model.safetensors" ] && [ -f "$dir/training_state/optimizer_state.safetensors" ]
}

latest_step() {
  # Walks checkpoint numbers from highest to lowest, skipping any that fail
  # is_valid_checkpoint, so a corrupted newest checkpoint falls back to the
  # next-older valid one instead of being blindly trusted. Falls back to 0
  # (fresh start) if none are valid.
  local ckpt_dir="$OUTPUT_DIR/checkpoints"
  if [ ! -d "$ckpt_dir" ]; then
    echo 0
    return
  fi
  local nums
  nums=$(ls "$ckpt_dir" 2>/dev/null | grep -E '^[0-9]+$' | sort -rn)
  for n in $nums; do
    if is_valid_checkpoint "$ckpt_dir/$n"; then
      echo $((10#$n))
      return
    else
      echo "[autoresume] $(date -Is) checkpoint $n is incomplete/corrupted (missing optimizer state), skipping it" >&2
    fi
  done
  echo 0
}

# Original fresh-launch args, preserved for re-use below: if every attempt so
# far has died before saving even its first checkpoint, latest_step stays 0
# forever, and there is no "checkpoints/000000/" to resume from -- the only
# correct thing to retry is the ORIGINAL launch, not a --resume onto a step
# that was never checkpointed. (Confirmed this bug for real: the naive version
# of this loop crashed instantly and repeatedly with
# "FileNotFoundError: .../checkpoints/000000/pretrained_model/train_config.json".)
initial_args=("$@")

run_fresh() {
  # lerobot-train's own cfg.validate() refuses a non-resume run into an
  # OUTPUT_DIR that already exists (confirmed: "FileExistsError: Output
  # directory ... already exists and resume is False") -- which a prior crashed
  # attempt leaves behind every time (at minimum a wandb/ dir, sometimes more).
  # Safe to wipe here specifically BECAUSE this only runs when latest_step is 0,
  # i.e. nothing of value (no valid checkpoint) exists in it yet.
  if [ -d "$OUTPUT_DIR" ]; then
    echo "[autoresume] $(date -Is) Clearing stale $OUTPUT_DIR (no valid checkpoint in it) before a fresh launch"
    rm -rf "$OUTPUT_DIR"
  fi
  uv run lerobot-train "${initial_args[@]}"
}

if [ "$(latest_step)" -eq 0 ]; then
  echo "[autoresume] $(date -Is) Starting fresh run for $OUTPUT_DIR (target $TARGET_STEPS steps)"
  run_fresh
else
  echo "[autoresume] $(date -Is) Existing checkpoint found for $OUTPUT_DIR at step $(latest_step), skipping fresh launch"
fi

attempt=0
while [ "$(latest_step)" -lt "$TARGET_STEPS" ] && [ "$attempt" -lt "$MAX_RETRIES" ]; do
  attempt=$((attempt + 1))
  step=$(latest_step)
  sleep 5
  if [ "$step" -eq 0 ]; then
    echo "[autoresume] $(date -Is) Attempt $attempt/$MAX_RETRIES: no checkpoint ever saved for $OUTPUT_DIR yet, re-running the original fresh launch"
    run_fresh
  else
    echo "[autoresume] $(date -Is) Attempt $attempt/$MAX_RETRIES: resuming $OUTPUT_DIR from step $step toward $TARGET_STEPS"
    ckpt=$(printf '%06d' "$step")
    uv run lerobot-train \
      --resume=true \
      --config_path="$OUTPUT_DIR/checkpoints/$ckpt/pretrained_model/train_config.json"
  fi
done

final_step=$(latest_step)
if [ "$final_step" -ge "$TARGET_STEPS" ]; then
  echo "[autoresume] $(date -Is) $OUTPUT_DIR reached target ($final_step >= $TARGET_STEPS steps). Done."
  exit 0
else
  echo "[autoresume] $(date -Is) $OUTPUT_DIR gave up after $MAX_RETRIES retries, stuck at step $final_step (target $TARGET_STEPS)."
  exit 1
fi
