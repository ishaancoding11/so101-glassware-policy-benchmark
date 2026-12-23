#!/usr/bin/env bash
# Outer watchdog: polls whether a train_with_autoresume.sh supervisor for a
# given stage is actually alive, and relaunches it if not -- closing the gap
# train_with_autoresume.sh alone can't cover. That script retries an inner
# lerobot-train crash just fine, but if something kills the SUPERVISOR
# process itself (confirmed to happen once: the whole run_training_queue.sh
# process disappeared with no trace right after SmolVLA finished, with no
# Traceback/error logged -- consistent with an OOM-killer pick on the wrapper
# rather than the heavy Python process), nothing restarts it unless something
# outside that process tree is watching. This is a second, independent layer:
# a lightweight polling loop with minimal memory footprint of its own, much
# less likely to be an OOM-kill target than the processes it supervises.
#
# Usage:
#   watch_and_restart.sh <output_dir> <target_steps> <max_retries> <poll_s> <max_outer_restarts> -- <initial lerobot-train args...>
set -u
OUTPUT_DIR="$1"
TARGET_STEPS="$2"
MAX_RETRIES="$3"
POLL_S="$4"
MAX_OUTER_RESTARTS="$5"
shift 5
if [ "${1:-}" = "--" ]; then shift; fi

cd /home/ishaan-iyer/so101-lerobot
mkdir -p outputs/watchdog_logs
LOG="outputs/watchdog_logs/watchdog_$(basename "$OUTPUT_DIR").log"

is_valid_checkpoint() {
  local dir="$1"
  [ -f "$dir/pretrained_model/model.safetensors" ] && [ -f "$dir/training_state/optimizer_state.safetensors" ]
}

latest_step() {
  local ckpt_dir="$OUTPUT_DIR/checkpoints"
  if [ ! -d "$ckpt_dir" ]; then echo 0; return; fi
  local nums
  nums=$(ls "$ckpt_dir" 2>/dev/null | grep -E '^[0-9]+$' | sort -rn)
  for n in $nums; do
    if is_valid_checkpoint "$ckpt_dir/$n"; then
      echo $((10#$n)); return
    fi
  done
  echo 0
}

outer_attempt=0
while [ "$(latest_step)" -lt "$TARGET_STEPS" ] && [ "$outer_attempt" -lt "$MAX_OUTER_RESTARTS" ]; do
  if pgrep -f "train_with_autoresume.sh $OUTPUT_DIR " >/dev/null 2>&1; then
    sleep "$POLL_S"
    continue
  fi
  outer_attempt=$((outer_attempt + 1))
  echo "[watchdog] $(date -Is) No supervisor process found for $OUTPUT_DIR (step $(latest_step)/$TARGET_STEPS) -- (re)launching, outer attempt $outer_attempt/$MAX_OUTER_RESTARTS" >> "$LOG"
  bash scripts/training/train_with_autoresume.sh "$OUTPUT_DIR" "$TARGET_STEPS" "$MAX_RETRIES" -- "$@" >> "$LOG" 2>&1 &
  sleep "$POLL_S"
done

final_step=$(latest_step)
if [ "$final_step" -ge "$TARGET_STEPS" ]; then
  echo "[watchdog] $(date -Is) $OUTPUT_DIR reached target ($final_step >= $TARGET_STEPS). Watchdog exiting." >> "$LOG"
else
  echo "[watchdog] $(date -Is) $OUTPUT_DIR gave up after $MAX_OUTER_RESTARTS outer restarts, stuck at step $final_step." >> "$LOG"
fi
