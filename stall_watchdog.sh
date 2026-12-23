#!/usr/bin/env bash
# Detects a HUNG (not crashed) training run: train_with_autoresume.sh's own
# retry logic only fires when the lerobot-train process actually exits, which
# does nothing for a silent deadlock where the process stays alive, holds its
# CUDA context, but never writes another log line again -- confirmed to
# happen for real (pi05_combo11_pol sat frozen at step 1504/30000 for 5 days
# straight, 0% GPU util the whole time, no OOM/Xid in dmesg, process still
# "alive" the entire time). This just watches the unified log's mtime and, if
# it goes stale past the threshold while a lerobot-train process still exists,
# kills ONLY that process -- which makes the blocking `uv run lerobot-train`
# call inside train_with_autoresume.sh return (non-zero), so its existing
# retry loop takes over and resumes from the last real checkpoint normally.
#
# Run with:
#   nohup bash stall_watchdog.sh <log_file> [stale_seconds=600] > stall_watchdog.log 2>&1 &
set -u
LOG="$1"
STALE_SECONDS="${2:-600}"

while true; do
  sleep 60
  if [ ! -f "$LOG" ]; then
    continue
  fi
  now=$(date +%s)
  mtime=$(stat -c %Y "$LOG")
  age=$((now - mtime))
  if [ "$age" -gt "$STALE_SECONDS" ]; then
    pids=$(pgrep -f "bin/lerobot-train" || true)
    if [ -n "$pids" ]; then
      echo "[stall-watchdog] $(date -Is) $LOG stale for ${age}s with lerobot-train still running (pids: $pids) -- killing it so autoresume can take over"
      kill -9 $pids
      sleep 30
    fi
  fi
done
