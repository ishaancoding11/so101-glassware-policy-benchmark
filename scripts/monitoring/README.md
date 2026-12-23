# Monitoring / watchdog scripts

Two independent layers that keep a long training run alive:

- `watch_and_restart.sh` — outer watchdog that checks whether a
  `train_with_autoresume.sh` supervisor process is still alive and relaunches
  it if the whole process tree disappeared (observed once: an apparent
  OOM-killer hit on the wrapper itself, with no traceback). Writes its own
  log to `outputs/watchdog_logs/` (fixed in this reorg — it previously
  pointed at a stale session-specific `/tmp` path from an old Claude Code
  scratchpad that no longer exists).
- `outer_watchdog_combo11.sh` — combo #11-specific outer watchdog, launched
  alongside `run_training_queue_combo11.sh`.

**`stall_watchdog.sh` is intentionally still at the repo root, not here** —
it's running right now (watching `pi05_and_wristpol_training.log`) as part
of the live/resumable pi0.5 training covered in `docs/experiments.md`. Move
it into this directory once that run finishes (it'll keep working from
either location; the move was just deferred to avoid touching a running
process's script mid-flight).
