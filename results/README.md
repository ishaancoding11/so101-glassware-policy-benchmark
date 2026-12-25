# Results

Small, tracked result artifacts — distinct from `outputs/` (gitignored, 161
GB of raw training checkpoints/logs).

- `eval_logs/` — per-checkpoint real-robot eval JSON logs written by
  `scripts/eval/eval_completion_rate.py` (moved here from the old top-level
  `eval_results_logs/`). See [`docs/experiments.md`](../docs/experiments.md)
  for a summarized table, also mirrored on the Hugging Face Hub at
  [`Ishaan-codes11/so101_glass_cup_eval_results`](https://huggingface.co/datasets/Ishaan-codes11/so101_glass_cup_eval_results).
  **Note:** the script's `RESULTS_DIR` constant pointed at a stale
  `scripts/eval/eval_results_logs/` path from 2026-12-22 to 2026-12-24 (the
  reorg moved old logs here but didn't update the constant) — fixed
  2026-12-24 to resolve relative to the repo root instead, so new eval runs
  land here correctly.
