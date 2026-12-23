# Results

Small, tracked result artifacts — distinct from `outputs/` (gitignored, 161
GB of raw training checkpoints/logs).

- `eval_logs/` — per-checkpoint real-robot eval JSON logs written by
  `scripts/eval/eval_completion_rate.py` (moved here from the old top-level
  `eval_results_logs/`). See [`docs/experiments.md`](../docs/experiments.md)
  for a summarized table — as of this reorg, only 3 partial/in-progress
  evals exist; most checkpoints have no eval data yet.
