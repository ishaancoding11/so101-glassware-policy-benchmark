# Evaluation scripts

- `eval_completion_rate.py` — runs a trained policy for N single-attempt
  real-robot trials, asking after each one whether it succeeded, and reports
  a completion rate. Writes/updates a JSON log under `results/eval_logs/`.

```bash
uv run python scripts/eval/eval_completion_rate.py \
  --policy-path Ishaan-codes11/act_combo11_pol \
  --num-trials 20
```

See [`docs/experiments.md`](../../docs/experiments.md) for which runs have
eval data so far (only 3, all partial/in-progress).
