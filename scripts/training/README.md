# Training scripts

See [`docs/experiments.md`](../../docs/experiments.md) for which of these
queues correspond to which cells of the 4x3 policy/modality matrix, and
their current status.

- `train_with_autoresume.sh` — the core wrapper every queue script below
  calls: runs `lerobot-train`, and on crash, resumes from the latest valid
  checkpoint up to a retry limit. Writes one unified log so the (external)
  dashboard parser sees interleaved stage markers and step/loss lines.
- `run_training_queue_combo11.sh` — original 6-run queue: ACT/SmolVLA/Pi0 x {fused, RGB-only} on combo #11. Superseded for Pi0 (see `docs/experiments.md` — Pi0 dropped in favor of Pi0.5).
- `run_training_pi05.sh` — Pi0.5 x {fused, RGB-only}, mirrors Pi0's memory-constrained settings.
- `run_training_pi05_and_wristpol.sh` — current/most-recent 7-stage queue: resumes Pi0.5 fused+RGB, then ACT/Pi0.5/SmolVLA/Diffusion on the polarization-only (wrist-only) dataset.
- `run_remaining_training_queue.sh`, `run_training_queue.sh` — earlier/partial queues, predate combo #11.
- `train_smolvla_glass_cup.sh`, `resume_train_smolvla_glass_cup.sh`, `auto_resume_train.sh` — single-run SmolVLA scripts from before the queue scripts existed.
- `trim_slow_starts.py` — trims anomalously-slow episode starts out of a recorded dataset before training.
- `drop_polarization_feature.py` — derives the polarization-only dataset variant by dropping the front/overhead camera feature from an existing recording (used to build the `*_wristpol_only_*` dataset).

**Note:** `scripts/monitoring/stall_watchdog.sh` is a live, currently-running
process (as of this reorganization) watching the pi0.5 training log — it was
intentionally *not* moved out of the repo root in this pass. See
`scripts/monitoring/README.md`.
