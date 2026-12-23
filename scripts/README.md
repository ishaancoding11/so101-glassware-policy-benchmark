# Project scripts

This project's own scripts, organized by purpose. (`ci/` is upstream
LeRobot's own CI helper scripts — unrelated to this project, left as-is.)

- [`calibration/`](calibration/README.md) — SO-101 gripper/joint calibration and range fixes.
- [`data_collection/`](data_collection/README.md) — episode recording for the glass-cup task.
- [`training/`](training/README.md) — training queues, auto-resume wrapper, dataset-feature-dropping for the polarization-only modality.
- [`monitoring/`](monitoring/README.md) — watchdogs that detect and restart stalled/crashed training.
- [`eval/`](eval/README.md) — real-robot completion-rate evaluation.
- [`camera/`](camera/README.md) — interactive camera viewers for debugging feeds/exposure.

Every moved script was checked for hardcoded sibling-script paths broken by
the move (`train_with_autoresume.sh` calls were updated to
`scripts/training/train_with_autoresume.sh`) and syntax-checked with
`bash -n`.
