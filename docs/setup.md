# Setup

## Table of contents

- [This project's hardware](#this-projects-hardware)
- [Session history](#session-history)
- [Quickstart commands](#quickstart-commands)

This project is a fork of upstream LeRobot (see
[`src/lerobot/README.md`](../src/lerobot/README.md) for the exact upstream
version and what's been added/patched). Base environment setup is the
standard LeRobot `uv` workflow — see the root `CLAUDE.md`/`AGENTS.md` and
`AGENT_GUIDE.md` for the full generic walkthrough (hardware-agnostic:
installing, calibrating any SO-101, recording, picking a policy, training
duration, eval commands). This page only adds what's specific to *this*
project's rig and dataset.

## This project's hardware

See [`docs/hardware.md`](hardware.md) — SO-101 arm + FLIR Blackfly S
polarization wrist camera via Aravis.

## Session history

Real setup/debugging sessions for this specific rig, in order:

- [`docs/setup/session_notes_2026-09.md`](setup/session_notes_2026-09.md) —
  motor ID diagnosis, calibration, camera USB dropout root-causing.
- [`docs/debugging/smolvla_zero_movement_bug_report.md`](debugging/smolvla_zero_movement_bug_report.md) —
  SmolVLA mode-collapse investigation.

## Quickstart commands

```bash
# Calibrate / fix gripper range issues (see scripts/calibration/README.md for which script fixes what)
uv run python scripts/calibration/recalibrate_follower_gripper_full.py --port /dev/ttyACM1 --id my_follower

# Record an episode set
bash scripts/data_collection/record_glass_cup_full.sh

# Train one policy/modality combo (reference config; see docs/experiments.md for status)
uv run lerobot-train --config_path=configs/act/polarization.yaml

# Resume a crashed/interrupted run with auto-retry
bash scripts/training/train_with_autoresume.sh outputs/train/<run> 30000 20 -- <lerobot-train args>

# Evaluate completion rate on a real-robot rollout
uv run python scripts/eval/eval_completion_rate.py --help
```

**TODO**: this page doesn't yet cover first-time Aravis/GenICam driver
installation for the polarization camera (SDK install, permissions, GigE
Vision network config) — flag if you want that written up here.
