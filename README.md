<div align="center">

# wet-lab-so101

**Automating wet-lab pick-and-place with a low-cost SO-101 arm — does a
polarization camera improve glass-cup grasp success over plain RGB?**

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Built on LeRobot](https://img.shields.io/badge/built%20on-LeRobot-9146FF)](https://github.com/huggingface/lerobot)

![SO-101 performing a pick-and-place motion (pipeline verification clip)](media/demos/so101_pick_place_pipeline_check.gif)

<sub>SO-101 arm executing a pick-and-place motion. **This is a dataset-pipeline verification recording, not the glass-cup task** — see the caption note in [Gallery](#gallery) below.</sub>

</div>

## Table of contents

- [Project goal](#project-goal)
- [Status at a glance](#status-at-a-glance)
- [Hardware](#hardware)
- [Pipeline](#pipeline)
- [Repo layout](#repo-layout)
- [Setup](#setup)
- [Quickstart](#quickstart)
- [Gallery](#gallery)
- [Results](#results)

## Project goal

Glass labware is a hard case for vision-based grasping: it's transparent,
reflective, and offers few RGB features for a policy to key on. This project
tests whether adding a **polarization camera** (sensitive to surface
orientation/specularity in a way plain RGB isn't) improves pick-and-place
success on a glass cup, and across which imitation-learning architectures
that benefit shows up.

**Design: 4 policies x 3 input modalities = 12 combinations**, all trained
on the same recorded task (pick-and-place of a glass cup) with the same
SO-101 arm.

## Status at a glance

| | RGB-only | Fused polarization+RGB | Polarization-only |
|---|---|---|---|
| **ACT** | ✅ done | ✅ done | ✅ done |
| **SmolVLA** | ✅ done ⚠️ | ✅ done ⚠️ | ✅ done |
| **pi0.5** | 🟡 training | 🟡 training | 🟡 training |
| **Diffusion Policy** | ✅ done | ✅ done | ❌ not yet run |

✅ trained to 30k steps · 🟡 in progress/resumable (live as of this writing) · ❌ never queued · ⚠️ suspected mode collapse, see [debugging writeup](docs/debugging/smolvla_zero_movement_bug_report.md)

**This repo does not yet have final results.** Training is 11/12 complete,
but only 3 of the 12 checkpoints have any real-robot evaluation data, and
that data is itself partial (a handful of trials each, not a full 20-trial
eval, all logged `in_progress`). See [`docs/experiments.md`](docs/experiments.md)
for the live-updated matrix (checkpoint links, eval numbers, every open
TODO) — treat this project as **infrastructure + partial data**, not an
answered question, as of this writing.

## Hardware

- **SO-101**: low-cost 6-DOF arm (Feetech STS3215 servos), leader/follower pair.
- **FLIR Blackfly S** with a Sony IMX250MZR/MYR polarization sensor, mounted
  at the wrist, driven via a from-scratch Aravis/GenICam camera backend
  (`src/lerobot/cameras/aravis_polarization/`) not present in upstream LeRobot.
- Front + overhead RGB cameras (standard).

Full details, including the exact AoLP/DoLP rendering math and install
notes: [`docs/hardware.md`](docs/hardware.md).

## Pipeline

```mermaid
flowchart LR
    A["Data collection\nscripts/data_collection/\n(SO-101 + 3 cameras)"] --> B["Dataset\nHF Hub, per modality"]
    B --> C["Training\nconfigs/{policy}/{modality}.yaml\nscripts/training/"]
    C --> D["Checkpoint\nHF Hub repo"]
    D --> E["Evaluation\nscripts/eval/eval_completion_rate.py"]
    E --> F["results/eval_logs/\ndocs/experiments.md"]
    C -.watched by.-> G["scripts/monitoring/\n(watchdog + auto-resume)"]
```

## Repo layout

```
configs/            YAML training config per {policy}/{modality} cell
scripts/             calibration/  data_collection/  training/  monitoring/  eval/  camera/
docs/                hardware.md, experiments.md, naming_conventions.md, setup notes, debugging writeups
media/               hardware photos, camera test captures, dataset-format checks, demo clips
results/             tracked eval logs (small; large checkpoints/logs stay in outputs/, gitignored)
outputs/             gitignored training scratch space (161GB of checkpoints as of this writing)
src/lerobot/         vendored, patched fork of upstream LeRobot (see src/lerobot/README.md)
tests/, examples/, docs/source/, docker/, .github/   upstream LeRobot's own tooling, unmodified
```

This project is built as patches + additions on top of a forked copy of
[huggingface/lerobot](https://github.com/huggingface/lerobot) — see
[`src/lerobot/README.md`](src/lerobot/README.md) for exactly what's vendored
vs. project-specific, and which upstream commit this diverged from.

## Setup

```bash
uv sync --locked --extra all
git lfs install && git lfs pull   # fetch media (images/videos tracked via LFS)
```

Aravis/PyGObject for the polarization camera is **not** installed via `uv`
— see [`src/lerobot/cameras/aravis_polarization/README.md`](src/lerobot/cameras/aravis_polarization/README.md)
for how this project's `import_utils.py` borrows it from a separate conda env.

Full walkthrough: [`docs/setup.md`](docs/setup.md).

## Quickstart

```bash
# Calibrate the gripper (if you're hitting range/overload issues)
uv run python scripts/calibration/recalibrate_follower_gripper_full.py --port /dev/ttyACM1 --id my_follower

# Record episodes
bash scripts/data_collection/record_glass_cup_full.sh

# Train one cell of the matrix
uv run lerobot-train --config_path=configs/act/polarization.yaml

# Auto-resume a crashed run
bash scripts/training/train_with_autoresume.sh outputs/train/<run> 30000 20 -- <lerobot-train args>

# Evaluate completion rate on the real robot
uv run python scripts/eval/eval_completion_rate.py --policy-path Ishaan-codes11/act_combo11_pol --num-trials 20
```

## Gallery

All images below are real captures from this project (see each caption's
source path) — **none are staged "demo" shots of a successful glass-cup
grasp**, because no such footage exists in this repo yet (see the TODO at
the end of this section).

<table>
<tr>
<td width="50%">

![Overhead view mid-grasp](media/demos/overhead_grasp_still.png)
<sub>Overhead camera, mid pick-and-place motion. `media/demos/overhead_grasp_still.png`, from the dataset-pipeline verification clip (toy object, not the glass cup).</sub>

</td>
<td width="50%">

![Overhead view in transit](media/demos/overhead_place_still.png)
<sub>Same clip, object lifted in transit. `media/demos/overhead_place_still.png`.</sub>

</td>
</tr>
<tr>
<td width="50%">

![Camera PCB mounted on the SO-101 gripper](media/hardware/wrist_camera_module_closeup.png)
<sub>Camera module mounted on the SO-101 gripper. `media/hardware/wrist_camera_module_closeup.png` — color cast is **not** a confirmed polarization rendering, see `media/hardware/README.md`.</sub>

</td>
<td width="50%">

![Rig overhead setup view](media/hardware/rig_overhead_view.png)
<sub>Rig setup check: gripper, camera PCB, and a translucent test container on the workspace. `media/hardware/rig_overhead_view.png`.</sub>

</td>
</tr>
</table>

**TODO**: no footage of the actual glass-cup task, a real grasp
success/failure, or the polarization camera's AoLP/DoLP rendering exists
anywhere in this repository yet. Add real examples here once available —
see `media/README.md` for exactly what's missing and why.

## Results

Not final — see [`docs/experiments.md`](docs/experiments.md) for the current
matrix status and the list of open TODOs before any conclusion can be drawn
(diffusion x polarization-only never run; pi0.5 still training; only 3/12
checkpoints have any eval trials at all, and SmolVLA shows signs of mode
collapse).

---

<sub>Forked from <a href="https://github.com/huggingface/lerobot">LeRobot</a> (Hugging Face). Upstream's own README is preserved at <a href="src/lerobot/UPSTREAM_README.md">src/lerobot/UPSTREAM_README.md</a>.</sub>
