<div align="center">

# wet-lab-so101

**Automating wet-lab pick-and-place with a low-cost SO-101 arm — does a
polarization camera improve glass-cup grasp success over plain RGB?**

[![Python](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Built on LeRobot](https://img.shields.io/badge/built%20on-LeRobot-9146FF)](https://github.com/huggingface/lerobot)

![Front, wrist, and polarization camera views, synchronized, of the SO-101 picking up a glass beaker and placing it on a lab scale](media/demos/glass_cup_three_views_sync.gif)

<sub>All three camera streams, synchronized, from one real training episode: SO-101 picks up the glass cup (beaker) and places it on the electronic scale. Left to right: front (RGB), wrist (RGB), polarization (AoLP/DoLP overlay). `Ishaan-codes11/pick_place_glass_cup_combo11_...`, episode 0 — see [Gallery](#gallery) for why the polarization view makes the glass stand out more clearly.</sub>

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
- **FLIR Blackfly S** with a Sony IMX250MZR/MYR polarization sensor, driven
  via a from-scratch Aravis/GenICam camera backend
  (`src/lerobot/cameras/aravis_polarization/`) not present in upstream
  LeRobot — this is the project's actual experimental variable.
- Two standard RGB cameras (`front`, `wrist`, both OpenCV-backed).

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

All images/clips below are real captures from this project (source path in
each caption). The glass-cup footage is from one real training episode of
the fused polarization+RGB dataset
(`Ishaan-codes11/pick_place_glass_cup_combo11_20261207_20261208_224323`,
episode 0, task label: *"Pick up the glass cup and place it in the red
area."*) — a successful pick-and-place, not a staged shot.

### Three viewers, one glass cup

This project records **three** camera streams per episode — `front` (RGB),
`wrist` (RGB), and `polarization` (AoLP/DoLP overlay) — and they see the
glass cup very differently:

![Front, wrist, and polarization views of the glass cup placed on the scale, side by side](media/demos/glass_cup_three_views_on_scale.png)
<sub>Same instant, all three cameras. `media/demos/glass_cup_three_views_on_scale.png`. The wrist camera's clarity comes from physical proximity (it's a close-up); the polarization camera's clarity comes from the signal itself.</sub>

**The actual experimental comparison this project is about** — `front`
(RGB) vs. `polarization`, same vantage point, same instant, the cup sitting
alone on the table (no proximity advantage for either camera):

![RGB vs. polarization camera, far view, same instant: the glass cup on the table](media/demos/glass_cup_rgb_vs_polarization_farview.png)
<sub>`media/demos/glass_cup_rgb_vs_polarization_farview.png`. In the RGB panel the transparent cup is a faint, low-contrast outline against the gray table. In the polarization panel its rim and body are picked out with a bright, distinct edge the background doesn't share — this is the actual hypothesis the project tests: that this edge signal helps a policy localize the glass better than RGB alone.</sub>

The full synchronized 3-camera GIF of this episode is at the top of this
README. A single, full-resolution front-camera GIF of the same episode is
at [`media/demos/glass_cup_pick_and_place_front.gif`](media/demos/glass_cup_pick_and_place_front.gif)
(polarization-only version: [`glass_cup_pick_and_place_polarization.gif`](media/demos/glass_cup_pick_and_place_polarization.gif)).

![Wrist camera close-up of the glass cup on the scale](media/demos/glass_cup_wrist_closeup.png)
<sub>Wrist camera close-up, glass cup on the scale, gripper in frame. `media/demos/glass_cup_wrist_closeup.png`.</sub>

**Hardware:**

<table>
<tr>
<td width="50%">

![Camera module mounted on the SO-101 gripper](media/hardware/wrist_camera_module_closeup.png)
<sub>Camera module mounted on the SO-101 gripper. `media/hardware/wrist_camera_module_closeup.png`.</sub>

</td>
<td width="50%">

![Rig overhead setup view](media/hardware/rig_overhead_view.png)
<sub>Rig setup check: gripper, camera PCB, and a translucent test container on the workspace. `media/hardware/rig_overhead_view.png`.</sub>

</td>
</tr>
</table>

See [`media/README.md`](media/README.md) for the full media index, including
an earlier pipeline-verification clip (a toy object, not the glass cup) kept
for documentation purposes but no longer the showcased demo.

**TODO**: no eval rollout footage (a policy's own attempt, success or
failure, as opposed to this human-teleoperated training episode) exists in
this repo yet — add some once `scripts/eval/eval_completion_rate.py` runs
with video capture, or once you want to hand-pick examples from the HF Hub
dataset for a specific trained checkpoint.

## Results

Not final — see [`docs/experiments.md`](docs/experiments.md) for the current
matrix status and the list of open TODOs before any conclusion can be drawn
(diffusion x polarization-only never run; pi0.5 still training; only 3/12
checkpoints have any eval trials at all, and SmolVLA shows signs of mode
collapse).

---

<sub>Forked from <a href="https://github.com/huggingface/lerobot">LeRobot</a> (Hugging Face). Upstream's own README is preserved at <a href="src/lerobot/UPSTREAM_README.md">src/lerobot/UPSTREAM_README.md</a>.</sub>
