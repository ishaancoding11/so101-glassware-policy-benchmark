# Experiment matrix

## Table of contents

- [Datasets](#datasets)
- [Matrix status](#matrix-status)
  - [Deprecated: plain Pi0](#deprecated-plain-pi0-not-pi05)
- [Evaluation](#evaluation)
  - [Known issue: SmolVLA](#known-issue-smolvla)
- [Open TODOs](#open-todos-dont-treat-anything-above-as-settled-until-these-are-closed)

Task (verbatim, from the dataset's `meta/tasks.parquet`): **"Pick up the
glass cup and place it in the red area."** 4 policies x 3 input modalities =
12 combinations, all trained on episodes from recording "combo #11" (plus a
wrist-only re-derivation of it). See the
[top-level README](../README.md#pipeline) for the data -> train -> eval
pipeline diagram, and the [README gallery](../README.md#gallery) for real
footage of this task (a successful pick-and-place, front and polarization
camera views of the same episode side by side).

<p align="center">
  <img src="../media/demos/glass_cup_wrist_closeup.png" width="60%" alt="Wrist camera close-up: glass cup placed on the scale">
</p>
<p align="center"><sub>Wrist camera, glass cup placed on the electronic scale — episode 0 of the fused polarization+RGB dataset.</sub></p>

## Datasets

All under the `Ishaan-codes11` HF namespace. Image features verified
directly from each dataset's `meta/info.json` — **this is not a clean
1:1 camera swap across modalities**, see `docs/hardware.md` for detail:

| Modality | Dataset repo | Image features present |
|---|---|---|
| RGB-only | `pick_place_glass_cup_combo11_no_pol_20261210` | `front`, `wrist` (both plain RGB — no polarization camera) |
| Fused polarization+RGB | `pick_place_glass_cup_combo11_20261207_20261208_224323` | `front`, `wrist`, `polarization` (all three) |
| Polarization-only | `pick_place_glass_cup_combo11_wristpol_only_20261213` | `wrist`, `polarization` (`front` dropped; plain-RGB `wrist` is still present) |

Config files: [`configs/{policy}/{rgb,fused,polarization}.yaml`](../configs/README.md).
Every config's header states its exact source script line, status, and HF
checkpoint repo.

## Matrix status

| Policy | RGB-only | Fused pol+RGB | Polarization-only |
|---|---|---|---|
| **ACT** | ✅ done, 30k steps — [`act_combo11_rgb_only`](https://huggingface.co/Ishaan-codes11/act_combo11_rgb_only) | ✅ done, 30k steps — [`act_combo11_pol`](https://huggingface.co/Ishaan-codes11/act_combo11_pol) | ✅ done, 30k steps — [`act_wristpol_only`](https://huggingface.co/Ishaan-codes11/act_wristpol_only) |
| **SmolVLA** | ✅ done, 30k steps — [`smolvla_combo11_rgb_only`](https://huggingface.co/Ishaan-codes11/smolvla_combo11_rgb_only) ⚠️ see note | ✅ done, 30k steps — [`smolvla_combo11_pol`](https://huggingface.co/Ishaan-codes11/smolvla_combo11_pol) ⚠️ see note | ✅ done, 30k steps — [`smolvla_wristpol_only`](https://huggingface.co/Ishaan-codes11/smolvla_wristpol_only) |
| **pi0.5** | 🟡 training (resumable, watchdog active) — `pi05_combo11_rgb_only` | 🟡 training (resumable, watchdog active) — `pi05_combo11_pol` | 🟡 training (resumable, watchdog active) — `pi05_wristpol_only` |
| **Diffusion Policy** | ✅ done, 30k steps — [`diffusion_combo11_rgb_only`](https://huggingface.co/Ishaan-codes11/diffusion_combo11_rgb_only) | ✅ done, 30k steps — [`diffusion_combo11_pol`](https://huggingface.co/Ishaan-codes11/diffusion_combo11_pol) | ❌ **TODO — never queued.** Draft config at `configs/diffusion/polarization.yaml`, extrapolated from `configs/diffusion/fused.yaml`; unverified. |

Legend: ✅ trained to target step count · 🟡 in progress / resumable · ❌ not started.

**pi0.5 checkpoint push status is unconfirmed.** At the time of this
reorganization, `huggingface.co/api/models/Ishaan-codes11/pi05_*` returned
HTTP 401 for all three pi0.5 repos (private, or simply not pushed yet — can't
tell without your HF credentials). `scripts/monitoring/stall_watchdog.sh` is
running right now watching `pi05_and_wristpol_training.log`, so these three
runs are live/resumable, not abandoned. **TODO: confirm once that run
finishes and/or you've checked the HF repos yourself.**

### Deprecated: plain Pi0 (not Pi0.5)

`scripts/training/run_training_queue_combo11.sh` and
`scripts/training/run_remaining_training_queue.sh` originally trained plain
**Pi0** (not Pi0.5) on RGB-only and fused modalities —
[`pi0_combo11_rgb_only`](https://huggingface.co/Ishaan-codes11/pi0_combo11_rgb_only)
and [`pi0_combo11_pol`](https://huggingface.co/Ishaan-codes11/pi0_combo11_pol),
both public on HF. **Pi0 was dropped from the project's policy comparison in
favor of Pi0.5** (per project decision) — these two runs are historical/
superseded, not part of the 4x4 12-combination matrix above, and are not
reflected in `configs/`.

## Evaluation

`results/eval_logs/` has partial real-robot eval data for 3 runs, all
**in-progress and showing 0% completion** as of the last log update:

| Run | Trials run / planned | Completion rate | Status |
|---|---|---|---|
| `act_combo11_pol` | 3 / 20 | 0.0 | in_progress |
| `pi0_combo11_pol` (deprecated Pi0, not Pi0.5) | 2 / 20 | 0.0 | in_progress |
| `smolvla_combo11_pol` | 6 / 20 | 0.0 | in_progress |

No eval data exists yet for any RGB-only, polarization-only, Diffusion, or
pi0.5 run, nor for any completed 20/20-trial eval. **TODO: run
`scripts/eval/eval_completion_rate.py` to completion for every finished
checkpoint and update this table** — don't treat the 0% figures above as a
final result for any policy; they reflect very few trials and are logged as
`in_progress`.

### Known issue: SmolVLA

Both SmolVLA runs (RGB-only and fused) are suspected to have mode-collapsed
(policy executes the same motion regardless of scene) — see
[`docs/debugging/smolvla_zero_movement_bug_report.md`](debugging/smolvla_zero_movement_bug_report.md)
for the full investigation. This is why SmolVLA was retried on the
polarization-only (wrist-only) dataset — a materially different input
distribution — per the comment in
`scripts/training/run_training_pi05_and_wristpol.sh`.

## Open TODOs (don't treat anything above as settled until these are closed)

1. Run the diffusion × polarization-only training (`configs/diffusion/polarization.yaml` is a draft, unrun).
2. Confirm pi0.5's 3 checkpoints are actually pushed to HF (or push them) once the live training finishes.
3. Run full 20-trial evals for all 11 (soon 12) finished/finishing checkpoints — only 3 partial evals exist today.
4. Decide whether the deprecated plain-Pi0 runs/HF repos should be archived, deleted from HF, or left as historical record.
5. Write up the camera mount (see `docs/hardware.md` TODO).
