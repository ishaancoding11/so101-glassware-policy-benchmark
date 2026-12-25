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
| **pi0.5** | ✅ done, 30k steps (finished 2026-12-20 22:27) — `pi05_combo11_rgb_only` | ✅ done, 30k steps (finished 2026-12-18 19:07) — `pi05_combo11_pol` | ✅ done, 30k steps (finished 2026-12-20 23:33) — `pi05_wristpol_only` |
| **Diffusion Policy** | ✅ done, 30k steps (finished 2026-12-21 17:52) — [`diffusion_combo11_rgb_only`](https://huggingface.co/Ishaan-codes11/diffusion_combo11_rgb_only) | ✅ done, 30k steps (finished 2026-12-21) — [`diffusion_combo11_pol`](https://huggingface.co/Ishaan-codes11/diffusion_combo11_pol) | ❌ **TODO — never queued.** Draft config at `configs/diffusion/polarization.yaml`, extrapolated from `configs/diffusion/fused.yaml`; unverified. |

Legend: ✅ trained to target step count · 🟡 in progress / resumable · ❌ not started.

**All 11 matrix checkpoints finished training as of 2026-12-21 17:52** — the
full `scripts/training/run_training_pi05_and_wristpol.sh` queue completed
clean, no crashes on its final pass. Final training losses are tracked on
the Training Monitor dashboard, not duplicated here (see
`docs/dashboards.md` or ask the agent for the artifact URL) — note Diffusion's
loss (~0.006) is DDPM noise-prediction MSE, not comparable to the other
three policies' loss scales.

**pi0.5 checkpoint push status to HF is still unconfirmed** —
`huggingface.co/api/models/Ishaan-codes11/pi05_*` returns HTTP 401 for all
three pi0.5 repos as of 2026-12-24 (private, or not pushed — can't tell
without your HF credentials). This does not block eval: all checkpoints
exist locally under `outputs/train/<run_name>/checkpoints/last/pretrained_model`
and `eval_completion_rate.py` accepts a local path via `--policy-path`.
**TODO: confirm/push once convenient.**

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

Completion rate = successful trials / trials run, real-robot, single-attempt
per trial, judged by a human operator (`scripts/eval/eval_completion_rate.py`).
This table is also mirrored on the Hugging Face Hub — see
[`Ishaan-codes11/so101_glass_cup_eval_results`](https://huggingface.co/datasets/Ishaan-codes11/so101_glass_cup_eval_results).

| Model | RGB-only (front+wrist) | Fused pol+RGB (front+wrist+pol) | Polarization-only (wrist+pol) |
|---|---|---|---|
| **ACT** | 0.20 (4/20) — done, 2026-12-14 | 0.60 (12/20) — done, 2026-12-14 | not evaluated |
| **SmolVLA** | not evaluated — see collapse note below | **confirmed zero-movement bug**, 0.00 (0/6, aborted) — not worth completing until fixed | not evaluated |
| **pi0.5** | not evaluated | not evaluated | not evaluated |
| **Diffusion Policy** | not evaluated | 0.50 (10/20) — done, 2026-12-24 | not trained (never queued) |

Notes:
- Only ACT's two combo11 cells and Diffusion's fused-pol cell are trusted
  completed (20/20) results. Everything else marked "not evaluated" has no
  eval data at all yet.
- `results/eval_logs/act_combo11_pol.json` also has a **stale partial log
  from 2026-12-19** (3/20, 0% completion) — an aborted re-run that does
  **not** supersede the 2026-12-14 20/20 result above; don't let a newer
  log timestamp override it. `pi0_combo11_pol`'s 2/20 partial log is for the
  deprecated plain-Pi0 run and isn't part of this matrix.
- SmolVLA's 0/6 is a **confirmed** zero-movement bug (arm doesn't move at
  all, every trial — see
  [`docs/debugging/smolvla_zero_movement_bug_report.md`](debugging/smolvla_zero_movement_bug_report.md)),
  not just suspected collapse. Not worth spending more trials on until that
  bug is investigated.

**TODO: run `scripts/eval/eval_completion_rate.py` to completion (20/20
trials) for every remaining finished checkpoint and update this table.**
This requires a human operating the physical robot — set up the workspace,
press ENTER per trial, and judge success/failure by eye — an agent cannot
run these trials unsupervised.

Suggested eval order (from the dashboard's "master" comparison and this
project's open questions): **pi0.5 (both combo11 modalities) and ACT
wristpol-only** next — both are done training, both are core to the
research question, neither has any eval data. Evaluate **SmolVLA
wristpol-only** LAST, and only after a collapse sanity-check — its loss is
the lowest of any model on every dataset, the same signature that preceded
the confirmed bug above.

### Known issue: SmolVLA

Both SmolVLA runs (RGB-only and fused) are suspected to have mode-collapsed
(policy executes the same motion regardless of scene) — see
[`docs/debugging/smolvla_zero_movement_bug_report.md`](debugging/smolvla_zero_movement_bug_report.md)
for the full investigation. This is why SmolVLA was retried on the
polarization-only (wrist-only) dataset — a materially different input
distribution — per the comment in
`scripts/training/run_training_pi05_and_wristpol.sh`.

## Open TODOs (don't treat anything above as settled until these are closed)

1. Run the diffusion × polarization-only training (`configs/diffusion/polarization.yaml` is a draft, unrun) — the only matrix cell with no training run at all.
2. Confirm pi0.5's 3 checkpoints are actually pushed to HF (or push them) — all three finished training 2026-12-18/20 but push status to HF is unconfirmed (401s as of 2026-12-24).
3. Run full 20-trial evals for all 11 finished checkpoints except the 2 ACT combo11 runs — see the Evaluation section above for order/status. This is the current priority.
4. Decide whether the deprecated plain-Pi0 runs/HF repos should be archived, deleted from HF, or left as historical record.
5. Write up the camera mount (see `docs/hardware.md` TODO).
