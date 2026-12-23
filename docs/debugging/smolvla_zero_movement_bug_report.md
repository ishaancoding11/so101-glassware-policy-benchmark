# Bug report: SmolVLA policy produces zero robot movement on ~most eval trials

**Status:** Unresolved. Root cause not yet found. This document is a factual
handoff — what was built, how, what the exact failure looks like, and
everything that has been tested and ruled out with real measurements (not
guesses). Written for another engineer/AI session to pick up cold.

---

## 1. Hardware

- **Arm:** SO-101 follower/leader pair (`so101_follower` / `so101_leader` in
  LeRobot's robot registry), connected via serial — follower on
  `/dev/ttyACM1`, leader (teleop, used only for recording) on `/dev/ttyACM0`.
- **Cameras:**
  - `front` — USB RGB webcam (OpenCV backend), 640x480 @ 30fps, stable
    `/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0`.
  - `wrist` — USB RGB webcam (OpenCV backend), 640x480 @ 30fps, stable
    `/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0`.
  - `polarization` — FLIR Blackfly S **BFS-U3-51S5PC**, Sony IMX250MYR
    color-polarized sensor, accessed via **Aravis/GenICam** through
    PyGObject (`gi`). Custom LeRobot camera backend built for this project
    (see §3). Output fed to the policy as a normal 3-channel 640x480 RGB
    image: a per-pixel **AoLP (hue) / DoLP (value) HSV overlay** computed
    from the camera's 4 polarization sub-images (0°/45°/90°/135°), not raw
    Stokes/DoLP data.
- **GPU:** NVIDIA RTX 5090, 32GB VRAM, driver 595.99.02, CUDA 12.8.
- **OS:** Ubuntu, Linux kernel 7.0.0-42-generic, x86_64.
- **USB topology** (`lsusb -t`): the polarization camera sits alone on its
  own USB3 root controller (Bus 008, 10000M/5000M link), **not** sharing a
  hub with the front/wrist cameras (Bus 005 and Bus 007, each on its own
  controller too). Confirmed clean — no shared-hub bandwidth contention.
- **torch:** 2.11.0+cu128.

## 2. Software / repo

- Fork of HuggingFace **LeRobot** at `~/so101-lerobot`, Python 3.12, `uv`
  for dependency/venv management.
- The polarization camera required `PyGObject` (`gi`), which is **not**
  installed in the repo's `uv` venv. Rather than adding it as a new
  dependency, `src/lerobot/utils/import_utils.py` appends (not prepends —
  prepending broke torch/torchvision's ABI the first time this was tried)
  the path of a separate `lerobot` conda env's site-packages (which does
  have PyGObject) onto `sys.path`, since both environments are the same
  CPython 3.12 ABI. This is a fragile but working shim — if that conda env
  is ever removed, the polarization camera backend stops importing.

## 3. What was built this round (polarization camera integration)

A new first-class LeRobot camera backend, mirroring the existing
`OpenCVCamera` pattern, at `src/lerobot/cameras/aravis_polarization/`:

- `polarization_math.py` — demosaic → Stokes (S0/S1/S2) → DoLP/AoLP →
  HSV overlay, ported from an earlier standalone viewer script.
- `configuration_aravis_polarization.py` — `AravisPolarizationCameraConfig`
  (width/height/fps/warmup_s/gain_db/auto-exposure target fields).
- `camera_aravis_polarization.py` — `AravisPolarizationCamera(Camera)`,
  background-thread read loop (same structure as `OpenCVCamera`), **software
  auto-exposure** (this camera's `ExposureAuto` GenICam feature only offers
  "Off" — there is no hardware auto-exposure to use), calibration file
  load/apply, frame demosaic + Stokes/DoLP/AoLP + overlay + resize per frame.
- Registered into `lerobot-record`, `lerobot-teleoperate`, `lerobot-rollout`,
  `lerobot-calibrate` via `@CameraConfig.register_subclass("aravis_polarization")`
  and explicit imports in each script.

This camera backend itself is **not currently suspected** — see §6 for the
direct measurements that ruled it out as the cause of the bug below.

## 4. Task and dataset

- **Task:** pick up a **glass cup** (transparent — the reason for adding
  the polarization camera: polarization cues make transparent surfaces
  visually distinct where plain RGB has poor contrast/no clean edges) and
  place it in a marked red area on the table.
- **Recording:** `lerobot-record` with all 3 cameras (front, wrist,
  polarization), SO-101 leader/follower teleop.
- **Episodes:** 50 recorded episodes, glass cup position varied across
  episodes (lesson carried over from a prior opaque-cup project that
  originally didn't vary position and overfit to one spot).
- **Trimming:** a post-processing pass (`trim_slow_starts.py`) found that
  ~26% of raw episodes had "slow starts" (moved <10% of final displacement
  in the first 1.5s) — a training-data artifact that was measurably making
  the trained policy hesitant to initiate motion. Each episode was
  re-cut at a cumulative-displacement threshold (5%, capped between 60
  frames minimum and 35% of episode length maximum) and the dataset
  rebuilt via `LeRobotDataset.create()`/`add_frame()`/`save_episode()`.
- **Final training dataset:** `Ishaan-codes11/pick_place_glass_cup_pol_trimmed`
  — confirmed locally: **50 episodes, 11,973 frames, fps=30**. Features:
  `action` (6-dim), `observation.state` (6-dim), `observation.images.front`,
  `observation.images.wrist`, `observation.images.polarization` (all three
  640x480x3 video features).
- A second dataset variant, `Ishaan-codes11/pick_place_glass_cup_no_pol_trimmed`
  (identical episodes/frames/state/action, but with the
  `observation.images.polarization` feature dropped entirely via
  `drop_polarization_feature.py`, not just omitted at eval time — training
  always consumes every camera feature present in a dataset, so a genuine
  "trained without polarization" ablation needs a real dataset variant, not
  a flag) exists and is pushed to the Hub, but **no training run has been
  started on it yet** — unrelated to the bug in this report, mentioned
  only for completeness.

## 5. Training

Two policies were trained on `Ishaan-codes11/pick_place_glass_cup_pol_trimmed`
(all 3 cameras), both to 30,000 steps, via a custom auto-resuming supervisor
script (`train_with_autoresume.sh`, launched by `run_training_queue.sh`) that
detects a crashed/OOM-killed run, finds the latest *valid* checkpoint (must
have both `model.safetensors` and `training_state/optimizer_state.safetensors`
present — a mid-OOM-kill checkpoint can leave the optimizer state as a
dangling `.tmp*` file, which is checked for and skipped) and resumes
automatically.

**SmolVLA** (the policy with the bug — this report is about this one):
```
uv run lerobot-train \
  --dataset.repo_id=Ishaan-codes11/pick_place_glass_cup_pol_trimmed \
  --policy.type=smolvla \
  --policy.device=cuda \
  --policy.freeze_vision_encoder=false \
  --policy.train_expert_only=false \
  --output_dir=outputs/train/smolvla_pick_place_glass_cup_pol_trimmed \
  --job_name=smolvla_pick_place_glass_cup_pol_trimmed \
  --batch_size=8 \
  --steps=30000 \
  --policy.scheduler_decay_steps=30000 \
  --save_freq=5000 \
  --policy.repo_id=Ishaan-codes11/smolvla_pick_place_glass_cup_pol_trimmed
```
- Final training loss: **~0.025–0.029**.
- Pushed to: `Ishaan-codes11/smolvla_pick_place_glass_cup_pol_trimmed`
  (confirmed single pinned HF Hub revision/snapshot in local cache — not
  silently changing between eval runs).
- SmolVLA config defaults in use: `chunk_size=50`, `n_action_steps=50`,
  `num_steps=10` (flow-matching denoising steps per chunk), `num_vlm_layers=16`.

**ACT** (trained on the same dataset, for comparison — **does not** show
this bug reliably; see §8):
```
uv run lerobot-train \
  --dataset.repo_id=Ishaan-codes11/pick_place_glass_cup_pol_trimmed \
  --policy.type=act \
  --policy.device=cuda \
  --output_dir=outputs/train/act_pick_place_glass_cup_pol_trimmed \
  --job_name=act_pick_place_glass_cup_pol_trimmed \
  --batch_size=8 \
  --steps=30000 \
  --save_freq=5000 \
  --policy.repo_id=Ishaan-codes11/act_pick_place_glass_cup_pol_trimmed
```
- Final training loss: **0.092**.
- ACT config defaults in use: `chunk_size=100`, `n_action_steps=100` (ACT
  chunks in a *bigger* batch than SmolVLA, despite "Action Chunking
  Transformer" sounding otherwise — confirmed from source, this tripped us
  up once).

A third policy, **Pi0**, was attempted on the same dataset and **never
successfully trained** — host RAM OOM during model loading (fp32 checkpoint
load before the bf16 cast spikes host RAM, independent of GPU VRAM
management attempts: batch_size=1 + gradient accumulation, `train_expert_only=true`,
`num_workers=1` were all tried, OOM happened before training even started).
This is unresolved but **unrelated** to the bug in this report.

## 6. Eval harness

`eval_completion_rate.py` (repo root) runs N single-attempt trials, each as a
**fresh subprocess** of `lerobot-rollout --strategy.type=base`, prompting a
human to mark each trial success/fail. Representative command for the
currently-broken policy:

```
uv run lerobot-rollout \
  --strategy.type=base \
  --policy.path=Ishaan-codes11/smolvla_pick_place_glass_cup_pol_trimmed \
  --robot.type=so101_follower --robot.port=/dev/ttyACM1 --robot.id=my_follower \
  --robot.cameras="{ front: {type: opencv, index_or_path: <front-path>, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: <wrist-path>, width: 640, height: 480, fps: 30}, polarization: {type: aravis_polarization, width: 640, height: 480} }" \
  --task="Pick up the glass cup and place it in the red area." \
  --duration=30 \
  --display_data=true
```
(`--inference.type` defaults to `sync`; RTC and other flags were tested on
and off — see §7.)

## 7. THE BUG — exact symptom

Across many eval trials of the SmolVLA checkpoint
(`Ishaan-codes11/smolvla_pick_place_glass_cup_pol_trimmed`), behavior is
**strictly bimodal**:

- **Full task completion** (robot reaches, grasps, places correctly) — this
  has happened, but **only once** across all testing so far.
- **Exactly zero movement** — the arm does not move at all, for the entire
  trial duration. Confirmed explicitly by the person running these trials:
  *"It's ONLY been zero movement every time"* — i.e. there is no partial
  movement, no slow/hesitant-but-progressing movement, no "almost worked."
  It is one state or the other, nothing in between.

A **second, related-looking symptom** was also observed in some trials: the
arm visibly **twitches/jitters in place** (small oscillating motion, not
zero, but also not purposeful/task-directed movement) at the same time as
this exact warning appears in the logs, repeatedly:

```
WARNING ... Control loop is running slower (10.4 Hz) than the target FPS (30 Hz).
Robot control might be unstable. Common causes are: 1) Camera FPS not keeping up
2) Policy inference (action or text) taking too long 3) CPU starvation
```

(Hz value in that warning varies run to run — 10.4, 17.0, and other values
have all been observed; target is always 30 Hz.)

An earlier, possibly-related log line was also seen during testing with the
RTC inference backend specifically (see §7's RTC bullet below) — recorded
here verbatim for completeness, though it has **not** been separately
diagnosed:
```
INFO ... Indexes diff is not equal to real delay. indexes_diff=0, real_delay=13
```

**Critical fact, confirmed by direct re-test:** reverting the eval command
to the **exact byte-identical configuration** of the one run that fully
succeeded (`--no-amp`, no `--num-steps` override — i.e. the model's trained
default of 10 — no RTC/`--inference.type=sync` default) was run again and
**still produced zero movement.** The config was now identical to the one
success, yet it failed anyway. This is the single most important fact in
this report: **no CLI flag or config value found so far distinguishes a
working run from a failing one**, which means whatever is wrong is either
(a) something that varies at runtime despite an identical launch command
(e.g. the actual observation/scene state at trial start, timing races,
hardware state), or (b) a bug that is simply always present and the one
success was a fluke along some other axis not yet identified.

## 8. Everything tested and RULED OUT, with the actual evidence

Each of these was eliminated by direct measurement or direct source-code
reading — not by assumption. Listed so the next investigation doesn't
re-tread them.

1. **RTC (Real-Time Chunking) inference backend** (`--inference.type=rtc`).
   A/B tested directly against sync: RTC produces a *different* failure —
   the arm moves for about 1 second then snaps back to its start pose and
   freezes there — not the same bug. RTC was reverted to off (sync is now
   the default in `eval_completion_rate.py`). Not the cause of the zero-
   movement bug, though worth keeping in mind as a separate, real
   regression in LeRobot's RTC chunk-blending for this policy/task.

2. **`--policy.use_amp` (mixed-precision autocast).** Toggled on/off
   directly — no observed effect on whether the robot moves.

3. **`--policy.num_steps` (flow-matching denoising steps per chunk,
   default 10).** Tried reducing to 5 and to 3. At 3 the robot definitively
   did not move at all ("it is not moving at all") — below some minimum
   viable denoising-convergence floor. Reverting all the way back to the
   trained default of 10 (no override) was the "exact byte-identical
   config" re-test in §7, and it **still** produced zero movement. So this
   flag is not the explanation either, in either direction.

4. **Camera read speed.** Measured directly with a tight timing loop calling
   `read_latest()` on all three camera objects — **~950 Hz** sustained read
   rate on all three. The cameras are not the bottleneck; 950 Hz is far
   above the 30 Hz control loop target.

5. **USB topology / bandwidth contention.** Checked live via `lsusb -t`
   (full output preserved in §1) — the polarization camera and the two RGB
   cameras are each on their own separate USB3 root controller. No shared
   hub, no contention.

6. **Visual/environmental drift.** Compared fresh live camera captures
   (front/wrist/polarization) directly against reference images saved
   during training-data recording — no obvious lighting/framing/focus
   difference found.

7. **Unseeded randomness in SmolVLA's flow-matching noise sampling.**
   SmolVLA's action sampling (`sample_noise()` in
   `src/lerobot/policies/common/flow_matching.py`) uses `torch.normal(...)`
   with no fixed seed anywhere in the inference path, and `lerobot-rollout`
   exposes no `--seed` flag for it. Hypothesis: maybe the random draw itself
   is what makes some runs succeed and others fail. **Tested directly**: loaded
   the actual trained checkpoint
   (`SmolVLAPolicy.from_pretrained(...)` + its real pre/post-processors),
   captured one real observation from the physical robot and all 3 cameras
   (read-only, no robot motion commanded), then called
   `policy.select_action()` five times with `policy.reset()` +
   `torch.manual_seed(0..4)` before each call, on the **identical** input.
   Result — per-joint action values across the 5 seeds:
   ```
   seed=0: [ -27.9  -102.43   94.43   62.1    20.44    2.55]
   seed=1: [ -27.73 -102.66   94.11   61.92   20.51    2.66]
   seed=2: [ -27.78 -102.4    94.2    62.03   20.52    2.19]
   seed=3: [ -27.8  -102.18   94.36   62.19   20.49    2.3 ]
   seed=4: [ -27.75 -102.75   94.23   62.14   20.6     2.24]
   per-dimension std across seeds: [0.059, 0.201, 0.115, 0.094, 0.051, 0.183] (degrees)
   ```
   Std of 0.05–0.2 degrees per joint across different random seeds, on an
   identical input, is far too small to explain the difference between a
   full successful pick-and-place (which requires tens of degrees of real
   motion) and zero movement. **This rules out inference randomness as the
   explanation for the bimodal success/failure pattern.** (Caveat: this
   test used one arbitrary real observation — robot's resting pose, not a
   staged task scene with the cup placed — not a captured frame from an
   actual failing *or* succeeding eval trial. It proves seed-variance is
   small in general, not that it's small specifically at the moment of a
   real trial's first inference call.)

8. **The "Control loop is running slower..." warning as the literal cause
   of frozen motion.** This was the most emotionally loaded assumption
   during debugging, because the warning and the twitch symptom appear
   together. Directly read the source
   (`src/lerobot/utils/action_interpolator.py`,
   `src/lerobot/utils/cycle_timer.py`). At the settings actually used in
   every eval run (`--inference.type=sync`, no RTC, no interpolation
   multiplier — i.e. `ActionInterpolator(multiplier=1)`):
   `needs_new_action()` is defined as `self._idx >= len(self._buffer)`, and
   at multiplier 1 the buffer always holds exactly one action which is
   immediately consumed, so this is **mathematically always `True` on every
   single control tick** — the loop being slow (low Hz) never causes a
   skipped inference call, a stale/cached action to get resent, or any
   other code-level "freeze" behavior. The warning (emitted in
   `CycleTimer.wait()`, `src/lerobot/utils/cycle_timer.py` line ~407) is
   purely a cadence/timing *report* — it does not gate, skip, or alter what
   gets sent to the robot. **Conclusion: the warning cannot be the
   mechanism that freezes the robot.** It may still share a root cause with
   the freeze (e.g. heavy per-tick SmolVLA inference time causing both a
   slow loop *and*, separately, something about slow/late observations
   feeding into a bad prediction) — but the two are not causally linked the
   way they look like they are from the logs.

9. **Checkpoint drift** (eval accidentally picking up a different/still-
   training checkpoint across runs). Checked the local HF Hub cache for
   `Ishaan-codes11/smolvla_pick_place_glass_cup_pol_trimmed` — single pinned
   revision (`c9f046965fb41eef9f0117bb0f2ecffe660b5f68`), single snapshot.
   No training process was running concurrently with any of the recent eval
   trials (`pgrep -af lerobot-train` returns nothing). Ruled out.

10. **A hard clip/clamp-to-training-range safety step** in the policy's
    pre/post-processor pipeline (hypothesis: if the robot's start pose at
    trial time is slightly outside the training envelope on some joint, a
    boundary clamp could pin that joint and stall the whole chunk).
    Directly inspected the actual shipped pipeline configs
    (`policy_preprocessor.json` / `policy_postprocessor.json` in the HF Hub
    cache for this checkpoint) — the only steps are `normalizer_processor`
    / `unnormalizer_processor` using plain **mean/std** normalization
    (`norm_map: {STATE: MEAN_STD, ACTION: MEAN_STD}`), no min/max clip step
    of any kind. Ruled out — there is no clamp that could mechanically pin
    a joint at a boundary.

11. **`--robot.max_relative_target`** (a real per-tick max-delta safety
    clamp that exists in `so_follower.py`/`config_so_follower.py`, which
    *could* in principle produce near-zero effective movement if set too
    small). Checked: this field defaults to `None` (disabled) and is never
    set by `eval_completion_rate.py`'s `build_command()`. Not in play for
    any of these eval runs. Ruled out for the commands actually used, but
    worth double-checking if the other engineer's reproduction command
    differs from the ones in §6.

## 9. UPDATE — real action log captured from an actual zero-movement trial

The `LEROBOT_ACTION_LOG` hook from the previous section of this report **has
now been run** against a real trial (`--num-trials 1`, same checkpoint, same
command as §6). Full run log and the resulting 861-line action log were
captured. This section supersedes the "not yet run" framing below — the
test has been run, and it gives a direct, measured answer.

### 9a. The cadence warning fully explained, and confirmed harmless by itself

The run's final cadence summary:
```
effective cadence: 28.68 Hz over 30.0 s measured
ticks over the 33.3 ms work budget: 17/860 (2.0%) — work mean 5.7 ms, worst 94.4 ms
loop-body steps (share of measured work):
  infer   mean 3.95 ms · worst 316.18 ms · 65.1% of work · 861 calls
```
17 of 860 ticks (2.0%) exceeded budget — and `861 ticks / n_action_steps(=50)`
≈ **17.2**, an exact match to the chunk count. This confirms precisely what
§8.8 theorized: once per SmolVLA chunk boundary (every 50 ticks), the full

**Independently re-verified from raw timestamps, not just the printed
summary** (prompted by a second opinion questioning whether the live
warning's Hz and the whole-run average Hz were really consistent — a fair
thing to double-check rather than take on faith): parsed the raw per-tick
timestamps in the `LEROBOT_ACTION_LOG` output directly. All 17 abnormal
gaps land at tick indices 50, 100, 150, ..., 850 — **every single one is an
exact multiple of 50**, zero exceptions. The gaps measured directly from
timestamps (117–123 ms) are consistently **~29 ms larger** than the
official warning's implied work time (88–94 ms) at every one of the 17
events (min 28.3 ms, max 29.9 ms — i.e. essentially constant). That 29 ms is
not a discrepancy to worry about: it is the *previous* (fast) tick's pacing
sleep leaking into a naive timestamp-to-timestamp measurement, which is
exactly what the run's own summary separately reports as "pacing headroom:
28.8 ms slept per tick." `CycleTimer`'s own "work" statistic deliberately
excludes sleep time by design (see its class docstring); a raw timestamp
diff does not. Once that's accounted for, the two measurements agree to
within ~1 ms on all 17 events. So: no actual inconsistency, and the
chunk-boundary explanation is now confirmed two independent ways (summary
stats, and raw timestamps), not asserted once and left unchecked.
VLM forward pass + 10-step flow-matching computation takes up to **316 ms**
against the 33 ms tick budget, producing exactly one warning per chunk. The
other 98% of ticks run fast (mean 5.7 ms). The live per-event WARNING lines
report only that one slow tick's instantaneous Hz (hence "10–11 Hz" printed
repeatedly) — they are not describing a sustained slowdown, which is why the
whole-run average (28.68 Hz) looks fine. **This is now a fully explained,
measured phenomenon, not a mystery** — but see 9b: it is not what's causing
zero movement.

### 9b. What the model itself actually commanded during this real trial

Parsed the 861-line `LEROBOT_ACTION_LOG` output (real current robot position
+ real predicted action, logged every control tick during the live run).
For each joint, the actual physical position range over the full 30 s, and
the model's own mean commanded delta from current position, averaged across
all 861 ticks:

| joint | actual position range over 30s | mean commanded delta from current |
|---|---|---|
| shoulder_pan.pos | 3.60° | +0.04° |
| shoulder_lift.pos | 2.20° | +0.28° |
| elbow_flex.pos | 0.70° | −0.86° |
| wrist_flex.pos | 3.69° | −0.26° |
| wrist_roll.pos | 7.12° | −0.22° |
| gripper.pos | 2.25° | −0.03° |

A real pick-and-place reach requires tens of degrees of travel. **The
model's own predicted action, logged directly off the real inference calls
during this real failing trial, never requested more than roughly 1° of
displacement from the current position, on any joint, on any tick, for the
entire 30-second trial.** This is not a case of a correct "reach for the
cup" command being dropped, clipped, or blocked somewhere in
`robot_action_processor` / `send_action()` — the command handed to that
pipeline was itself consistently small. The robot's actual physical motion
(0.7°–7.1° of drift per joint over 30s) is consistent with executing those
small commands, not with failing to execute larger ones.

**Conclusion: on this real trial, the zero-movement failure traces to the
policy's own predicted output, not to the inference engine, the action
interpolator, the cadence/timer mechanism, or the robot action-dispatch
path.** Every one of those was independently ruled out by code inspection in
§8; this is now confirmed from the opposite direction, with real measured
data from an actual failing run, not an offline reconstruction. The
remaining open question is *why* the model's own prediction stayed near-
identity for this scene/observation — that is a question about what the
model does with its visual/state input (§11 already lists camera-frame /
distribution-level next steps that are now the most promising ones to
pursue, since the inference-pipeline mechanics are no longer a live
suspect).

## 9c. A second reviewer's hypothesis, checked against real data: does trimming explain the OOD starting pose?

A second opinion on this report proposed a specific, well-formed hypothesis:
`trim_slow_starts.py` (§4) cut away each episode's first few frames of
near-stillness, so the model never saw "arm at true rest, now start
moving" — only "arm already partway into motion, continue." At eval, the
arm sits at (approximately) that trimmed-away true-rest pose, which is now
outside what training taught the model to respond to with real motion; a
well-fit model (loss ~0.027) then falls back to "copy current position,"
which is indistinguishable from zero movement. Proposed quick check: compare
the model's predicted action to the current pose — if they're within ~1°,
that confirms the model is predicting "stay put."

**That specific check is already answered, more strongly than the proposed
version, by §9b**: it asked to compare predictions against current pose
using the offline seed test; §9b did this with the *real* logged actions
from an *actual* failing trial, averaged across all 861 ticks, and found
exactly this — mean commanded deltas under ~1° on every joint for the
entire 30 s. That part of the hypothesis is now about as well-confirmed as
it can get.

**The specific causal claim (trimming is what put the eval start pose
out-of-distribution) was checked directly and is only weakly supported.**
Loaded both the untrimmed source dataset
(`Ishaan-codes11/pick_place_glass_cup_pol_20261115_165211`, 50 episodes,
13,393 frames) and the trimmed one, and compared, per episode, the actual
recorded joint state at (a) the untrimmed true frame 0, (b) the new trimmed
frame 0, against (c) this eval trial's actual starting pose (from the
§9 action log, tick 1: `[-26.73, -102.81, 95.30, 62.81, 20.26, 3.84]`).
Per-episode frames cut by trimming ranged 4–123 (mean ~27, out of
~270-frame episodes on average) — confirming trimming did remove a real,
non-trivial stretch of each episode, consistent with the hypothesis's
premise. But across all 50 episodes:

```
mean max-joint-diff, trimmed-frame0  vs eval start pose:   13.07°
mean max-joint-diff, untrimmed-frame0 vs eval start pose:  12.25°
mean max-joint-diff, trimmed-frame0 vs untrimmed-frame0:    8.06°  (what trimming itself shifted)
episodes where UNTRIMMED frame0 is closer to eval start:   29/50
episodes where TRIMMED frame0 is closer to eval start:     20/50 (1 tie)
```

The eval's actual starting pose is roughly **equally** far (~12–13°, by
max-per-joint) from both the trimmed and the untrimmed true-rest starting
poses — only a slim, inconsistent majority (29/50) favor the untrimmed
version being closer, and the average gap between the two comparisons is
under 1°. If trimming were specifically what created an out-of-distribution
starting pose at eval, the untrimmed frame-0 poses should be *consistently
and substantially* closer to this eval's start than the trimmed ones are —
that is not what the data shows. The more likely explanation suggested by
these numbers: the **original recordings' starting-pose coverage was
already narrow** (all 50 episodes' true frame-0 states cluster within a
limited spread, since one person hand-positioned the arm similarly each
time), and this eval trial's actual starting pose — itself just wherever
the arm was last left sitting, not a fixed canonical "home" position,
per `return_to_initial_position()` in `core.py` — happened to fall outside
that cluster by roughly the same margin whether or not trimming ever
happened. Trimming (which moves frame 0 by ~8° on average) is a real,
measurable effect, but it looks like a second-order contributor on top of
a pre-existing, broader start-pose coverage gap, not the sole or primary
cause.

This matters for the second opinion's proposed fix #2 ("retrain on
untrimmed data, or trim less") — the data above suggests that fix alone
may not fully close the gap, since even the untrimmed episodes' starting
poses aren't much closer to this particular eval's starting pose. **Fix #1
from the second opinion (manually pose the arm to match a training
episode's recorded start before a trial, see if SmolVLA then moves) is
still the right next cheap, decisive test** — it directly tests the
broader "out-of-distribution starting state" theory regardless of whether
trimming specifically is the cause or whether it's really about the
original data's start-pose diversity.

**The task-text cheap-check from the second opinion was also verified**:
the training dataset's stored task string and `eval_completion_rate.py`'s
default `--task` value are character-for-character identical —
`'Pick up the glass cup and place it in the red area.'` — confirmed by
direct string comparison (`task_str == eval_default` → `True`). Not the
cause.

## 9d. Checked directly: is the polarization camera itself the cause? (two separate angles — latency, and input statistics)

Prompted by a direct challenge: *this project is the only one where this
warning/failure has appeared, and the polarization camera is the only new
variable, so look at the implementation, not external plumbing.* That's a
fair instinct and worth checking precisely rather than arguing about in the
abstract — two genuinely separate mechanisms were checked, with real
numbers.

### 9d-i. Does the 3rd camera cause the Hz warning? Measured: mostly no.

Loaded both the OLD 2-camera checkpoint (`Ishaan-codes11/smolvla_pick_place_cup`,
the opaque-cup project, `front`+`wrist` only) and the NEW 3-camera checkpoint,
and timed real forced-fresh-chunk inference calls on the same GPU, same
method (`policy.reset()` before each call so every call does a full VLM +
flow-matching forward pass, not a queue pop):

```
OLD — 2 cameras (front+wrist):            mean 80.6 ms / chunk
NEW — 3 cameras (front+wrist+polarization): mean 87.9 ms / chunk
```

The polarization camera adds **~7 ms (~9%)** — real, but small. The far
bigger fact: the **old 2-camera model was already at 80.6 ms**, **2.4x**
over the 33.3 ms (30 Hz) budget, on this same hardware. That means the old
project's SmolVLA model would have hit the exact same "Control loop is
running slower" warning on every chunk boundary too, had anyone been
watching the logs for it — this isn't a new failure mode the camera
introduced, it's an existing SmolVLA-on-sync-inference property that
predates this project. The camera is a real but modest (9%) contributor to
a problem that was already present without it.

### 9d-ii. Is the polarization image itself a bad input to the vision encoder? Measured: yes, there's a large, real asymmetry — though its actual impact on behavior is still unconfirmed.

Checked SmolVLA's own image preprocessing directly
(`src/lerobot/policies/smolvla/modeling_smolvla.py`, `prepare_images()`,
lines 334–360): every camera image is resized/padded, then mapped from
`[0,1]` to `[-1,1]` with a single global `img * 2.0 - 1.0` — identical for
every camera, **no per-channel mean/std correction** (SigLIP, the vision
encoder SmolVLA uses, expects roughly this `[-1,1]` range, and natural
photos average near mid-gray, landing near 0 in that range).

Measured real pixel statistics from the actual training dataset (6 sampled
frames across episodes, `return_uint8=True`):
```
observation.images.front        mean 133.3 / 255
observation.images.wrist        mean 137.6 / 255
observation.images.polarization mean  25.2 / 255
```
The polarization overlay is **~5x darker** on average than the two natural-
image cameras. Mapped through SmolVLA's own `img*2-1`:
```
front:         ~+0.05   (near zero, as SigLIP's natural-image pretraining expects)
wrist:         ~+0.08
polarization:  ~-0.80   (deep in the dark end of SigLIP's input range)
```
This is **not** a missing-normalization bug — checked
`polarization_math.py`'s `compute_aolp_dolp_overlap()` directly, and it does
call `stretch_dolp_for_display()` (a per-frame 1st–99th-percentile contrast
stretch on the DoLP/Value channel) on every single frame, confirmed in
code. The darkness survives that stretch because of what the stretch
actually guarantees: only that the 1st/99th percentile *extremes* hit
0/255, not that the *bulk* of the frame is mid-toned. In this task's scenes,
most surfaces (table, arm, background) are weakly polarized and only the
glass cup's edges show strong DoLP — so after stretching, most pixels in
most frames still land low, because most of the real scene genuinely has
low degree-of-polarization. This is a physically faithful rendering of the
sensor data, not broken code — but it still produces an image whose overall
brightness statistic sits far outside what a vision encoder pretrained on
natural photographs was ever shown, with the other two cameras sitting
right in that expected range.

**This is a real, measured distributional asymmetry specific to how this
sensor's data is represented and fed into the model — a genuine
implementation-level finding, not external plumbing.** What's *not* yet
established is whether this is actually degrading the model's predictions
(as opposed to the vision encoder, which was fine-tuned on this data per
`--policy.freeze_vision_encoder=false`, having adapted to it during
training — fine-tuning on ~12,000 frames of one brightness regime may or
may not fully correct a systematic bias that large). That is the next
concrete, implementation-level thing to test, not an abstract one:

**Suggested cheap test**: re-center the Value channel in
`compute_aolp_dolp_overlap()` so the *bulk* of each frame lands near
mid-tone (e.g. anchor the stretch to a lower/raised output range, such as
mapping stretched DoLP to `[60, 255]` instead of `[0, 255]`, or stretching
around the frame's median rather than its 1st/99th percentiles) — then
either re-run inference on the existing checkpoint with frames built this
new way (to see whether behavior changes even without retraining, which
would be surprising but cheap to rule out) or, more rigorously, retrain
SmolVLA on a dataset rebuilt with the brightened overlay and compare.

## 10. One more real data point: ACT does not show this bug the same way

The same dataset, same 3 cameras, same hardware, same eval harness, run
against the **ACT** checkpoint (`Ishaan-codes11/act_pick_place_glass_cup_pol_trimmed`)
does **not** show this strict zero/full bimodal pattern — it produces
partial completion rates (reported once as roughly 40% completion across a
set of trials) without freezing to exactly zero movement. This is a real
difference between the two policies on identical hardware/data, and is
likely a useful clue (e.g. something about SmolVLA's VLM-forward-pass +
10-step flow-matching chunk computation specifically, vs. ACT's simpler
single-forward-pass chunking) — but the actual mechanism connecting that
architectural difference to the zero-movement bug has not been identified.

## 11. Suggested next steps for whoever picks this up

§9 already settled the question this list originally opened with: on a real
captured trial, the logged actions themselves were near-identity (mean
commanded delta from current position under ~1° on every joint, for the
full 30 s) — not real movement commands getting lost downstream. So the
inference→interpolator→action-processor→robot pipeline is no longer a live
suspect; what's left is specifically about what the model does with its
input on this scene. Concretely:

1. Capture the actual camera frames (all 3) and robot state at the first
   few ticks of a real zero-movement trial — the `LEROBOT_ACTION_LOG` hook
   gives joint values per tick, but does not currently dump images; add an
   equivalent image dump (same gate pattern, e.g. `LEROBOT_FRAME_DUMP_DIR`)
   at the same call site (`send_next_action` /
   `src/lerobot/rollout/strategies/core.py`) or inside
   `SyncInferenceEngine.get_action` (`src/lerobot/rollout/inference/sync.py`).
   Compare those frames directly against (a) frames from the one known
   success, and (b) representative frames from the training dataset —
   looking specifically for anything a human might not notice but that
   could put the input outside the training distribution (color
   balance/white-balance drift on the polarization overlay in particular,
   since its auto-exposure is software-driven and re-runs fresh on every
   process launch — see `_run_auto_exposure()` in
   `camera_aravis_polarization.py` — meaning each trial's polarization
   camera output could differ slightly from both training-time and from
   other eval trials in ways the front/wrist RGB cameras don't).
2. Get an `LEROBOT_ACTION_LOG` capture from a trial that *succeeds* (reproduce
   if at all possible) and diff it against the failing one in §9b — same
   joints, same metric (mean commanded delta from current) — to see whether
   a success trial shows a clearly larger, sustained displacement from the
   very first ticks, which would pin down how early in the trial the
   model's behavior diverges.
3. Consider whether SmolVLA's chunking (one VLM forward pass + 10
   flow-matching steps, computed once every `n_action_steps=50` ticks) means
   a *single* bad/borderline inference call at the very start of a trial
   could determine the ENTIRE trial's outcome, with no later tick able to
   recover from it within that 50-tick chunk — which would make the bug
   effectively a function of whatever the model saw in that one critical
   first call, and would explain why identical launch commands can still
   produce different outcomes.
