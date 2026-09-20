# SO-101 setup session notes — 2026-09-17

Record of a debugging/setup session, kept for reference if something goes wrong later.

## Starting problem

`lerobot-calibrate` failed with "Incorrect status packet" on id=5. Initial assumption: all
motors on the daisy chain shared the same default Feetech ID (a common issue when IDs were
never assigned), which would require isolating motors one at a time via `lerobot-setup-motors`
to fix (see `SerialMotorsBus.setup_motor()` in `src/lerobot/motors/motors_bus.py`).

## Diagnosis

Scanned both buses read-only with `FeetechMotorsBus.scan_port()` / repeated `ping()`
(see `src/lerobot/motors/feetech/feetech.py`):

- Follower (`/dev/ttyACM1`) and leader (`/dev/ttyACM0`) both already had **unique IDs 1–6**
  (`shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper` → ids 1–6),
  all `sts3215` (model number 777).
- 30 pings per motor per arm: 0 failures. No duplicate-ID collision existed.

**Root cause was not the motors at all.** `lerobot-calibrate` on the PATH resolved to a stale
`conda base` env install (Python 3.14) whose `draccus` version is incompatible with Python
3.14's stricter `argparse` (`str | None` not callable as a `type=`), so it crashed before
even reaching motor communication. The project's own `uv`-managed venv (Python 3.12,
`draccus==0.8.0`) works fine.

**Fix: always invoke lerobot CLIs via `uv run` from the repo root**, e.g.
`uv run lerobot-calibrate ...`, not the bare command (which may resolve to a different conda
env on this machine).

## Extras installed into `.venv`

```bash
uv sync --locked --extra feetech --extra viz
```

(`feetech` for `scservo_sdk`/motor bus; `viz` for `rerun-sdk`, needed by `--display_data=true`.)

## Calibration completed

- Follower: `--robot.id=my_follower` → saved to
  `~/.cache/huggingface/lerobot/calibration/robots/so_follower/my_follower.json`
- Leader: `--teleop.id=my_leader` → saved to
  `~/.cache/huggingface/lerobot/calibration/teleoperators/so_leader/my_leader.json`

These live in the host's HF cache (not tracked in this repo) — they're machine-local, not
portable to another computer. If they go missing, recalibration is a ~1 min physical process
(move to center, press Enter, sweep every joint through range, press Enter).

Teleoperate sanity check (`lerobot-teleoperate`) ran cleanly afterward: ~43–60 Hz loop, no
comm errors, rerun visualization serving on `127.0.0.1:9876`.

## Cameras

`lerobot-find-cameras opencv` detected two:

- `/dev/video0` → **"front"** — wide scene view of the table/workspace.
- `/dev/video2` → **"wrist"** — close-up near the gripper, aimed at the manipulation target.
  Currently has a noticeable orange color-balance tint; not blocking, but worth a white-balance
  check later if it affects policy training.

(`/dev/video1` and `/dev/video3` are the same two physical cameras' secondary V4L2 nodes —
not separate cameras.)

## Ports

`/dev/ttyACM0` = leader, `/dev/ttyACM1` = follower, as of this session. USB enumeration order
isn't guaranteed stable across reboots/replugging — re-run `lerobot-find-port` if commands
suddenly can't find a device.

## Recording session: pick_place_cup

Dataset: `Ishaan-codes11/pick_place_cup_20260918_221239` (`hf auth login` done via browser
device flow). Task: "Pick up the opaque cup and place it in the red area." 50/50 episodes,
11622 frames, pushed to the Hub.

Getting to 50 took 3 attempts due to intermittent camera USB dropouts (`errno=19 No such
device`), not user error — `lerobot-record` correctly pushed whatever was recorded each
time it died, and `--resume=true --dataset.root=<local dataset dir>` (repo_id must be the
full stamped one, e.g. `..._20260918_221239`) picked up where it left off.

**Root cause of the drops**: both cameras (`Innomaker-U20CAM-720P` front,
`icspring camera` wrist) share one physical USB 2.0 hub (`lsusb -t` → Genesys Logic hub on
Bus 003, 480Mbit shared). Two simultaneous UVC streams on one hub, worsened by the CPU
spike from the SVT-AV1 encoder kicking in right as each episode ends, is enough to knock a
camera off the bus. **Fix for next time**: move one camera to a different USB port —
several root controllers on this machine have nothing attached (buses 5/6/7/8 in
`lsusb -t`), likely free physical ports.

**Also learned**: `/dev/videoN` numbering shifts when a camera re-enumerates after a drop
(e.g. wrist camera went from `/dev/video2` to `/dev/video3`). Use the stable
`/dev/v4l/by-id/usb-<vendor>_<model>_<serial>-video-index0` symlinks in
`--robot.cameras` instead of `/dev/videoN` to avoid re-diagnosing this every time.

Extra dependency needed for recording: `uv sync --locked --extra dataset` (on top of
`feetech` + `viz` installed earlier) — `lerobot-record` imports `datasets` at module load.

## Next steps

Per `AGENT_GUIDE.md` §4.7–4.9: visualize the dataset before training (look for missing
frames, camera blur, unreachable targets), sanity-check with `lerobot-replay`, then
`lerobot-train`.

## Training: SmolVLA and π0.5

Trained SmolVLA (30k steps, batch 8, vision encoder unfrozen per §7.6, effective batch 8)
to completion — final loss 0.041, pushed to `Ishaan-codes11/smolvla_pick_place_cup`. Two
mid-run kills from this machine's tight 29GB system RAM (not GPU VRAM, which stayed under
14GB/32GB) during/after checkpoint saves — both times the run had already finished and
saved before the kill hit, so `--resume=true --config_path=<checkpoint>/pretrained_model/train_config.json`
picked up cleanly from the last checkpoint. Killing the leftover `rerun_cli` server process
between attempts helped free headroom.

π0.5 training is blocked: it needs `google/paligemma-3b-pt-224`, a **gated** HF model —
requires the account to request/accept access at
https://huggingface.co/google/paligemma-3b-pt-224 before `lerobot-train --policy.type=pi05`
will work. Not yet unblocked as of this note.

## Eval: completion-rate testing

Wrote `eval_completion_rate.py` (repo root) — wraps `lerobot-rollout --strategy.type=base`
in a loop: run one trial, ask y/n success, tally, repeat. Press ENTER mid-trial to skip
early (sends SIGINT for a graceful robot shutdown, not a hard kill). Real-hardware rollouts
have no built-in success signal (unlike sim `lerobot-eval`), so this manual-labeling loop is
the practical way to get a completion rate.

**First SmolVLA rollout finding — cup-position overfitting, confirmed visually**: sampled
rollout episode frames (front camera) showed the policy driving straight to the target
region even when the cup was placed somewhere else (never touching it) — because all 50
training episodes had the cup in virtually the same starting spot, the model learned a
fixed trajectory shape rather than true visual servoing to the cup. Matches
`AGENT_GUIDE.md` §5.5's "start small, then extend" — next step is recording 10-15 more
episodes with the cup in varied positions.

**15-trial eval baseline for the as-trained SmolVLA model**: **8/11 (73%)** completion rate
(4 trials dropped/uncounted due to camera-hub USB crashes, not failures). Recorded before
adding the position-diversity episodes, so it's the number to compare future retraining
against.
