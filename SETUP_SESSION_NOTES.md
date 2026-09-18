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

## Next step (in progress as of this note)

Recording a dataset: task = "pick up the opaque cup and place it in the red area",
50 episodes × 30s, pushing to the Hugging Face Hub (requires `hf auth login` first, done
interactively by the user, not through the assistant).
