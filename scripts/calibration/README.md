# Calibration scripts

One-off fixes discovered during SO-101 gripper calibration (see
`docs/setup/session_notes_2026-09.md` for the motor-ID/calibration story
these came out of).

- `rehome_follower_gripper.py` — re-home the follower gripper.
- `recalibrate_gripper.py` — full interactive re-sweep of gripper range of motion.
- `recalibrate_follower_gripper_full.py` — full follower recalibration (all joints, not just gripper).
- `fix_gripper_open_limit.py` — patch only the gripper's open-side limit (`range_min`) without touching the close-side fix or homing offset.
- `widen_gripper_close_limit.py` — patch only the gripper's close-side limit, widening it so the gripper closes further/tighter, without touching the open-side limit or homing offset. Auto-detects whether `range_min` or `range_max` is the close side from an actual reading (don't assume — confirmed on this follower that `range_max` is the OPEN side, `range_min` is CLOSE, the opposite of what older scripts here assumed). Use when the gripper isn't closing tight enough (e.g. an object sliding out of the grip). Opposite direction from `apply_historical_gripper_close_limit.py` below.
- `fix_leader_gripper_range.py` — leader-side gripper range fix.
- `apply_historical_gripper_close_limit.py` — reapply a previously-determined close-side limit (narrowed to prevent overload) to a freshly-calibrated gripper.

Run any of these with `--help` for exact usage; each has a usage example in
its own docstring.
