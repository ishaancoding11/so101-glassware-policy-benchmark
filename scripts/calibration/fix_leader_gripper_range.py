#!/usr/bin/env python3
"""Fix the LEADER gripper's calibrated open-side limit (range_min) to match
where the leader can ACTUALLY be pushed open by hand.

Why the leader, not the follower: lerobot-teleoperate's default action
pipeline is a plain IdentityProcessorStep on both the teleop and robot side
(confirmed directly in src/lerobot/processor/factory.py) -- the leader's
normalized position is sent straight through to the follower with no extra
transform. That mapping is percentage-based off each side's OWN calibrated
range. If the follower's own stored limiter is already correct, but the
leader's stored range_min doesn't match what the leader can really reach by
hand, the leader can never generate a true 100% signal -- so the follower
never gets commanded past some partial percentage of ITS OWN (correct)
range, even though nothing is wrong with the follower's calibration at all.

Unlike fix_gripper_open_limit.py (follower), this SETS the measured value
directly rather than only widening -- there's no overload/safety concern on
the leader side (it never grips anything under load), so the goal here is
just to match physical reality, whichever direction that turns out to be.

Run with:
    uv run python3 scripts/calibration/fix_leader_gripper_range.py --port /dev/ttyACM0 --id my_leader
"""

import argparse

from lerobot.motors import MotorCalibration
from lerobot.teleoperators.so_leader.config_so_leader import SOLeaderTeleopConfig
from lerobot.teleoperators.so_leader.so_leader import SOLeader


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Leader arm serial port, e.g. /dev/ttyACM0")
    parser.add_argument("--id", required=True, help="Leader calibration id, e.g. my_leader")
    args = parser.parse_args()

    config = SOLeaderTeleopConfig(port=args.port, id=args.id)
    leader = SOLeader(config)

    if "gripper" not in leader.calibration:
        raise SystemExit(f"No existing calibration found for '{args.id}'.")
    old = leader.calibration["gripper"]
    print(f"Current LEADER gripper calibration: range=[{old.range_min}, {old.range_max}] homing_offset={old.homing_offset}")

    leader.bus.connect()
    if not leader.bus.is_calibrated:
        print("Bus calibration doesn't match the saved file; restoring it first.")
        leader.bus.write_calibration(leader.calibration)

    try:
        with leader.bus.torque_disabled(["gripper"]):
            input("\nOpen the LEADER gripper all the way by hand, to its true physical limit, then press ENTER...")
            raw_pos = leader.bus.sync_read("Present_Position", ["gripper"], normalize=False)["gripper"]

        new_min = int(raw_pos)
        print(f"\nRead raw open position: {new_min} (current stored range_min: {old.range_min})")
        if new_min == old.range_min:
            print("No change -- the leader was already reaching the stored limit. Nothing to fix here.")
            return

        leader.calibration["gripper"] = MotorCalibration(
            id=old.id,
            drive_mode=old.drive_mode,
            homing_offset=old.homing_offset,
            range_min=new_min,
            range_max=old.range_max,
        )
        leader.bus.write_calibration(leader.calibration)
        leader._save_calibration()
        leader.configure()

        new = leader.calibration["gripper"]
        print(f"\nSaved. New LEADER gripper calibration: range=[{new.range_min}, {new.range_max}] homing_offset={new.homing_offset}")
        print(f"Calibration file: {leader.calibration_fpath}")
    finally:
        leader.disconnect()


if __name__ == "__main__":
    main()
