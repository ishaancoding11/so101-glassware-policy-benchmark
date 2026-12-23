#!/usr/bin/env python3
"""Widen ONLY the gripper's open-side limit (range_min), leaving range_max
(the deliberately-narrowed close-side overload fix) and homing_offset
completely untouched.

Unlike recalibrate_gripper.py (which re-homes and re-sweeps the WHOLE
range via record_ranges_of_motion -- both ends at once), this only reads
the raw position at true full-open and patches range_min directly. Re-running
the full interactive recalibration each time risks shifting the close-side
fix too (plausibly what happened between the last two recalibrations), since
a quick by-hand sweep may not hit the exact same extremes every time.

Run with:
    uv run python3 scripts/calibration/fix_gripper_open_limit.py --port /dev/ttyACM1 --id my_follower
"""

import argparse

from lerobot.motors import MotorCalibration
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    args = parser.parse_args()

    config = SOFollowerRobotConfig(port=args.port, id=args.id, cameras={})
    robot = SOFollower(config)

    if "gripper" not in robot.calibration:
        raise SystemExit(f"No existing calibration found for '{args.id}'.")
    old = robot.calibration["gripper"]
    print(f"Current gripper calibration: range=[{old.range_min}, {old.range_max}] homing_offset={old.homing_offset}")
    print("(range_max is the deliberate close-side overload fix -- left untouched by this script.)")

    robot.bus.connect()
    if not robot.bus.is_calibrated:
        print("Bus calibration doesn't match the saved file; restoring it first.")
        robot.bus.write_calibration(robot.calibration)

    try:
        with robot.bus.torque_disabled(["gripper"]):
            input("\nOpen the gripper all the way by hand, to its true physical limit, then press ENTER...")
            raw_pos = robot.bus.sync_read("Present_Position", ["gripper"], normalize=False)["gripper"]

        new_min = int(raw_pos)
        print(f"\nRead raw open position: {new_min} (current stored range_min: {old.range_min})")
        if new_min >= old.range_min:
            print(
                "This reading is NOT lower than the current range_min, so it wouldn't actually "
                "widen the open limit. Not writing anything -- check the gripper really reached "
                "its true full-open mechanical stop before pressing ENTER, then try again."
            )
            return

        robot.calibration["gripper"] = MotorCalibration(
            id=old.id,
            drive_mode=old.drive_mode,
            homing_offset=old.homing_offset,
            range_min=new_min,
            range_max=old.range_max,
        )
        robot.bus.write_calibration(robot.calibration)
        robot._save_calibration()
        robot.configure()

        new = robot.calibration["gripper"]
        print(f"\nSaved. New gripper calibration: range=[{new.range_min}, {new.range_max}] homing_offset={new.homing_offset}")
        print(f"Calibration file: {robot.calibration_fpath}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
