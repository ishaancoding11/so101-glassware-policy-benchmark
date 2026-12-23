#!/usr/bin/env python3
"""Full, one-shot re-calibration of ONLY the follower's gripper: re-homes it
AND records a fresh range_min/range_max by watching you move it, live --
the exact same procedure SOFollower.calibrate() runs for the whole arm
(so_follower.py), just scoped to the gripper so the other 5 joints (already
fine) aren't touched or re-swept.

What to do when it prompts you:
  1. "Move to the middle... press ENTER" -- put the gripper at roughly
     half-open and press Enter. This re-homes it.
  2. "Move through its entire range... press ENTER to stop" -- open it all
     the way, then close it all the way (no cup in it -- this is calibration,
     not gripping), a couple of times if you want. The live MIN/MAX columns
     update as you move it. Press Enter when you've hit both true physical
     ends.

That's it -- range_min/range_max are set directly from whatever extremes you
actually reached, and it's saved to the real calibration file (verified by
printing it back out at the end).

Run with:
    uv run python3 scripts/calibration/recalibrate_follower_gripper_full.py --port /dev/ttyACM1 --id my_follower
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
    print(f"Current FOLLOWER gripper calibration: range=[{old.range_min}, {old.range_max}] homing_offset={old.homing_offset}")

    robot.bus.connect()
    if not robot.bus.is_calibrated:
        print("Bus calibration doesn't match the saved file; restoring it first.")
        robot.bus.write_calibration(robot.calibration)

    try:
        with robot.bus.torque_disabled(["gripper"]):
            input("\nMove the gripper to roughly the MIDDLE of its open/close range by hand, then press ENTER...\n")
            homing_offsets = robot.bus.set_half_turn_homings(["gripper"])

            print(
                "\nNow move the gripper through its ENTIRE range -- open it all the way, "
                "then close it all the way (no cup in it). Recording live. Press ENTER to stop...\n"
            )
            range_mins, range_maxes = robot.bus.record_ranges_of_motion(["gripper"])

        robot.calibration["gripper"] = MotorCalibration(
            id=old.id,
            drive_mode=old.drive_mode,
            homing_offset=homing_offsets["gripper"],
            range_min=range_mins["gripper"],
            range_max=range_maxes["gripper"],
        )
        robot.bus.write_calibration(robot.calibration)
        robot._save_calibration()
        robot.configure()

        # Read the file back from disk to prove it actually saved, not just the in-memory object.
        reloaded = SOFollower(config)
        new = reloaded.calibration["gripper"]
        print(f"\nSaved and verified on disk. New FOLLOWER gripper calibration: range=[{new.range_min}, {new.range_max}] homing_offset={new.homing_offset}")
        print(f"Calibration file: {robot.calibration_fpath}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
