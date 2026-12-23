#!/usr/bin/env python3
"""Recalibrate only the follower's gripper joint, leaving the other 5 joints' saved
calibration untouched.

`lerobot-calibrate` always redoes the whole arm -- there's no CLI flag for a single
joint (see src/lerobot/scripts/lerobot_calibrate.py). This script instead loads the
existing calibration file (SOFollower's __init__ already does this), re-homes and
re-sweeps only the gripper via the same MotorsBus primitives
(`set_half_turn_homings` / `record_ranges_of_motion`) `calibrate()` uses internally --
both already accept a motor subset -- then merges the new gripper values back into the
otherwise-unchanged calibration dict and saves it.

Use this to set a gripper closed-limit that stops short of a rigid object's actual
width (e.g. a glass cup), so the servo physically can't drive past that point no
matter how hard it's commanded -- on top of the torque/current protection
SOFollower.configure() already applies to the gripper.

Run with:
    uv run python3 scripts/calibration/recalibrate_gripper.py --port /dev/ttyACM1 --id my_follower
"""

import argparse

from lerobot.motors import MotorCalibration
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Follower arm serial port, e.g. /dev/ttyACM1")
    parser.add_argument("--id", required=True, help="Follower calibration id, e.g. my_follower")
    args = parser.parse_args()

    config = SOFollowerRobotConfig(port=args.port, id=args.id, cameras={})
    robot = SOFollower(config)

    if "gripper" not in robot.calibration:
        raise SystemExit(
            f"No existing calibration found for '{args.id}' (or it has no 'gripper' entry). "
            "Run the full `lerobot-calibrate` at least once before using this script."
        )
    old = robot.calibration["gripper"]
    print(f"Existing gripper calibration: range=[{old.range_min}, {old.range_max}]  homing_offset={old.homing_offset}")

    robot.bus.connect()
    if not robot.bus.is_calibrated:
        # Servo lost its calibration (e.g. after the overload fault) -- restore the
        # known-good values for ALL joints before touching the gripper specifically.
        print("Bus calibration doesn't match the saved file; restoring it first.")
        robot.bus.write_calibration(robot.calibration)

    try:
        with robot.bus.torque_disabled(["gripper"]):
            input("\nMove the gripper to roughly the middle of its open/close range by hand, then press ENTER...")
            homing_offsets = robot.bus.set_half_turn_homings(["gripper"])

            print(
                "\nNow move the gripper through its full range by hand: open it all the way, "
                "then close it ONLY until it would just grip the glass cup firmly -- "
                "NOT all the way to its hard mechanical stop. Press ENTER when done."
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

        new = robot.calibration["gripper"]
        print(f"\nSaved. New gripper calibration: range=[{new.range_min}, {new.range_max}]  homing_offset={new.homing_offset}")
        print(f"Calibration file: {robot.calibration_fpath}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
