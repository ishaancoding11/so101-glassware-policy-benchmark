#!/usr/bin/env python3
"""Re-anchor ONLY the follower gripper's homing_offset (its position reference
point), leaving range_min/range_max completely untouched.

Why this, not another range tweak: a power cycle can shift a servo's
absolute position reference without changing how much physical travel it
has. homing_offset is that reference point; range_min/range_max are
expressed RELATIVE to it. If the reference shifted, the entire calibrated
range is misaligned by a constant amount -- not just one edge -- which
matches "leader max doesn't correspond to follower max" better than a
one-sided range error does. Patching range_min alone (fix_gripper_open_limit.py)
doesn't fix a shifted reference point; re-homing does, without needing to
re-sweep the already-correct range.

Run with:
    uv run python3 scripts/calibration/rehome_follower_gripper.py --port /dev/ttyACM1 --id my_follower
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
            input(
                "\nMove the gripper to roughly the MIDDLE of its open/close range by hand "
                "(same as the first step of a normal calibration), then press ENTER...\n"
                "(This only re-anchors the reference point -- range_min/range_max, the actual "
                "open/close limits, are NOT touched.)"
            )
            homing_offsets = robot.bus.set_half_turn_homings(["gripper"])

        robot.calibration["gripper"] = MotorCalibration(
            id=old.id,
            drive_mode=old.drive_mode,
            homing_offset=homing_offsets["gripper"],
            range_min=old.range_min,
            range_max=old.range_max,
        )
        robot.bus.write_calibration(robot.calibration)
        robot._save_calibration()
        robot.configure()

        new = robot.calibration["gripper"]
        print(f"\nSaved. New FOLLOWER gripper calibration: range=[{new.range_min}, {new.range_max}] homing_offset={new.homing_offset}")
        print(f"(homing_offset changed from {old.homing_offset} to {new.homing_offset}; range left exactly as it was.)")
        print(f"Calibration file: {robot.calibration_fpath}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
