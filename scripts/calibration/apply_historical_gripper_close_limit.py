#!/usr/bin/env python3
"""Set the FOLLOWER gripper's range_max to the most-closed raw position it
was ever actually commanded to during the pre-power-cycle combo11 training
recording (14,235 frames, repo Ishaan-codes11/pick_place_glass_cup_combo11_
20261207_20261208_224323) -- found by mining the recorded `action` array,
NOT by a fresh physical measurement.

Why this value specifically: the dataset's gripper.pos action never exceeded
72.74168% of the OLD [range_min=1680, range_max=2749] calibrated range (the
stored max across every episode, every frame). range_min/range_max in the
calibration file were never touched by rehome_follower_gripper.py (only
homing_offset changed), so this percentage converts through the SAME
unnormalize formula the bus itself uses (motors_bus.py _unnormalize,
RANGE_0_100, drive_mode=0):

    raw = int((pct / 100) * (range_max - range_min) + range_min)
        = int((72.74168 / 100) * (2749 - 1680) + 1680)
        = 2457

This is a pure historical lookup, not a re-sweep: 2457 is a point the real
robot, under real teleoperation, actually reached and gripped a real glass
cup at repeatedly -- it was simply never the full 2749. Narrowing range_max
to it can only make the follower LESS willing to over-close than today's
2749 ceiling, never more, so it carries no new overload risk versus the
pre-power-cycle setup. range_min and homing_offset are left completely
untouched.

Run with:
    uv run python3 scripts/calibration/apply_historical_gripper_close_limit.py --port /dev/ttyACM1 --id my_follower
"""

import argparse

from lerobot.motors import MotorCalibration
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower

HISTORICAL_RAW_CLOSE_LIMIT = 2457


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

    if HISTORICAL_RAW_CLOSE_LIMIT >= old.range_max:
        print(
            f"Historical close limit ({HISTORICAL_RAW_CLOSE_LIMIT}) is not tighter than the "
            f"current range_max ({old.range_max}) -- nothing to narrow. Not writing anything."
        )
        return

    robot.bus.connect()
    if not robot.bus.is_calibrated:
        print("Bus calibration doesn't match the saved file; restoring it first.")
        robot.bus.write_calibration(robot.calibration)

    try:
        robot.calibration["gripper"] = MotorCalibration(
            id=old.id,
            drive_mode=old.drive_mode,
            homing_offset=old.homing_offset,
            range_min=old.range_min,
            range_max=HISTORICAL_RAW_CLOSE_LIMIT,
        )
        robot.bus.write_calibration(robot.calibration)
        robot._save_calibration()
        robot.configure()

        new = robot.calibration["gripper"]
        print(f"\nSaved. New FOLLOWER gripper calibration: range=[{new.range_min}, {new.range_max}] homing_offset={new.homing_offset}")
        print(f"(range_max changed from {old.range_max} to {new.range_max} -- the actual historical most-closed point; range_min and homing_offset untouched.)")
        print(f"Calibration file: {robot.calibration_fpath}")
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
