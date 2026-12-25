#!/usr/bin/env python3
"""Widen ONLY the gripper's close-side limit, leaving the open-side limit and
homing_offset completely untouched.

IMPORTANT: this does NOT assume range_min=open / range_max=close (several
other scripts in this directory, written in an earlier calibration session,
assumed range_max was always the close side -- confirmed WRONG for the
current calibration by direct measurement: opening the follower gripper all
the way reads ~2800, right next to today's range_max=2811, meaning range_max
is actually this unit's OPEN-side bound and range_min is the CLOSE-side one).
Rather than hardcode either assumption, this script reads the gripper's
actual raw position at your requested close point and compares it to BOTH
stored bounds -- whichever one it's closer to is treated as the close side,
and only that one gets patched. This makes it correct regardless of which
way a given gripper's calibration happens to be oriented.

This project has previously gone the OTHER direction on purpose --
apply_historical_gripper_close_limit.py deliberately NARROWED the close-side
value to avoid motor overload/stall against a rigid object (see that
script's docstring). Use this one only when the current close limit is
demonstrably too conservative (e.g. a glass cup visibly sliding out of the
grip), and close by hand ONLY until the gripper would firmly hold the
object -- NOT all the way to the gripper's hard mechanical stop. Closing
past the point where the jaws meet real resistance risks the exact
overload/stall that the close limit was previously narrowed to avoid.

Run with:
    uv run python3 scripts/calibration/widen_gripper_close_limit.py --port /dev/ttyACM1 --id my_follower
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
    print("(homing_offset is left untouched by this script; only ONE of range_min/range_max will be patched.)")

    robot.bus.connect()
    if not robot.bus.is_calibrated:
        print("Bus calibration doesn't match the saved file; restoring it first.")
        robot.bus.write_calibration(robot.calibration)

    try:
        with robot.bus.torque_disabled(["gripper"]):
            input(
                "\nClose the gripper by hand to the tighter point you want it to stop at -- firm "
                "enough to hold the object without sliding out, but NOT all the way to the "
                "gripper's hard mechanical stop -- then press ENTER...\n"
            )
            raw_pos = int(robot.bus.sync_read("Present_Position", ["gripper"], normalize=False)["gripper"])

        dist_to_min = abs(raw_pos - old.range_min)
        dist_to_max = abs(raw_pos - old.range_max)
        close_side = "range_min" if dist_to_min < dist_to_max else "range_max"
        print(
            f"\nRead raw close position: {raw_pos} "
            f"(current range_min={old.range_min}, range_max={old.range_max}) "
            f"-- closer to {close_side}, treating that as the close-side bound."
        )

        if close_side == "range_min":
            if raw_pos >= old.range_min:
                print(
                    "This reading is NOT lower than the current range_min, so it wouldn't actually "
                    "widen the close limit. Not writing anything -- check the gripper really closed "
                    "further than today's limit before pressing ENTER, then try again."
                )
                return
            new_min, new_max = raw_pos, old.range_max
        else:
            if raw_pos <= old.range_max:
                print(
                    "This reading is NOT higher than the current range_max, so it wouldn't actually "
                    "widen the close limit. Not writing anything -- check the gripper really closed "
                    "further than today's limit before pressing ENTER, then try again."
                )
                return
            new_min, new_max = old.range_min, raw_pos

        robot.calibration["gripper"] = MotorCalibration(
            id=old.id,
            drive_mode=old.drive_mode,
            homing_offset=old.homing_offset,
            range_min=new_min,
            range_max=new_max,
        )
        robot.bus.write_calibration(robot.calibration)
        robot._save_calibration()
        robot.configure()

        new = robot.calibration["gripper"]
        print(f"\nSaved. New FOLLOWER gripper calibration: range=[{new.range_min}, {new.range_max}] homing_offset={new.homing_offset}")
        print(f"({close_side} changed -- the other bound and homing_offset were left untouched.)")
        print(f"Calibration file: {robot.calibration_fpath}")
        print(
            "\nNote: a policy trained before this change learned actions relative to the OLD "
            "close-side value -- its 'fully closed' command now maps to a tighter physical position "
            "than it saw during data collection/training. This is the intended fix for a cup sliding "
            "out, but if grip behavior looks different than expected during eval, this is why."
        )
    finally:
        robot.disconnect()


if __name__ == "__main__":
    main()
