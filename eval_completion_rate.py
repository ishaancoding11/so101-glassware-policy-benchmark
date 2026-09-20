#!/usr/bin/env python
"""Run a trained policy for N single-attempt trials on the real robot, asking after
each one whether it succeeded, and report the completion rate.

Example:
    uv run python eval_completion_rate.py \\
        --policy-path Ishaan-codes11/smolvla_pick_place_cup \\
        --num-trials 15
"""

import argparse
import select
import signal
import subprocess
import sys

FRONT_CAM = "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0"
WRIST_CAM = "/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0"


def build_command(args: argparse.Namespace) -> list[str]:
    cam_spec = "type: opencv, index_or_path: {path}, width: 640, height: 480, fps: 30"
    cameras = "{{ front: {{{front}}}, wrist: {{{wrist}}} }}".format(
        front=cam_spec.format(path=FRONT_CAM),
        wrist=cam_spec.format(path=WRIST_CAM),
    )
    return [
        "uv", "run", "lerobot-rollout",
        "--strategy.type=base",
        f"--policy.path={args.policy_path}",
        f"--robot.type={args.robot_type}",
        f"--robot.port={args.robot_port}",
        f"--robot.id={args.robot_id}",
        f"--robot.cameras={cameras}",
        f"--task={args.task}",
        f"--duration={args.duration}",
        f"--display_data={str(args.display_data).lower()}",
    ]


def run_trial(command: list[str]) -> int:
    """Run one rollout, letting the user press ENTER to end it early.

    An early ENTER sends SIGINT (same as Ctrl+C) so the rollout's own graceful
    shutdown runs (stop inference, return the robot to a safe position) instead
    of abruptly killing it mid-motion.
    """
    process = subprocess.Popen(command)
    print("(press ENTER at any time to skip the rest of this trial)")
    while process.poll() is None:
        ready, _, _ = select.select([sys.stdin], [], [], 0.2)
        if ready:
            sys.stdin.readline()
            print("Skipping ahead — letting the rollout shut down gracefully...")
            process.send_signal(signal.SIGINT)
            break
    process.wait()
    return process.returncode


def ask_success(trial_num: int) -> bool:
    while True:
        answer = input(f"Trial {trial_num}: success? (y/n): ").strip().lower()
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        print("Please answer y or n.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-path", required=True, help="HF repo id or local checkpoint path")
    parser.add_argument("--robot-type", default="so101_follower")
    parser.add_argument("--robot-port", default="/dev/ttyACM1")
    parser.add_argument("--robot-id", default="my_follower")
    parser.add_argument("--task", default="Pick up the opaque cup and place it in the red area.")
    parser.add_argument("--num-trials", type=int, required=True)
    parser.add_argument("--duration", type=int, default=30, help="Seconds per trial")
    parser.add_argument("--display-data", dest="display_data", action="store_true", default=True)
    parser.add_argument("--no-display-data", dest="display_data", action="store_false")
    args = parser.parse_args()

    command = build_command(args)
    results: list[bool] = []

    for trial in range(1, args.num_trials + 1):
        print(f"\n=== Trial {trial}/{args.num_trials} ===")
        input("Set up the workspace, then press ENTER to start the rollout...")
        returncode = run_trial(command)
        if returncode != 0:
            print(f"Trial {trial} crashed (exit code {returncode}). Not counted.", file=sys.stderr)
            retry = input("Retry this trial? (y/n): ").strip().lower()
            if retry in ("y", "yes"):
                returncode = run_trial(command)
                if returncode != 0:
                    print("Retry also crashed, skipping this trial.", file=sys.stderr)
                    continue
            else:
                continue

        results.append(ask_success(trial))
        successes_so_far = sum(results)
        print(f"Running tally: {successes_so_far}/{len(results)} "
              f"({100 * successes_so_far / len(results):.0f}%)")

    if not results:
        print("\nNo completed trials.")
        return

    successes = sum(results)
    total = len(results)
    print(f"\n=== Final completion rate: {successes}/{total} ({100 * successes / total:.0f}%) ===")


if __name__ == "__main__":
    main()
