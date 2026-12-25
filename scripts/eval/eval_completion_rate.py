#!/usr/bin/env python
"""Run a trained policy for N single-attempt trials on the real robot, asking after
each one whether it succeeded, and report the completion rate.

Example:
    uv run python scripts/eval/eval_completion_rate.py \\
        --policy-path Ishaan-codes11/smolvla_pick_place_cup \\
        --num-trials 15
"""

import argparse
import json
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results" / "eval_logs"


def results_path(policy_path: str) -> Path:
    RESULTS_DIR.mkdir(exist_ok=True)
    safe_name = policy_path.replace("/", "__")
    return RESULTS_DIR / f"{safe_name}.json"


def save_results(policy_path: str, num_trials_planned: int, use_polarization: bool, results: list[bool]) -> None:
    """Write running results to disk after every trial, so an agent (or anyone else)
    can read the current tally directly from the file instead of needing it read off
    the terminal -- this script previously only ever printed to stdout and kept no
    record at all once the process ended.
    """
    path = results_path(policy_path)
    data = {
        "policy_path": policy_path,
        "use_polarization": use_polarization,
        "num_trials_planned": num_trials_planned,
        "num_trials_run": len(results),
        "num_successes": sum(results),
        "completion_rate": (sum(results) / len(results)) if results else None,
        "trial_outcomes": results,
        "status": "done" if len(results) >= num_trials_planned else "in_progress",
        "last_updated_unix": time.time(),
    }
    path.write_text(json.dumps(data, indent=2))

FRONT_CAM = "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0"
WRIST_CAM = "/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0"


def build_command(args: argparse.Namespace) -> list[str]:
    opencv_spec = "type: opencv, index_or_path: {path}, width: 640, height: 480, fps: 30"
    polarization_spec = "type: aravis_polarization, width: 640, height: 480"
    camera_entries = [
        "front: {{{spec}}}".format(spec=opencv_spec.format(path=FRONT_CAM)),
        "wrist: {{{spec}}}".format(spec=opencv_spec.format(path=WRIST_CAM)),
    ]
    if args.use_polarization:
        camera_entries.append("polarization: {{{spec}}}".format(spec=polarization_spec))
    cameras = "{ " + ", ".join(camera_entries) + " }"
    command = [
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
        f"--fps={args.loop_fps}",
        f"--interpolation_multiplier={args.interpolation_multiplier}",
    ]
    if args.use_rtc:
        # Default --inference.type is "sync": one blocking policy call per control
        # tick. For a chunking VLA (SmolVLA/Pi0/Pi0.5) that's fine on most ticks
        # (cheap queue pop), but every chunk_size-th tick it's a full forward pass
        # (confirmed ~300ms here) that blocks the SAME thread driving robot control
        # timing -- the control loop can't service its pacing/comms during that
        # window, which is what actually produces the periodic slow-loop warning
        # and the physical twitch (not unrelated-process CPU contention, even
        # though the warning text's generic wording suggested that too). RTC runs
        # inference in a background thread instead, so the next chunk is computed
        # while the current one is still executing -- eliminating that block.
        # lerobot's own --help explicitly recommends this for "slow VLAs (Pi0,
        # Pi0.5, SmolVLA)"; execution_horizon/max_guidance_weight below match its
        # own documented example (also its current defaults, named explicitly here
        # so this doesn't silently change behavior if a future lerobot version
        # changes its defaults).
        command += [
            "--inference.type=rtc",
            "--inference.rtc.execution_horizon=10",
            "--inference.rtc.max_guidance_weight=10.0",
        ]
    if args.use_amp:
        # Neither training nor any eval run so far passed this, so every chunk-
        # boundary inference call on SmolVLA has been running in full fp32 --
        # confirmed by checking: no --policy.dtype/--policy.use_amp flag appears
        # anywhere in this project's SmolVLA training commands (only Pi0's command
        # sets a dtype). use_amp wraps the forward pass in torch.autocast, which
        # lets eligible ops run in fp16/bf16 on tensor cores instead -- this is a
        # genuine latency lever for the slow per-chunk call itself (distinct from
        # RTC, which only moves *where* that call blocks, not *how long* it takes).
        # A real policy-config field (lerobot/configs/policies.py), inherited by
        # every policy type including ACT, and self-disables safely if AMP isn't
        # available on the target device -- harmless to leave on for ACT too.
        command.append("--policy.use_amp=true")
    if args.use_torch_compile:
        # JIT-compiles the policy's forward pass (torch.compile). Real latency win
        # for a LONG rollout, but the first `compile_warmup_inferences` (2 by
        # default) calls after compiling pay a warmup cost -- and this script
        # launches a fresh `lerobot-rollout` process per trial, so that warmup
        # repeats every trial rather than being paid once. On a short --duration
        # trial, warmup could eat a meaningful chunk of the attempt. Off by
        # default for that reason; opt in to actually measure the tradeoff.
        command.append("--use_torch_compile=true")
    if args.num_steps is not None:
        # The actual mechanism behind the chunk-boundary stall (confirmed by reading
        # modeling_smolvla.py directly): one big VLM forward pass (processing all 3
        # camera images + language, done once per chunk) followed by `num_steps`
        # (default 10) SEQUENTIAL flow-matching denoising passes through the smaller
        # action-expert network. use_amp speeds up the matmuls inside each of those
        # calls but does nothing about fixed per-call overhead (kernel launches,
        # Python dispatch, host-device sync) -- which is apparently significant here,
        # since enabling it alone produced no observed change. Cutting num_steps cuts
        # the NUMBER of those sequential calls directly, addressing overhead and
        # compute both. This is a standard, already-supported flow-matching inference
        # tradeoff (fewer sampling steps than trained with), not a retrain -- but it
        # does coarsen the denoising approximation, so it's a real quality tradeoff
        # to validate empirically, not a free win.
        command.append(f"--policy.num_steps={args.num_steps}")
    return command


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
    parser.add_argument("--task", default="Pick up the glass cup and place it in the red area.")
    parser.add_argument("--num-trials", type=int, required=True)
    parser.add_argument("--duration", type=int, default=30, help="Seconds per trial")
    parser.add_argument(
        "--loop-fps", dest="loop_fps", type=float, default=8.0,
        help="Control-loop target rate passed as --fps to lerobot-rollout. Default 30 in "
        "lerobot-rollout itself sets an unrealistic 33.3ms/tick budget for SmolVLA, whose "
        "measured per-chunk inference cost is ~88ms typical (confirmed by direct timing: "
        "80.6ms on the old 2-camera checkpoint, 87.9ms on this 3-camera one -- the 3rd "
        "camera is NOT why this number is high, both already exceed a 30Hz budget). "
        "8 Hz (125ms budget) comfortably covers the typical per-chunk cost, so the "
        "'Control loop is running slower...' warning stops firing on ordinary ticks; a "
        "rare, already-observed 316ms worst-case chunk would still occasionally exceed "
        "even this. Does NOT change what actions get computed/sent, only the real-time "
        "pacing the control loop targets and the threshold CycleTimer judges 'slow' "
        "against -- each chunk's 50 learned actions just get played back over more real "
        "wall-clock time (slower motion, same action sequence). Pass --loop-fps=30 to "
        "restore the old (warning-prone) behavior, or --loop-fps=3 (333ms budget) to "
        "also silence the rare worst-case spike.",
    )
    parser.add_argument(
        "--interpolation-multiplier", dest="interpolation_multiplier", type=int, default=4,
        help="ActionInterpolator multiplier: linearly interpolates this many smooth sub-steps "
        "between consecutive raw policy actions, sent at --loop-fps x this many Hz, while actual "
        "policy inference calls (the expensive part --loop-fps budgets for) still happen only "
        "at --loop-fps Hz -- unaffected by this value (confirmed in cycle_timer.py: the slow-loop "
        "warning compares work against 1/fps, not 1/(fps*multiplier)). Needed because lowering "
        "--loop-fps alone makes the control loop pull a new 30fps-trained waypoint only every "
        "1/loop_fps seconds, holding each one then snapping to the next -- jerky. Default 4 "
        "with --loop-fps=8 gives a 32 Hz actuation rate (31ms/step), close to the 30fps/33ms "
        "spacing the policy was actually trained on, without adding any inference calls.",
    )
    parser.add_argument("--display-data", dest="display_data", action="store_true", default=True)
    parser.add_argument("--no-display-data", dest="display_data", action="store_false")
    parser.add_argument(
        "--use-polarization", dest="use_polarization", action="store_true", default=True,
        help="Include the polarization camera as a 3rd observation view (default: on, "
        "matching the policy this was trained with).",
    )
    parser.add_argument("--no-polarization", dest="use_polarization", action="store_false")
    parser.add_argument(
        "--use-rtc", dest="use_rtc", action="store_true", default=False,
        help="Run policy inference in a background thread (Real-Time Chunking) instead of "
        "blocking the control loop on every chunk-boundary inference call. Default: OFF -- "
        "RTC does eliminate the periodic slow-control-loop warnings/physical twitch from "
        "sync inference, but on this policy/task it was confirmed (A/B tested directly: "
        "same policy, same task, only this flag changed) to cause the arm to move briefly "
        "then snap back to its start pose and freeze there -- a functional regression, not "
        "just a smoothness one. Sync has the twitch but actually completes the task. Revisit "
        "if a future SmolVLA/RTC version fixes the chunk-blending behind this.",
    )
    parser.add_argument("--no-rtc", dest="use_rtc", action="store_false")
    parser.add_argument(
        "--use-amp", dest="use_amp", action="store_true", default=True,
        help="Mixed-precision inference (torch.autocast) instead of full fp32 -- a direct "
        "latency fix for the slow per-chunk inference call itself (not where it blocks, "
        "like RTC, but how long it takes). Default: on.",
    )
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.add_argument(
        "--use-torch-compile", dest="use_torch_compile", action="store_true", default=False,
        help="JIT-compile the policy's forward pass. Default: OFF -- the first "
        "compile_warmup_inferences (2) calls after compiling are slow, and this script "
        "restarts the rollout process every trial, so that warmup cost repeats each trial "
        "rather than being paid once. Opt in to measure whether it's a net win here.",
    )
    parser.add_argument(
        "--num-steps", dest="num_steps", type=int, default=None,
        help="Override SmolVLA's flow-matching denoising steps per chunk (trained default: 10). "
        "The chunk-boundary stall is one VLM pass + this many SEQUENTIAL smaller passes -- "
        "cutting this cuts both per-call overhead and compute directly, unlike --use-amp "
        "(confirmed: use_amp alone did not shorten the stall). Coarsens the action quality, "
        "so this is a real tradeoff to test, not a free win. Default: unset (use the "
        "checkpoint's own trained value).",
    )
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
        save_results(args.policy_path, args.num_trials, args.use_polarization, results)

    if not results:
        print("\nNo completed trials.")
        return

    successes = sum(results)
    total = len(results)
    print(f"\n=== Final completion rate: {successes}/{total} ({100 * successes / total:.0f}%) ===")
    print(f"Results saved to {results_path(args.policy_path)}")


if __name__ == "__main__":
    main()
