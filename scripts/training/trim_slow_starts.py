#!/usr/bin/env python3
"""Rebuild a LeRobotDataset with each episode's "slow start" prefix removed.

Why: diagnosed that ~26% of the glass-cup episodes barely move for the first
~1.5s (one SmolVLA action chunk) before the real reach begins -- likely the
operator pausing/positioning before grasping something fragile. A policy
trained on this can learn "when near the start pose, stay still" as a locally
correct answer, which becomes a self-reinforcing standstill at CLOSED-LOOP
rollout time (the robot's own inaction keeps the next observation looking like
"episode start" forever) even though per-step TRAINING loss stays low, since
training is teacher-forced against the real recorded continuation rather than
the policy's own output. This script removes that learnable "stand still"
prefix from the training data entirely.

Per episode: compute cumulative displacement of `observation.state` from the
episode's first frame; find the first frame index where that displacement
reaches `--threshold-frac` of the episode's eventual max displacement, and
drop every frame before it. Capped by `--max-trim-frac` (never trim more than
this fraction of an episode) and `--min-keep-frames` (never trim an episode
down below this many remaining frames), both safety floors against over-trimming
an episode that has little real reach-motion to begin with.

Usage:
    uv run python3 scripts/training/trim_slow_starts.py \\
        --source-repo-id Ishaan-codes11/pick_place_glass_cup_pol_20261115_165211 \\
        --dest-repo-id Ishaan-codes11/pick_place_glass_cup_pol_trimmed
"""

import argparse

import numpy as np
import pandas as pd

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME


def compute_cutoffs(
    source_root, threshold_frac: float, max_trim_frac: float, min_keep_frames: int
) -> dict[int, int]:
    """Returns {episode_index: first_local_frame_index_to_keep}."""
    data_dir = source_root / "data" / "chunk-000"
    parquet_files = sorted(data_dir.glob("*.parquet"))
    df = pd.concat([pd.read_parquet(p) for p in parquet_files], ignore_index=True)

    state = np.stack(df["observation.state"].to_numpy())
    ep_col = df["episode_index"].to_numpy()

    cutoffs: dict[int, int] = {}
    for ep in np.unique(ep_col):
        mask = ep_col == ep
        s = state[mask]
        n = len(s)
        disp = np.linalg.norm(s - s[0], axis=1)
        full_disp = disp.max()
        if full_disp < 1e-6:
            cutoffs[int(ep)] = 0
            continue
        candidates = np.flatnonzero(disp >= threshold_frac * full_disp)
        cutoff = int(candidates[0]) if len(candidates) > 0 else 0
        cutoff = min(cutoff, int(max_trim_frac * n))
        cutoff = min(cutoff, max(0, n - min_keep_frames))
        cutoffs[int(ep)] = cutoff
    return cutoffs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo-id", required=True)
    parser.add_argument("--dest-repo-id", required=True)
    parser.add_argument("--threshold-frac", type=float, default=0.05)
    parser.add_argument("--max-trim-frac", type=float, default=0.35)
    parser.add_argument("--min-keep-frames", type=int, default=60)
    parser.add_argument("--push", action="store_true", default=True)
    parser.add_argument("--no-push", dest="push", action="store_false")
    args = parser.parse_args()

    source_root = HF_LEROBOT_HOME / args.source_repo_id
    dest_root = HF_LEROBOT_HOME / args.dest_repo_id

    print(f"Computing per-episode trim cutoffs from {source_root} ...")
    cutoffs = compute_cutoffs(source_root, args.threshold_frac, args.max_trim_frac, args.min_keep_frames)
    total_trimmed = sum(cutoffs.values())
    print(f"{len(cutoffs)} episodes, {total_trimmed} total frames will be dropped.")
    for ep in sorted(cutoffs):
        print(f"  episode {ep:2d}: trimming first {cutoffs[ep]:3d} frames")

    print(f"\nLoading source dataset (video decode, uint8) from {args.source_repo_id} ...")
    source = LeRobotDataset(args.source_repo_id, root=source_root, return_uint8=True)

    print(f"Creating destination dataset at {dest_root} ...")
    dest = LeRobotDataset.create(
        repo_id=args.dest_repo_id,
        fps=source.meta.fps,
        features=source.meta.features,
        root=dest_root,
        robot_type=source.meta.robot_type,
        use_videos=True,
    )

    camera_keys = list(source.meta.camera_keys)
    current_ep = None
    kept_in_ep = 0
    dropped_in_ep = 0

    for i in range(len(source)):
        item = source[i]
        ep = int(item["episode_index"].item())
        local_frame_idx = int(item["frame_index"].item())

        if ep != current_ep:
            if current_ep is not None:
                print(f"  episode {current_ep:2d}: kept {kept_in_ep}, dropped {dropped_in_ep} -> saving")
                dest.save_episode()
            current_ep = ep
            kept_in_ep = 0
            dropped_in_ep = 0

        if local_frame_idx < cutoffs.get(ep, 0):
            dropped_in_ep += 1
            continue

        frame = {
            "observation.state": item["observation.state"],
            "action": item["action"],
            "task": item["task"],
        }
        for cam in camera_keys:
            img = item[cam]
            # decoded as (C, H, W) uint8 when return_uint8=True; add_frame/write_image
            # expect the same (H, W, C) layout cameras produce at record time.
            frame[cam] = img.permute(1, 2, 0).contiguous()

        dest.add_frame(frame)
        kept_in_ep += 1

    if current_ep is not None:
        print(f"  episode {current_ep:2d}: kept {kept_in_ep}, dropped {dropped_in_ep} -> saving")
        dest.save_episode()

    dest.finalize()
    print(f"\nDone. {dest.meta.total_episodes} episodes, {dest.meta.total_frames} frames at {dest_root}")

    if args.push:
        print(f"Pushing to Hub as {args.dest_repo_id} ...")
        dest.push_to_hub()
        print("Pushed.")


if __name__ == "__main__":
    main()
