#!/usr/bin/env python3
"""Rebuild the trimmed glass-cup dataset without the polarization camera feature,
for a valid without-polarization ablation (training always uses every camera
feature present in a dataset -- there's no "train on a subset of cameras" flag,
so a genuine without-polarization comparison needs a real dataset variant, not
just an eval-time camera omission against a model trained with it).

Keeps the same episodes, same front/wrist frames, same state/action/task data,
and the same slow-start trim already applied -- the ONLY difference from
Ishaan-codes11/pick_place_glass_cup_pol_trimmed is that observation.images.polarization
is absent entirely, so a model trained on this never learned to expect it (unlike
just omitting the camera at eval time against the original checkpoint, which
would hand it a malformed input it was never trained to handle).

Usage:
    uv run python3 scripts/training/drop_polarization_feature.py \\
        --source-repo-id Ishaan-codes11/pick_place_glass_cup_pol_trimmed \\
        --dest-repo-id Ishaan-codes11/pick_place_glass_cup_no_pol_trimmed
"""

import argparse

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.utils.constants import HF_LEROBOT_HOME


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-repo-id", required=True)
    parser.add_argument("--dest-repo-id", required=True)
    parser.add_argument("--drop-camera", default="observation.images.polarization")
    parser.add_argument("--push", action="store_true", default=True)
    parser.add_argument("--no-push", dest="push", action="store_false")
    args = parser.parse_args()

    source_root = HF_LEROBOT_HOME / args.source_repo_id
    dest_root = HF_LEROBOT_HOME / args.dest_repo_id

    print(f"Loading source dataset (video decode, uint8) from {args.source_repo_id} ...")
    source = LeRobotDataset(args.source_repo_id, root=source_root, return_uint8=True)

    kept_features = {k: v for k, v in source.meta.features.items() if k != args.drop_camera}
    camera_keys = [k for k in source.meta.camera_keys if k != args.drop_camera]
    print(f"Dropping '{args.drop_camera}'. Remaining camera keys: {camera_keys}")

    print(f"Creating destination dataset at {dest_root} ...")
    dest = LeRobotDataset.create(
        repo_id=args.dest_repo_id,
        fps=source.meta.fps,
        features=kept_features,
        root=dest_root,
        robot_type=source.meta.robot_type,
        use_videos=True,
    )

    current_ep = None
    kept_in_ep = 0

    for i in range(len(source)):
        item = source[i]
        ep = int(item["episode_index"].item())

        if ep != current_ep:
            if current_ep is not None:
                print(f"  episode {current_ep:2d}: {kept_in_ep} frames -> saving")
                dest.save_episode()
            current_ep = ep
            kept_in_ep = 0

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
        print(f"  episode {current_ep:2d}: {kept_in_ep} frames -> saving")
        dest.save_episode()

    dest.finalize()
    print(f"\nDone. {dest.meta.total_episodes} episodes, {dest.meta.total_frames} frames at {dest_root}")

    if args.push:
        print(f"Pushing to Hub as {args.dest_repo_id} ...")
        dest.push_to_hub()
        print("Pushed.")


if __name__ == "__main__":
    main()
