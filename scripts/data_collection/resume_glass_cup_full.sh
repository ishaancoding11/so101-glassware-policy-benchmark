#!/usr/bin/env bash
set -e
cd /home/ishaan-iyer/so101-lerobot

uv run lerobot-record \
  --robot.type=so101_follower --robot.port=/dev/ttyACM1 --robot.id=my_follower \
  --teleop.type=so101_leader  --teleop.port=/dev/ttyACM0  --teleop.id=my_leader \
  --robot.cameras="{ front: {type: opencv, index_or_path: /dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0, width: 640, height: 480, fps: 30}, wrist: {type: opencv, index_or_path: /dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0, width: 640, height: 480, fps: 30}, polarization: {type: aravis_polarization, width: 640, height: 480} }" \
  --dataset.repo_id=Ishaan-codes11/pick_place_glass_cup_pol_20261115_165211 \
  --dataset.root=/home/ishaan-iyer/.cache/huggingface/lerobot/Ishaan-codes11/pick_place_glass_cup_pol_20261115_165211 \
  --dataset.single_task="Pick up the glass cup and place it in the red area." \
  --dataset.num_episodes=46 \
  --dataset.episode_time_s=30 \
  --dataset.reset_time_s=10 \
  --resume=true \
  --display_data=true \
  --display_mode=foxglove
