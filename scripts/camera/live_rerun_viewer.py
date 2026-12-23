#!/usr/bin/env python
"""Live Rerun viewer for all 3 cameras (front, wrist, polarization) -- the same
Rerun integration lerobot-record/lerobot-rollout use internally
(lerobot.utils.visualization_utils), not a separate ad hoc tool, so this is
exactly "the one used last time."

Run with:
    uv run python scripts/camera/live_rerun_viewer.py

Ctrl+C to stop.
"""
import time

from lerobot.cameras.aravis_polarization import AravisPolarizationCameraConfig
from lerobot.cameras.opencv import OpenCVCameraConfig
from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
from lerobot.robots.so_follower.so_follower import SOFollower
from lerobot.utils.visualization_utils import (
    init_visualization,
    log_visualization_data,
    shutdown_visualization,
)

FRONT_CAM = "/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0"
WRIST_CAM = "/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0"

robot_cfg = SOFollowerRobotConfig(
    port="/dev/ttyACM1",
    id="my_follower",
    cameras={
        "front": OpenCVCameraConfig(index_or_path=FRONT_CAM, width=640, height=480, fps=30),
        "wrist": OpenCVCameraConfig(index_or_path=WRIST_CAM, width=640, height=480, fps=30),
        "polarization": AravisPolarizationCameraConfig(width=640, height=480),
    },
)

robot = SOFollower(robot_cfg)
print("Connecting robot + cameras...")
robot.connect()

print("Starting Rerun viewer...")
init_visualization("rerun", session_name="live_viewer")

print("Streaming. Ctrl+C to stop.")
try:
    while True:
        obs = robot.get_observation()
        log_visualization_data("rerun", observation=obs)
        time.sleep(1 / 30)
except KeyboardInterrupt:
    print("Stopping...")
finally:
    shutdown_visualization("rerun")
    robot.disconnect()
    print("Stopped.")
