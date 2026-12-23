#!/usr/bin/env python3
"""Live side-by-side viewer for all three recording cameras (front, wrist,
polarization) in one window, independent of lerobot-record/teleoperate and the
foxglove/rerun display backends.

Each camera connects and is read independently -- if one fails to connect or drops
mid-session, its panel shows a red error placeholder instead of crashing the other
two, so this doubles as a quick "is something broken" check before a real recording
session.

Run with:
    uv run python3 scripts/camera/multi_camera_viewer.py

Press 'q' or Esc to quit.
"""

import time

import cv2
import numpy as np

from lerobot.cameras.aravis_polarization import (
    AravisPolarizationCamera,
    AravisPolarizationCameraConfig,
)
from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

PANEL_WIDTH = 480
PANEL_HEIGHT = 360
MAX_AGE_MS = 2000

CAMERAS = {
    "front": OpenCVCamera(
        OpenCVCameraConfig(
            index_or_path="/dev/v4l/by-id/usb-Innomaker_Innomaker-U20CAM-720P_SN0001-video-index0",
            width=640,
            height=480,
            fps=30,
        )
    ),
    "wrist": OpenCVCamera(
        OpenCVCameraConfig(
            index_or_path="/dev/v4l/by-id/usb-icSpring_icspring_camera_20240307110322-video-index0",
            width=640,
            height=480,
            fps=30,
        )
    ),
    "polarization": AravisPolarizationCamera(AravisPolarizationCameraConfig(width=640, height=480)),
}


def error_panel(name: str, message: str) -> np.ndarray:
    panel = np.zeros((PANEL_HEIGHT, PANEL_WIDTH, 3), dtype=np.uint8)
    panel[:, :] = (0, 0, 60)  # dark red (BGR), so a broken camera is unmistakable
    cv2.putText(panel, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    for i, line in enumerate(message.split("\n")):
        cv2.putText(
            panel, line, (10, 70 + i * 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1
        )
    return panel


def connect_all() -> dict[str, bool]:
    connected = {}
    for name, cam in CAMERAS.items():
        try:
            cam.connect()
            connected[name] = True
            print(f"{name}: connected")
        except Exception as e:
            connected[name] = False
            print(f"{name}: FAILED to connect -- {e}")
    return connected


def main() -> None:
    connected = connect_all()
    window_name = "Camera Viewer: front | wrist | polarization"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    last_frame_ts: dict[str, float | None] = dict.fromkeys(CAMERAS, None)

    try:
        while True:
            panels = []
            for name, cam in CAMERAS.items():
                if not connected[name]:
                    panels.append(error_panel(name, "Not connected\n(see startup log)"))
                    continue
                try:
                    frame = cam.read_latest(max_age_ms=MAX_AGE_MS)
                    last_frame_ts[name] = time.perf_counter()
                    bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    bgr = cv2.resize(bgr, (PANEL_WIDTH, PANEL_HEIGHT), interpolation=cv2.INTER_AREA)
                    # read_latest() already enforces MAX_AGE_MS internally (raises past
                    # it, landing in the except branch below), so reaching here means
                    # this frame is guaranteed fresh -- no need to compute/display an age.
                    cv2.putText(
                        bgr, f"{name}  OK", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
                    )
                    panels.append(bgr)
                except Exception as e:
                    last_ts = last_frame_ts[name]
                    since = f"{(time.perf_counter() - last_ts) * 1000:.0f}ms ago" if last_ts else "never"
                    panels.append(error_panel(name, f"Read failed:\n{e}\nLast good frame: {since}"))

            combined = np.hstack(panels)
            cv2.imshow(window_name, combined)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
    finally:
        for name, cam in CAMERAS.items():
            if connected.get(name):
                try:
                    cam.disconnect()
                except Exception as e:
                    print(f"{name}: error during disconnect -- {e}")
        cv2.destroyAllWindows()
        print("Stopped.")


if __name__ == "__main__":
    main()
