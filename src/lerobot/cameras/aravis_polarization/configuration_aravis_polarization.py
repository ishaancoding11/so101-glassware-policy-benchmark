# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from dataclasses import dataclass

from ..configs import CameraConfig

__all__ = ["AravisPolarizationCameraConfig"]


@CameraConfig.register_subclass("aravis_polarization")
@dataclass
class AravisPolarizationCameraConfig(CameraConfig):
    """Configuration for a GenICam polarization camera (e.g. FLIR Blackfly S with a
    Sony IMX250MZR/MYR polarization sensor), accessed via Aravis.

    The camera's output is not raw intensity: every frame is turned into an AoLP/DoLP
    HSV overlay image (hue = angle of linear polarization, value = degree of linear
    polarization) by `polarization_math.compute_aolp_dolp_overlap`, so it behaves like
    any other 3-channel RGB-ish camera to the rest of lerobot (recording, training,
    etc.) while actually encoding polarization signal.

    Attributes:
        camera_id: Aravis device id (e.g. "FLIR-1E10012556B2-012556B2"). `None`
            auto-selects the single connected Aravis device, and raises if more than
            one is present (set this explicitly to disambiguate in that case).
        width: Output frame width in pixels, after resizing down from the
            demosaiced (half native resolution) overlay image. Defaults to 640 to
            match the project's other cameras.
        height: Output frame height in pixels. Defaults to 480.
        fps: Nominal frames per second, recorded as this camera stream's metadata for
            the robot/dataset layer (which requires it to be set). Not a capture-rate
            request like OpenCVCameraConfig.fps -- this camera has no such control;
            its actual cadence is set by exposure time (~10fps at the auto-exposure
            default of ~100ms, see AravisPolarizationCamera's auto-exposure). Frames
            are delivered irregularly around that rate, and `read_latest()` is what
            the robot's observation loop actually calls each control step.
        warmup_s: Time spent reading frames (incl. auto-exposure convergence) before
            `connect()` returns. Kept generous (default 20s) because this camera's
            cold-start delay after being idle or freshly replugged is variable and has
            been observed to exceed 15s -- connect() retries within this whole budget
            rather than failing on a single short wait, so a larger value only costs
            startup time in the common case, not robustness in the slow case.
        gain_db: Fixed sensor gain in dB (auto-gain is always off; auto-exposure only
            ever adjusts exposure time, not this value -- see AravisPolarizationCamera's
            auto-exposure). This directly trades noise for capture latency: at 0dB in a
            typically-lit indoor scene this camera's auto-exposure converges to ~170ms
            (vs ~33ms for a 30fps RGB camera), which is a real, visible lag relative to
            the other cameras in a multi-camera recording -- both live and in the
            recorded video. Raising gain lets the same target brightness be reached with
            a proportionally shorter exposure (every +6dB roughly halves it). Measured on
            this camera/scene: 0dB->174ms, 12dB->44ms, 20dB->18ms (roughly matching the
            RGB cameras' own frame period) -- but 20dB was visibly grainy in the dark
            background regions on inspection. 12dB is the default here as a deliberate
            latency/noise balance; raise it further if latency still matters more than
            noise for a given scene, or lower it (down to 0) if the scene is bright
            enough that exposure is already short, or if noise matters more.
        auto_exposure_target_percentile: Percentile of raw pixel values the software
            auto-exposure loop targets (not mean/max -- see
            AravisPolarizationCamera.run_auto_exposure).
        auto_exposure_target_value: Target pixel value (0-255) for that percentile.
        auto_exposure_max_iters: Max proportional-control iterations before giving up.
    """

    camera_id: str | None = None
    width: int = 640
    height: int = 480
    fps: int = 10
    warmup_s: int = 20
    gain_db: float = 12.0
    auto_exposure_target_percentile: float = 99.5
    auto_exposure_target_value: float = 200.0
    auto_exposure_max_iters: int = 8
