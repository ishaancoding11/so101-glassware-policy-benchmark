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

"""
Provides the AravisPolarizationCamera class for a GenICam polarization camera (FLIR
Blackfly S / Sony IMX250MZR-MYR sensor family), accessed via Aravis (GObject
Introspection).

Ported from the standalone `~/polarization_viewer.py` prototype built during live-view
development: this module reuses the same demosaicing/Stokes/DoLP-AoLP math
(`polarization_math.py`) and the same software auto-exposure approach (this camera's
`ExposureAuto` GenICam feature only offers "Off" in every pixel format -- confirmed
empirically -- so there is no hardware auto-exposure to delegate to).
"""

import logging
import os
import time
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Any

import cv2  # type: ignore  # TODO: add type stubs for OpenCV
import numpy as np
from numpy.typing import NDArray  # type: ignore  # TODO: add type stubs for numpy.typing

from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected
from lerobot.utils.errors import DeviceNotConnectedError
from lerobot.utils.import_utils import _pygobject_available

from ..camera import Camera
from . import polarization_math as polmath
from .configuration_aravis_polarization import AravisPolarizationCameraConfig

if TYPE_CHECKING:
    from gi.repository import Aravis as AravisModule

logger = logging.getLogger(__name__)

_aravis_module = None


def _get_aravis() -> "AravisModule":
    """Lazily import `gi.repository.Aravis`, only when this backend is actually used.

    The repo's uv-managed venv has no PyGObject installed, but the `lerobot` conda env
    used for `~/polarization_viewer.py` does, and both are CPython 3.12 -- same ABI, so
    `lerobot.utils.import_utils` extends `sys.path` to borrow it rather than adding a
    new pip/apt dependency. Deferred (not module-level) so that importing this package
    for config registration (see the CLI scripts' `# noqa: F401` camera-config imports)
    never requires `gi` to be present -- only actually connecting to the camera does.
    """
    global _aravis_module
    if _aravis_module is None:
        if not _pygobject_available:
            raise ImportError(
                "PyGObject ('gi') is not importable, so AravisPolarizationCamera cannot "
                "connect. This project borrows PyGObject from the `lerobot` conda env "
                "(see lerobot.utils.import_utils._pygobject_available) rather than "
                "installing it directly -- make sure that conda env still exists, or "
                "install PyGObject into this venv yourself."
            )
        os.environ.setdefault("GI_TYPELIB_PATH", "/usr/lib/x86_64-linux-gnu/girepository-1.0")
        import gi

        gi.require_version("Aravis", "0.8")
        from gi.repository import Aravis

        _aravis_module = Aravis
    return _aravis_module

N_STREAM_BUFFERS = 10
POP_TIMEOUT_US = 2_000_000
# Frames to discard after each auto-exposure change before measuring: the camera
# pipeline doesn't apply a new exposure time instantaneously, so the first frame(s)
# popped after a change can still reflect the OLD exposure.
AUTO_EXPOSURE_SETTLE_FRAMES = 2
AUTO_EXPOSURE_CONVERGE_TOL = 0.05
# Cold-start grace period: confirmed empirically (direct Aravis test, no higher-level
# code involved) that after a physical USB replug this camera can take 5-6s after
# start_acquisition() before the stream delivers its first buffer -- unrelated to
# exposure settling. Without this, the very first measurement attempt during
# auto-exposure sees no frame at all and _run_auto_exposure bails out permanently
# (one failed measurement used to abort the whole proportional-control loop), leaving
# the camera on its fallback exposure instead of actually converging.
#
# A 30s wait here once turned out to be explained by a completely different bug (see
# AUTO_EXPOSURE_INITIAL_US below): the camera's exposure time is a PERSISTED device
# setting, and had gotten stuck at an extreme ~30s exposure from an earlier session, so
# of course no frame arrived in under 30s -- a frame genuinely took that long to expose.
# Now that the starting exposure is forced to a sane value before this wait even begins
# (rather than trusting whatever was left on the device), 15s is back to comfortably
# covering real cold-start delay (5-6s observed after a physical USB replug) with margin.
FIRST_FRAME_TIMEOUT_S = 15.0

# Exposure time is a PERSISTED GenICam setting on this camera (survives power cycles).
# _run_auto_exposure used to seed its starting guess from whatever is already on the
# device via camera.get_exposure_time() -- if a single corrupted/outlier measurement
# ever drove the proportional-control loop below to multiply exposure by a huge factor
# in one step (see the scale clamp below, which didn't exist before), that bad value
# would get persisted and then poison every future connection, including after days
# idle and multiple power cycles -- confirmed this actually happened (found the device
# stuck at exposure_time=30,000,000us / 30s). Always starting from this fixed, known-sane
# value instead removes that dependency entirely.
AUTO_EXPOSURE_INITIAL_US = 100_000.0
# Per-iteration cap on how much a single measurement is allowed to change exposure by.
# Without this, one outlier/corrupted frame (e.g. measured near 0) computes an enormous
# scale and can drive exposure straight to its hardware maximum in one step -- exactly
# how the stuck-at-30s state above was reached. Bounding scale means convergence may
# take a couple more iterations in a legitimately huge lighting change, which is a much
# better trade than a single bad frame being able to wreck a persisted device setting.
AUTO_EXPOSURE_MAX_SCALE_PER_ITER = 5.0


def _run_auto_exposure(
    camera: Any,
    stream: Any,
    width: int,
    height: int,
    target_percentile: float,
    target_value: float,
    max_iters: int,
) -> None:
    """Software auto-exposure: proportionally adjust exposure time toward a target
    brightness, measured fresh from live frames, until it converges.

    Acquisition must already be running, with buffers already queued, before this is
    called. Buffers are pushed back after their data is copied out, so the stream is
    left exactly as found, ready for the normal frame-grab loop.
    """
    Aravis = _get_aravis()
    try:
        camera.set_exposure_time_auto(Aravis.Auto.OFF)
    except Exception:  # nosec B110
        pass
    lo_us, hi_us = camera.get_exposure_time_bounds()
    exposure_us = float(np.clip(AUTO_EXPOSURE_INITIAL_US, lo_us, hi_us))
    # Apply it immediately, before even waiting for the first frame below -- otherwise
    # that wait would still capture at whatever exposure was previously persisted on
    # the device, defeating the point of overriding the starting guess at all.
    camera.set_exposure_time(exposure_us)

    def measure_at_current_exposure() -> NDArray[Any] | None:
        frame = None
        for _ in range(AUTO_EXPOSURE_SETTLE_FRAMES + 1):
            buf = stream.timeout_pop_buffer(POP_TIMEOUT_US)
            if buf is None:
                continue
            if buf.get_status() == Aravis.BufferStatus.SUCCESS:
                frame = np.frombuffer(buf.get_data(), dtype=np.uint8, count=width * height).copy()
            stream.push_buffer(buf)
        return frame

    # Wait out the cold-start grace period separately from the settle-frame logic
    # above, by retrying pops across this whole window rather than giving up after
    # just AUTO_EXPOSURE_SETTLE_FRAMES+1 attempts.
    first_frame_deadline = time.monotonic() + FIRST_FRAME_TIMEOUT_S
    first_frame = None
    while first_frame is None and time.monotonic() < first_frame_deadline:
        first_frame = measure_at_current_exposure()
    if first_frame is None:
        logger.warning(
            f"Auto-exposure: no frame received within {FIRST_FRAME_TIMEOUT_S}s of starting "
            "acquisition, keeping fallback exposure."
        )
        return

    for _ in range(max_iters):
        camera.set_exposure_time(exposure_us)
        frame = measure_at_current_exposure()
        if frame is None:
            logger.warning("Auto-exposure: no frame received, keeping current exposure.")
            break
        measured = float(np.percentile(frame[::4], target_percentile))
        raw_scale = target_value / max(measured, 1.0)
        scale = float(np.clip(raw_scale, 1.0 / AUTO_EXPOSURE_MAX_SCALE_PER_ITER, AUTO_EXPOSURE_MAX_SCALE_PER_ITER))
        new_exposure_us = float(np.clip(exposure_us * scale, lo_us, hi_us))
        converged = abs(scale - 1.0) < AUTO_EXPOSURE_CONVERGE_TOL or new_exposure_us == exposure_us
        exposure_us = new_exposure_us
        if converged:
            break

    camera.set_exposure_time(exposure_us)
    logger.info(f"Auto-exposure settled at {exposure_us / 1000:.2f} ms.")


class AravisPolarizationCamera(Camera):
    """
    Captures frames from a GenICam polarization camera via Aravis and turns each one
    into an AoLP/DoLP HSV overlay image (see `polarization_math.compute_aolp_dolp_overlap`),
    so it behaves like any other 3-channel RGB camera to the rest of lerobot.

    Example:
        ```python
        from lerobot.cameras.aravis_polarization import (
            AravisPolarizationCamera,
            AravisPolarizationCameraConfig,
        )

        config = AravisPolarizationCameraConfig(width=640, height=480)
        camera = AravisPolarizationCamera(config)
        camera.connect()

        image = camera.read_latest()

        camera.disconnect()
        ```
    """

    use_rgb = True

    def __init__(self, config: AravisPolarizationCameraConfig):
        super().__init__(config)

        self.config = config
        self.camera_id = config.camera_id
        self.width = config.width
        self.height = config.height
        self.warmup_s = config.warmup_s

        self._camera: Any = None
        self._stream: Any = None
        self._native_width: int | None = None
        self._native_height: int | None = None
        self._calibration: dict[str, float] = {"i0": 1.0, "i45": 1.0, "i90": 1.0, "i135": 1.0}

        self.thread: Thread | None = None
        self.stop_event: Event | None = None
        self.frame_lock: Lock = Lock()
        self.latest_frame: NDArray[Any] | None = None
        self.latest_timestamp: float | None = None
        self.new_frame_event: Event = Event()

    def __str__(self) -> str:
        return f"{self.__class__.__name__}({self.camera_id})"

    @property
    def is_connected(self) -> bool:
        return self._camera is not None and self._stream is not None

    @staticmethod
    def find_cameras() -> list[dict[str, Any]]:
        """Detects available Aravis (GenICam) devices connected to the system."""
        Aravis = _get_aravis()
        Aravis.update_device_list()
        found = []
        for i in range(Aravis.get_n_devices()):
            device_id = Aravis.get_device_id(i)
            found.append({"name": device_id, "type": "aravis_polarization", "id": device_id})
        return found

    def _resolve_camera_id(self) -> str:
        if self.camera_id is not None:
            return self.camera_id
        Aravis = _get_aravis()
        Aravis.update_device_list()
        n = Aravis.get_n_devices()
        if n == 0:
            raise ConnectionError(f"No Aravis devices found. ({self})")
        if n > 1:
            found = [Aravis.get_device_id(i) for i in range(n)]
            raise ConnectionError(
                f"{n} Aravis devices found: {found}. Set `camera_id` in the config to pick one."
            )
        return Aravis.get_device_id(0)

    @check_if_already_connected
    def connect(self, warmup: bool = True) -> None:
        """
        Connects to the Aravis polarization camera, selects a polarization-capable
        pixel format, maxes out the USB link throughput, fixes gain, runs software
        auto-exposure convergence, and starts the background read thread.

        Raises:
            DeviceAlreadyConnectedError: If the camera is already connected.
            ConnectionError: If no (or more than one, with `camera_id` unset) Aravis
                device is found, or the camera fails to open a stream.
            RuntimeError: If the camera offers no polarization-capable pixel format.
        """
        Aravis = _get_aravis()
        self.camera_id = self._resolve_camera_id()
        camera = Aravis.Camera.new(self.camera_id)

        # A previous run killed ungracefully can leave the camera's acquisition engine
        # running, which locks out register writes like PixelFormat with an
        # "access-denied" error. Force it to stop first.
        try:
            camera.get_device().execute_command("AcquisitionStop")
        except Exception:  # nosec B110
            pass

        pixel_format = polmath.select_pixel_format(camera)
        camera.set_pixel_format_from_string(pixel_format)
        _, _, native_width, native_height = camera.get_region()
        self._native_width, self._native_height = native_width, native_height

        try:
            device = camera.get_device()
            _, limit_hi = device.get_integer_feature_bounds("DeviceLinkThroughputLimit")
            device.set_integer_feature_value("DeviceLinkThroughputLimit", limit_hi)
        except Exception as e:
            logger.warning(f"{self}: could not raise DeviceLinkThroughputLimit: {e}")

        try:
            camera.set_gain_auto(Aravis.Auto.OFF)
            camera.set_gain(self.config.gain_db)
        except Exception as e:
            logger.warning(f"{self}: could not set manual gain: {e}")

        payload = camera.get_payload()
        stream = camera.create_stream(None, None)
        if stream is None:
            raise ConnectionError(f"Failed to create Aravis stream for {self}.")

        for _ in range(N_STREAM_BUFFERS):
            stream.push_buffer(Aravis.Buffer.new_allocate(payload))

        camera.start_acquisition()

        try:
            _run_auto_exposure(
                camera,
                stream,
                native_width,
                native_height,
                self.config.auto_exposure_target_percentile,
                self.config.auto_exposure_target_value,
                self.config.auto_exposure_max_iters,
            )

            self._calibration = polmath.load_calibration(polmath.calibration_path(self.camera_id))

            self._camera = camera
            self._stream = stream
            self._start_read_thread()

            if warmup and self.warmup_s > 0:
                # Retry with a SHORT per-call timeout across the whole warmup_s budget,
                # rather than one single long async_read() call: this camera's cold-start
                # delay after being idle or just-replugged is variable and can exceed even
                # the auto-exposure step's own grace period (see FIRST_FRAME_TIMEOUT_S), so
                # a single early TimeoutError here must not be allowed to abort connect()
                # while there's still budget left to keep waiting.
                start_time = time.time()
                while time.time() - start_time < self.warmup_s:
                    try:
                        self.async_read(timeout_ms=500)
                        break
                    except TimeoutError:
                        continue
                with self.frame_lock:
                    if self.latest_frame is None:
                        raise ConnectionError(
                            f"{self} failed to capture any frame within warmup_s={self.warmup_s}s."
                        )
        except BaseException:
            try:
                camera.stop_acquisition()
            except Exception:  # nosec B110
                pass
            self._cleanup_resources()
            raise

        logger.info(f"{self} connected (pixel_format={pixel_format}, native={native_width}x{native_height}).")

    def _process_raw_frame(self, mono: NDArray[Any]) -> NDArray[Any]:
        i0, i45, i90, i135 = polmath.demosaic_polarization(mono)
        i0, i45, i90, i135 = polmath.apply_calibration(i0, i45, i90, i135, self._calibration)
        s0, s1, s2 = polmath.compute_stokes(i0, i45, i90, i135)
        dolp, aolp = polmath.compute_dolp_aolp(s0, s1, s2)
        # "combo #11": chosen over the plain AoLP-hue/DoLP-value overlay after a
        # live side-by-side comparison of 15 weighted (AoLP coherence, Canny edge,
        # DoLP top-hat) blends -- see compute_combo11_heatmap's docstring.
        overlay_bgr = polmath.compute_combo11_heatmap(s0, aolp, dolp)
        overlay_rgb = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
        if overlay_rgb.shape[1] != self.width or overlay_rgb.shape[0] != self.height:
            overlay_rgb = cv2.resize(overlay_rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return overlay_rgb

    def _read_loop(self) -> None:
        stop_event = self.stop_event
        if stop_event is None:
            raise RuntimeError(f"{self}: stop_event is not initialized before starting read loop.")

        Aravis = _get_aravis()
        failure_count = 0
        while not stop_event.is_set():
            try:
                buf = self._stream.timeout_pop_buffer(POP_TIMEOUT_US)
                if buf is None:
                    continue
                try:
                    if buf.get_status() != Aravis.BufferStatus.SUCCESS:
                        continue
                    mono = (
                        np.frombuffer(
                            buf.get_data(),
                            dtype=np.uint8,
                            count=self._native_width * self._native_height,
                        )
                        .reshape(self._native_height, self._native_width)
                        .copy()
                    )
                finally:
                    self._stream.push_buffer(buf)

                processed_frame = self._process_raw_frame(mono)
                capture_time = time.perf_counter()

                with self.frame_lock:
                    self.latest_frame = processed_frame
                    self.latest_timestamp = capture_time
                self.new_frame_event.set()
                failure_count = 0

            except Exception as e:
                if failure_count <= 10:
                    failure_count += 1
                    logger.warning(f"Error reading frame in background thread for {self}: {e}")
                else:
                    raise RuntimeError(f"{self} exceeded maximum consecutive read failures.") from e

    def _start_read_thread(self) -> None:
        self._stop_read_thread()
        self.stop_event = Event()
        self.thread = Thread(target=self._read_loop, args=(), name=f"{self}_read_loop")
        self.thread.daemon = True
        self.thread.start()
        time.sleep(0.1)

    def _stop_read_thread(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        if self.thread is not None and self.thread.is_alive():
            self.thread.join(timeout=2.0)
            if self.thread.is_alive():
                logger.warning(f"{self} read thread did not terminate within timeout.")
        self.thread = None
        self.stop_event = None
        with self.frame_lock:
            self.latest_frame = None
            self.latest_timestamp = None
            self.new_frame_event.clear()

    def _cleanup_resources(self) -> None:
        self._stop_read_thread()
        camera, stream = self._camera, self._stream
        self._camera, self._stream = None, None
        if camera is not None:
            try:
                camera.stop_acquisition()
            except Exception:  # nosec B110
                pass
        del stream

    @check_if_not_connected
    def read(self) -> NDArray[Any]:
        """Reads a single frame synchronously (blocking)."""
        start_time = time.perf_counter()
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")
        self.new_frame_event.clear()
        frame = self.async_read(timeout_ms=10000)
        logger.debug(f"{self} read took: {(time.perf_counter() - start_time) * 1e3:.1f}ms")
        return frame

    @check_if_not_connected
    def async_read(self, timeout_ms: float = 200) -> NDArray[Any]:
        """Returns the most recent new frame, waiting up to `timeout_ms` if necessary."""
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")
        if not self.new_frame_event.wait(timeout=timeout_ms / 1000.0):
            raise TimeoutError(
                f"Timed out waiting for frame from camera {self} after {timeout_ms} ms. "
                f"Read thread alive: {self.thread.is_alive()}."
            )
        with self.frame_lock:
            frame = self.latest_frame
            self.new_frame_event.clear()
        if frame is None:
            raise RuntimeError(f"Internal error: Event set but no frame available for {self}.")
        return frame

    @check_if_not_connected
    def read_latest(self, max_age_ms: int = 2000) -> NDArray[Any]:
        """Returns whatever frame is currently buffered, without waiting (may be stale).

        The base `Camera.read_latest()` default of 500ms is tuned for ~30fps webcams.
        This camera's real cadence is much slower (~6-10fps even in steady state) and
        bursty, especially for the first second or two after connect() while exposure
        settling is still catching up -- confirmed empirically to produce gaps upwards
        of 650ms there. `so_follower.get_observation()` calls this with no arguments on
        every control-loop tick, so this default -- not just connect()'s own warmup
        logic -- is what determines whether a real-but-slow frame gets treated as a
        false-positive camera stall. 2s matches POP_TIMEOUT_US, the same "this camera
        should never actually take longer than this between frames" assumption used
        throughout this module, while still catching a genuinely stalled camera quickly.
        """
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")
        with self.frame_lock:
            frame = self.latest_frame
            timestamp = self.latest_timestamp
        if frame is None or timestamp is None:
            raise RuntimeError(f"{self} has not captured any frames yet.")
        age_ms = (time.perf_counter() - timestamp) * 1e3
        if age_ms > max_age_ms:
            raise TimeoutError(f"{self} latest frame is too old: {age_ms:.1f} ms (max allowed: {max_age_ms} ms).")
        return frame

    def disconnect(self) -> None:
        if not self.is_connected and self.thread is None:
            raise DeviceNotConnectedError(f"{self} not connected.")
        self._cleanup_resources()
        logger.info(f"{self} disconnected.")
