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
Pure polarization-image math shared by AravisPolarizationCamera, ported from the
standalone `~/polarization_viewer.py` prototype. Only the pieces needed to turn one raw
polarization-mosaic frame into the AoLP/DoLP HSV overlay image are kept here -- the
viewer's glass-rim/Hough/edge-confirmation detection code is a separate concern and is
not needed by the camera driver.
"""

import json
import os
from typing import Any

import cv2  # type: ignore  # TODO: add type stubs for OpenCV
import numpy as np
from numpy.typing import NDArray  # type: ignore  # TODO: add type stubs for numpy.typing

# Preferred pixel formats, best first. The mono-polarized sensor (IMX250MZR,
# BFS-U3-51S5P) exposes Mono8; the color-polarized sensor (IMX250MYR, BFS-U3-51S5PC)
# exposes only Bayer variants and NO Mono8 at all, so the format has to be chosen from
# what the attached camera actually offers. Both deliver the same 2x2 polarizer mosaic.
PREFERRED_PIXEL_FORMATS = ("Mono8", "BayerRGPolarized8")


def select_pixel_format(camera: Any) -> str:
    """Pick the best polarization-capable pixel format the camera offers.

    Raises RuntimeError rather than falling back to a non-polarized format: silently
    streaming e.g. plain BayerRG8 would still produce a picture, but demosaic_polarization()
    would then be slicing a mosaic that carries no polarizer structure, and every DoLP/AoLP
    number downstream would be meaningless noise presented as real signal.
    """
    available = camera.dup_available_pixel_formats_as_strings()
    for fmt in PREFERRED_PIXEL_FORMATS:
        if fmt in available:
            return fmt
    raise RuntimeError(
        f"No supported polarization pixel format on this camera. "
        f"Wanted one of {list(PREFERRED_PIXEL_FORMATS)}, camera offers {list(available)}."
    )


def demosaic_polarization(
    mono: NDArray[Any],
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    """Split a raw Sony polarization mosaic into 0/45/90/135 degree planes.

    The sensor's 2x2 repeating superpixel layout is:
        90   45
        135   0

    This works unchanged for both the mono-polarized (IMX250MZR) and color-polarized
    (IMX250MYR) sensor variants -- see `~/polarization_viewer.py`'s
    `demosaic_polarization` docstring for why the color variant needs no special
    handling here (each output pixel's four polarization samples share one color
    channel, and DoLP/AoLP are ratios of those samples that cancel the per-color
    response rather than mixing channels together).
    """
    i90 = mono[0::2, 0::2].astype(np.float32)
    i45 = mono[0::2, 1::2].astype(np.float32)
    i135 = mono[1::2, 0::2].astype(np.float32)
    i0 = mono[1::2, 1::2].astype(np.float32)
    return i0, i45, i90, i135


def compute_flat_field_gains(
    i0: NDArray[Any], i45: NDArray[Any], i90: NDArray[Any], i135: NDArray[Any]
) -> dict[str, float]:
    """Per-channel gain correction from a flat-field (uniform, unpolarized) frame.

    The four polarization sub-pixels have slightly different quantum
    efficiency/transmittance by manufacturing, so under perfectly uniform unpolarized
    light they should all read the same value but don't. gain_k = mean(all
    channels) / mean(channel_k) rescales each channel so that, on THAT calibration
    frame, all four means become equal.
    """
    means = np.array([i0.mean(), i45.mean(), i90.mean(), i135.mean()], dtype=np.float64)
    grand_mean = means.mean()
    gains = grand_mean / np.clip(means, 1e-6, None)
    return {"i0": float(gains[0]), "i45": float(gains[1]), "i90": float(gains[2]), "i135": float(gains[3])}


def calibration_path(camera_id: str) -> str:
    """Per-camera calibration file path.

    Flat-field gains describe one physical sensor's per-polarizer transmittance
    variation, so they are not transferable between cameras. Keyed by camera id so a
    calibration saved from `~/polarization_viewer.py`'s 'c' keypress (which uses this
    same function) is picked up automatically here, and swapping cameras falls back to
    identity gains instead of silently applying the wrong sensor's correction.
    """
    safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in camera_id)
    return os.path.expanduser(f"~/.polarization_calibration_{safe_id}.json")


def load_calibration(path: str) -> dict[str, float]:
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"i0": 1.0, "i45": 1.0, "i90": 1.0, "i135": 1.0}


def save_calibration(gains: dict[str, float], path: str) -> None:
    with open(path, "w") as f:
        json.dump(gains, f, indent=2)


def apply_calibration(
    i0: NDArray[Any], i45: NDArray[Any], i90: NDArray[Any], i135: NDArray[Any], gains: dict[str, float]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any], NDArray[Any]]:
    return i0 * gains["i0"], i45 * gains["i45"], i90 * gains["i90"], i135 * gains["i135"]


def compute_stokes(
    i0: NDArray[Any], i45: NDArray[Any], i90: NDArray[Any], i135: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    s0 = (i0 + i45 + i90 + i135) / 2.0
    s1 = i0 - i90
    s2 = i45 - i135
    return s0, s1, s2


def compute_dolp_aolp(
    s0: NDArray[Any], s1: NDArray[Any], s2: NDArray[Any]
) -> tuple[NDArray[Any], NDArray[Any]]:
    eps = 1e-6
    dolp = np.sqrt(s1**2 + s2**2) / (s0 + eps)
    dolp = np.clip(dolp, 0.0, 1.0)
    aolp = 0.5 * np.arctan2(s2, s1)  # range [-pi/2, pi/2]
    aolp = (aolp + np.pi / 2.0) / np.pi  # normalize to [0, 1)
    return dolp, aolp


def stretch_dolp_for_display(
    dolp: NDArray[Any], p_lo: float = 1.0, p_hi: float = 99.0, floor: float = 1e-3
) -> NDArray[Any]:
    """Aggressively contrast-stretch DoLP between its 1st and 99th percentile.

    Indoor scenes often have real DoLP values well under 1.0, so a literal dolp*255
    mapping looks dim and subtle signal gets lost. Stretching to the frame's own [p1,
    p99] range (rather than a fixed [0, 1]) pins the bulk of the noise floor near black
    and pushes the real polarized signal up to full scale.
    """
    lo = float(np.percentile(dolp, p_lo))
    hi = float(np.percentile(dolp, p_hi))
    if hi - lo < floor:
        hi = lo + floor
    return np.clip((dolp - lo) / (hi - lo), 0.0, 1.0)


def compute_aolp_dolp_overlap(
    aolp: NDArray[Any], dolp: NDArray[Any], dolp_p_lo: float = 1.0, dolp_p_hi: float = 99.0
) -> NDArray[Any]:
    """Overlap AoLP and DoLP (each already a 0-1 field) into one viewable BGR image.

    AoLP and DoLP are not the same kind of quantity, so combining them with a plain
    multiply or average isn't physically meaningful: AoLP is a circular ORIENTATION (0 is
    just one orientation, not "no signal"), while DoLP is a MAGNITUDE (0 genuinely means
    "no polarization here"). HSV color space already separates exactly those two
    notions:
        Hue        <- AoLP   (circular; every orientation gets a distinct color)
        Value      <- DoLP   (contrast-stretched; fades to black with no signal)
        Saturation <- fixed at max, so color stays vivid wherever there IS signal
    A polarization-active surface (e.g. glass) then stands out as a patch of
    smoothly-varying, vivid, bright color against a dim or flat-hued background.
    """
    aolp_norm = np.clip(aolp, 0.0, 1.0)
    dolp_norm = stretch_dolp_for_display(dolp, p_lo=dolp_p_lo, p_hi=dolp_p_hi)
    hue_u8 = (aolp_norm * 179).astype(np.uint8)  # OpenCV HSV hue range is 0-179
    value_u8 = (dolp_norm * 255).astype(np.uint8)
    sat_u8 = np.full_like(hue_u8, 255)
    hsv = cv2.merge([hue_u8, sat_u8, value_u8])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def compute_aolp_coherence(aolp: NDArray[Any], ksize: int = 15) -> NDArray[Any]:
    """Local spatial coherence of the AoLP field, via circular statistics.

    AoLP has period pi, so represented as a unit vector (cos(2*AoLP), sin(2*AoLP))
    with no discontinuity. Locally averaging that vector field and taking the
    length of the result is the circular-statistics "mean resultant length": a
    smoothly/systematically varying angle (as expected across a curved glass
    surface) keeps the locally-averaged vectors reinforcing and the length close
    to 1; per-pixel noise (e.g. an unpolarized matte surface) makes neighboring
    vectors point in random directions and mostly cancel, collapsing the length
    toward 0. Ported from the standalone polarization_viewer.py prototype.
    """
    aolp_rad = aolp * np.pi - np.pi / 2.0
    sin2 = np.sin(2.0 * aolp_rad).astype(np.float32)
    cos2 = np.cos(2.0 * aolp_rad).astype(np.float32)
    k = ksize | 1
    sin2_avg = cv2.boxFilter(sin2, -1, (k, k))
    cos2_avg = cv2.boxFilter(cos2, -1, (k, k))
    coherence = np.sqrt(sin2_avg**2 + cos2_avg**2)
    return np.clip(coherence, 0.0, 1.0).astype(np.float32)


def compute_dolp_tophat(dolp: NDArray[Any], ksize: int = 51) -> NDArray[Any]:
    """Illumination-corrected local DoLP elevation via morphological top-hat.

    White top-hat (image minus its own morphological opening) strips a
    slowly-varying lighting-gradient background while keeping small-scale local
    features -- the distinction between "general illumination falloff across the
    backdrop" and "the beaker's locally elevated DoLP." Ported from the standalone
    polarization_viewer.py prototype.
    """
    k = ksize | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    opening = cv2.morphologyEx(dolp.astype(np.float32), cv2.MORPH_OPEN, kernel)
    tophat = dolp - opening
    return np.clip(tophat, 0.0, None).astype(np.float32)


def compute_combo11_heatmap(
    s0: NDArray[Any],
    aolp: NDArray[Any],
    dolp: NDArray[Any],
    w_aolp: float = 0.20,
    w_edge: float = 0.50,
    w_dolp: float = 0.30,
    canny_lo: int = 40,
    canny_hi: int = 120,
    canny_soften_ksize: int = 3,
    coherence_ksize: int = 15,
    tophat_ksize: int = 51,
) -> NDArray[Any]:
    """"Combo #11": a plain JET-colormap heatmap of
    w_aolp*(AoLP coherence) + w_edge*(Canny edge on intensity) + w_dolp*(DoLP top-hat).

    Chosen over the original AoLP-hue/DoLP-value overlay (compute_aolp_dolp_overlap)
    after a live side-by-side comparison of 15 weighted combinations of these three
    cues -- #11 was the one that made the glass beaker visually stand out most
    clearly against the background. Deliberately NOT wrapped in an AoLP-hue HSV
    encoding like compute_aolp_dolp_overlap: that wrapping was tried first and made
    different weightings look like near-identical images with only a slightly
    different brightness (a small perceptual channel) -- a plain colormap of the
    combined scalar uses the eye's full color range instead, which is what actually
    made the 15-way comparison legible enough to pick a winner.
    """
    intensity_u8 = np.clip(s0 / 2.0, 0, 255).astype(np.uint8)
    raw_edges = cv2.Canny(intensity_u8, canny_lo, canny_hi)
    soften_k = canny_soften_ksize | 1
    edge_norm = cv2.GaussianBlur(raw_edges, (soften_k, soften_k), 0).astype(np.float32) / 255.0

    coherence = compute_aolp_coherence(aolp, ksize=coherence_ksize)
    tophat = compute_dolp_tophat(dolp, ksize=tophat_ksize)
    tophat_norm = stretch_dolp_for_display(tophat)

    combined = np.clip(w_aolp * coherence + w_edge * edge_norm + w_dolp * tophat_norm, 0.0, 1.0)
    return cv2.applyColorMap((combined * 255).astype(np.uint8), cv2.COLORMAP_JET)
