# Hardware

## Table of contents

- [SO-101 arm](#so-101-arm)
- [Cameras](#cameras)
  - [Polarization camera driver](#polarization-camera-driver)
  - [Modalities](#polarization-only-vs-fused-vs-rgb-only-modalities)
- [Camera mount](#camera-mount)

## SO-101 arm

Low-cost 6-DOF follower/leader arm pair (Feetech STS3215 servos), used as the
manipulation platform for this project's wet-lab pick-and-place task
(grasping a glass cup). Calibration, motor-ID diagnosis and gripper-range
issues encountered on this project are logged in
[`docs/setup/session_notes_2026-09.md`](setup/session_notes_2026-09.md) and
the one-off fix scripts in [`scripts/calibration/`](../scripts/calibration/README.md).

See `AGENT_GUIDE.md` (repo root) for the general SO-101 setup/calibration/
recording walkthrough — that doc is policy- and hardware-generic; this page
only covers what's specific to this project's rig.

## Cameras

<p align="center">
  <img src="../media/demos/glass_cup_three_views_on_scale.png" width="90%" alt="Front, wrist, and polarization views of the glass cup on the scale">
</p>
<p align="center"><sub>All three camera streams, same training episode, same instant. From <code>Ishaan-codes11/pick_place_glass_cup_combo11_20261207_20261208_224323</code>, episode 0. See the <a href="../README.md#gallery">README gallery</a> for the far-view RGB-vs-polarization comparison that isolates the polarization signal itself (not just proximity) as the source of the glass cup's visibility.</sub></p>

Verified from the actual recorded datasets' feature names
(`meta/info.json`), each episode has up to **three** image streams —
not every dataset variant records all three:

- **`front`** — standard RGB (OpenCV-backed) camera, fixed overhead-ish view of the whole workspace.
- **`wrist`** — a second standard RGB camera mounted on the gripper.
- **`polarization`** — a **FLIR Blackfly S** machine-vision camera fitted with
  a **Sony IMX250MZR/MYR** polarization-filter-array sensor, accessed via
  **Aravis** (GenICam/GigE Vision). This is the project's actual
  experimental variable.

<p align="center">
  <img src="../media/hardware/wrist_camera_module_closeup.png" width="45%" alt="Camera module mounted on the SO-101 gripper">
  <img src="../media/hardware/rig_overhead_view.png" width="45%" alt="Rig overhead setup view">
</p>
<p align="center"><sub>Left: a camera module mounted on the SO-101 gripper during rig setup (<code>media/hardware/wrist_camera_module_closeup.png</code>) — a plain OpenCV capture, not the polarization rendering shown above. Right: overhead rig-setup check (<code>media/hardware/rig_overhead_view.png</code>). See <a href="../media/hardware/README.md"><code>media/hardware/README.md</code></a>.</sub></p>

### Polarization camera driver

Implemented from scratch for this project at
[`src/lerobot/cameras/aravis_polarization/`](../src/lerobot/cameras/aravis_polarization/)
(not part of upstream LeRobot — see
[`src/lerobot/cameras/aravis_polarization/README.md`](../src/lerobot/cameras/aravis_polarization/README.md)).

Key facts (see `configuration_aravis_polarization.py` docstring for full detail):

- The sensor's raw polarization-filter-array output is converted to an
  **AoLP/DoLP HSV overlay** (hue = angle of linear polarization, value =
  degree of linear polarization) by `polarization_math.compute_aolp_dolp_overlap`,
  so downstream code (recording, training, rollout) sees a normal 3-channel
  image and needs no polarization-specific handling.
- No hardware auto-exposure/auto-gain: a software auto-exposure loop targets
  a fixed percentile/value of the raw image; gain is fixed (`gain_db`,
  default 12 dB) as a deliberate latency/noise tradeoff — this camera is
  meaningfully slower per-frame (tens to ~170ms) than the RGB cameras.
- `camera_id=None` auto-selects the camera if exactly one Aravis device is
  connected; set it explicitly (e.g. `"FLIR-1E10012556B2-012556B2"`) if more
  than one is present.

### "Polarization-only" vs "fused" vs "RGB-only" modalities

Verified directly from each dataset's `meta/info.json` feature list (not
assumed) — these are **not** a clean 1:1 camera swap across the three
modalities:

| Modality | Dataset | Image features present |
|---|---|---|
| RGB-only | `..._combo11_no_pol_20261210` | `front`, `wrist` (both plain RGB — no polarization camera at all) |
| Fused polarization+RGB | `..._combo11_20261207_20261208_224323` | `front`, `wrist`, `polarization` (all three) |
| Polarization-only | `..._combo11_wristpol_only_20261213` | `wrist`, `polarization` (**`front` dropped; `wrist` RGB is still present**) |

So "polarization-only" is really "no `front` camera" — it still includes
the plain RGB `wrist` stream alongside `polarization`, not a pure
polarization-with-zero-RGB input. The polarization-only variant is built by
dropping the `front` feature from the fused combo #11 recording via
[`scripts/training/drop_polarization_feature.py`](../scripts/training/README.md),
not from a separate recording session.

## Camera mount

Physical mounting notes (wrist camera placement, cabling, USB/GigE topology)
are not yet written up as a standalone doc.
**TODO: add a camera mount writeup (photos + rationale) here** — flag if you'd
like this generated from `media/camera_tests/` images or written fresh.
