# Aravis polarization camera driver

Project-specific camera backend — **not part of upstream LeRobot**. Added to
drive a FLIR Blackfly S fitted with a Sony IMX250MZR/MYR polarization-filter-
array sensor via Aravis (GenICam/GigE Vision), for the polarization-vs-RGB
experiment matrix in [`docs/experiments.md`](../../../../docs/experiments.md).

- `configuration_aravis_polarization.py` — `AravisPolarizationCameraConfig`
  dataclass (registered as `CameraConfig.register_subclass("aravis_polarization")`).
  Its docstring is the primary reference for every tunable (gain, exposure
  targeting, warmup, etc.) — see also [`docs/hardware.md`](../../../../docs/hardware.md).
- `camera_aravis_polarization.py` — `AravisPolarizationCamera`, the runtime
  driver: connection/auto-exposure/frame-read logic.
- `polarization_math.py` — `compute_aolp_dolp_overlap`, converting the raw
  polarization-filter-array image into an AoLP/DoLP HSV overlay so the rest
  of LeRobot (recording, training, rollout) treats this like any other
  3-channel camera.

## Install notes (verified from `utils/import_utils.py`)

The Aravis/GenICam Python bindings (`gi` / PyGObject) are **not** a `uv`-
managed pip dependency — they're not declared in `pyproject.toml` at all.
This project instead borrows the `gi` package from a separate conda
environment (`~/miniconda3/envs/lerobot`, same CPython 3.12 ABI), by
*appending* that conda env's `site-packages` to `sys.path` at import time
(see `import_utils.py`, `_pygobject_available`). It's appended rather than
prepended deliberately: prepending it once caused `torchvision::nms` to
resolve against the conda env's own torch/torchvision instead of this
project's `uv` venv, breaking a C-extension ABI match.

**To set this up on a new machine**: install Aravis + PyGObject into a conda
env named `lerobot` (not this project's `uv` venv), matching CPython 3.12.
**TODO: write the exact conda install commands** (apt packages for
`libaravis`/GObject-introspection, then `conda install`/`pip install
pygobject`) — this reorg confirmed *how* the fallback works but didn't
re-derive the original install steps from scratch.
