# Media

- `readme/` — upstream LeRobot's own README assets (logo, generic demo
  images/videos) — untouched, used by the project README if still referenced.
- `camera_tests/` — camera debugging snapshots, moved here (and grouped by
  what they tested) from the old top-level `cam_test/` dump:
  - `usb_bandwidth/` — USB throughput tests (`usbfs_test_*`).
  - `exposure_and_gain/` — exposure/gain tuning shots (`cam_0*`, `cam_2*`).
  - `color_check/` — color-accuracy checks.
  - `zmq_transport/` — ZMQ camera-transport tests.
  - `final_verification/` — final pre-recording sanity-check shots.
- `dataset_checks/` — dataset-format verification dumps, moved from the old
  top-level `dataset_check/`: sample frames plus a full mini sample
  (`meta/`, `videos/`) used to sanity-check a recorded dataset's structure.
- `hardware/` — rig/setup photos for the project README gallery (see
  `media/hardware/README.md` for an important caveat on color casts —
  **none of these are confirmed polarization-camera output**).
- `demos/` — derived from `dataset_checks/videos/observation.images.overhead/`:
  - `so101_pick_place_pipeline_check.gif` — 8s loop of the SO-101 arm
    performing a pick-and-place motion, used in the top-level README.
  - `overhead_grasp_still.png`, `overhead_place_still.png` — static stills
    from the same clip.

  **Important**: this clip is from a **dataset-format verification
  recording, not the glass-cup task** — the object being moved is a toy
  (used to sanity-check the recording pipeline before a real data-collection
  session), and the corresponding wrist-camera video for this same clip is
  entirely black (camera was dark/disconnected during this particular
  recording — see `docs/media_manifest.md`). No footage of the actual
  glass-cup task or of the polarization camera's rendered output exists
  anywhere in this repository yet (polarization frames are computed at
  runtime and only ever saved inside the HF Hub-hosted datasets, not as
  loose files here) — **TODO: add real task/eval footage once available.**

See [`docs/media_manifest.md`](../docs/media_manifest.md) for the exact
original-path -> new-path mapping (nothing was renamed beyond directory
grouping — original filenames were kept since they were already descriptive).

Large image/video files under this directory are tracked with **Git LFS**
(see `.gitattributes`) — run `git lfs pull` after cloning to fetch them.
