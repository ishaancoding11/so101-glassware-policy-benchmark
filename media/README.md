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
- `hardware/` — early rig/setup photos (see `media/hardware/README.md` —
  these are plain OpenCV captures, **not** polarization-camera output).
  **No longer shown in the top-level README or `docs/hardware.md`**, which
  now just list the equipment plainly (2 SO-101 arms, 2 RGB cameras, 1
  electronic scale, 1 FLIR polarization camera) instead of showing old setup
  photos; kept here for documentation history. The real polarization example
  is in `demos/`, below.
- `demos/` — the top-level README's showcased footage, all from episode 0 of
  `Ishaan-codes11/pick_place_glass_cup_combo11_20261207_20261208_224323`
  (the "fused polarization+RGB" training dataset, see
  [`docs/experiments.md`](../docs/experiments.md)), read from the local HF
  dataset cache (`~/.cache/huggingface/lerobot/...`) on the machine this was
  recorded on — **not duplicated into this repo as a full dataset**, only
  these derived GIF/still files are:
  - `glass_cup_three_views_sync.gif` — **the main README hero**: `front`,
    `wrist`, and `polarization` camera streams, synchronized side by side,
    full ~12s episode.
  - `glass_cup_three_views_on_scale.png` — the same three views as a single
    labeled still, at the moment the cup lands on the scale.
  - `glass_cup_rgb_vs_polarization_farview.png` — **the key comparison**:
    `front` vs. `polarization`, same far-away vantage point, cup alone on
    the table (no proximity advantage for either camera) — this is the
    clearest evidence that the polarization signal itself, not just camera
    placement, makes the glass cup's edges stand out.
  - `glass_cup_pick_and_place_front.gif`, `glass_cup_pick_and_place_polarization.gif`
    — full-resolution single-camera GIFs of the same episode (front-only,
    polarization-only).
  - `glass_cup_placed_on_scale_still.png` / `..._polarization_still.png` —
    the original matched front/polarization stills this comparison grew out
    of, superseded by the farview/three-views images above; kept for
    documentation history.
  - `glass_cup_before_still.png`, `glass_cup_wrist_closeup.png` — supporting
    stills (cup on the table before pickup; wrist-camera close-up after
    placement).
  - `so101_pick_place_pipeline_check.gif`, `overhead_grasp_still.png`,
    `overhead_place_still.png` — **older** material, derived from
    `dataset_checks/videos/observation.images.overhead/` (a toy object, used
    only to sanity-check the recording pipeline before real data collection
    — not the glass-cup task). Kept for documentation history; no longer
    the README's showcased demo.

See [`docs/media_manifest.md`](../docs/media_manifest.md) for the exact
original-path -> new-path mapping (nothing was renamed beyond directory
grouping — original filenames were kept since they were already descriptive).

Large image/video files under this directory are tracked with **Git LFS**
(see `.gitattributes`) — run `git lfs pull` after cloning to fetch them.
