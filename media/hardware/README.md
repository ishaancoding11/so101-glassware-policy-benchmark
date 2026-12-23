# Hardware gallery

Real captures from rig setup, copied here (originals also remain in the
gitignored `outputs/captured_images/` and `media/camera_tests/final_verification/`).
**No longer shown in the top-level README or `docs/hardware.md`** (which now
just list the equipment plainly) — kept for documentation history.

- `rig_overhead_view.png`, `rig_closeup_view.png`, `rig_third_camera_view.png`
  — three simultaneous captures (`opencv__dev_video0/2/3`) from a camera
  setup/check session, showing the SO-101 gripper, the camera PCB, and a
  translucent test container on the workspace.
- `wrist_camera_module_closeup.png` — the camera PCB mounted on the SO-101
  gripper (from `media/camera_tests/final_verification/fixed_wrist.png`).

**Note on color**: `rig_third_camera_view.png` and
`wrist_camera_module_closeup.png` have a distinct orange/blue color cast.
This is **not** a confirmed polarization-camera rendering — these were
captured via plain OpenCV `/dev/videoN` access (per the `opencv__dev_video*`
filenames), and the project's actual polarization driver
(`src/lerobot/cameras/aravis_polarization/`) requires GenICam/Aravis access
to a raw polarization-mosaic pixel format that OpenCV cannot read at all.
The color cast here is most likely just camera unit/white-balance
variation. The real, verified AoLP/DoLP polarization overlay is in
`media/demos/glass_cup_placed_on_scale_polarization_still.png` and
`media/demos/glass_cup_pick_and_place_polarization.gif` — see
`media/README.md`.
