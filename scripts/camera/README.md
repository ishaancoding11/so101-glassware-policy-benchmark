# Camera debugging tools

Interactive viewers, not automated scripts — run them locally with a display
attached (they use OpenCV `highgui` windows, which need a GUI environment).

- `multi_camera_viewer.py` — live view of all connected cameras (front,
  wrist, polarization) side by side.
- `live_rerun_viewer.py` — streams camera feeds to [Rerun](https://rerun.io/)
  for inspection.
