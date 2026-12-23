# Vendored LeRobot (forked, patched)

This directory is **upstream [huggingface/lerobot](https://github.com/huggingface/lerobot)**,
forked at commit [`2774d9b`](https://github.com/huggingface/lerobot/commit/2774d9bddcbbda50e697e162e89e7eaada8d7105)
(`fix(record): preserve compressed images during reset (#4527)`, 2026-09-07,
`pyproject.toml` version `0.6.2`), with project-specific patches and one new
camera driver on top. `tests/`, `examples/`, `docs/source/`, `docker/`,
`.github/`, `scripts/ci/`, and `utils/` at the repo root are all upstream's
own tooling/docs, unmodified, and are not part of this project's deliverable
— they're kept so the fork stays buildable/testable against upstream's own
suite.

## What's been changed vs. upstream

Patches (`git diff 2774d9b -- <path>` for full detail):

- `cameras/utils.py`
- `policies/pi0/modeling_pi0.py`
- `rollout/strategies/core.py`
- `scripts/lerobot_calibrate.py`, `lerobot_record.py`, `lerobot_rollout.py`, `lerobot_teleoperate.py`
- `utils/import_utils.py`

New (not in upstream):

- `cameras/aravis_polarization/` — FLIR Blackfly S polarization camera
  driver built for this project. See
  [`cameras/aravis_polarization/README.md`](cameras/aravis_polarization/README.md).

The original upstream project README (replaced at the repo root by this
project's own README) is preserved at
[`UPSTREAM_README.md`](UPSTREAM_README.md).

## Pulling upstream updates

This fork has **not** pulled any upstream commits since `2774d9b` — every
commit after that point (`d20b206d` onward) is this project's own work. If
you want to catch up to current upstream, re-check the patched files above
for conflicts first; they're small and targeted, so conflicts should be rare
and easy to resolve by hand.
