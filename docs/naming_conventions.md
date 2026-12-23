# Naming conventions

## Table of contents

- [Runs, configs, checkpoints](#runs-configs-checkpoints)
  - [Existing runs were NOT renamed](#existing-runs-were-not-renamed)
- [Datasets](#datasets)
- [Media files](#media-files)

## Runs, configs, checkpoints

Going forward, every new run should follow:

```
{policy}_{modality}_{date}
```

- `policy`: `act` / `smolvla` / `pi05` / `diffusion`
- `modality`: `rgb` / `fused` / `polarization`
- `date`: `YYYYMMDD` (recording or training start date)

Example: `pi05_polarization_20261213`.

This applies to:
- `--job_name` / `--policy.repo_id` passed to `lerobot-train`
- The `output_dir=outputs/train/<name>` directory
- The config file's *contents* reference this name, though the config file
  itself lives at the fixed path `configs/{policy}/{modality}.yaml` (no date
  in the filename — a given policy/modality cell has one canonical config,
  superseded in place as it's re-run, not versioned by filename).

### Existing runs were NOT renamed

`outputs/train/{policy}_combo11_{pol,rgb_only}` and
`outputs/train/{policy}_wristpol_only` (11 directories, ~161 GB, gitignored)
keep their original names. They predate this convention, and renaming them
was judged unsafe/low-value for this reorganization:

- Three of them (`pi05_combo11_pol`, `pi05_combo11_rgb_only`,
  `pi05_wristpol_only`) are **actively being trained/resumed right now** —
  `scripts/monitoring/stall_watchdog.sh` is running and
  `scripts/training/run_training_pi05_and_wristpol.sh` hardcodes these exact
  paths as both `--output_dir` and the resumable checkpoint location.
  Renaming the directory out from under a live/resumable training process
  risks breaking `--resume=true` checkpoint discovery.
- The other 8 are already uniquely identified by `{policy}_{modality}` alone
  (one run per cell) — a date suffix would add no disambiguation, only risk,
  for zero benefit.

If you want them renamed later (once the pi0.5 runs finish), the mapping
would be mechanical — see `docs/media_manifest.md` for the pattern used for
the media-file rename/manifest approach, which would be repeated here.

## Datasets

Existing dataset names (`pick_place_glass_cup_combo11_<...>`) predate this
convention too and were left as-is (renaming an HF dataset repo is a
separate, higher-stakes action than a local directory rename — not done
here). New recordings should follow:

```
{task}_{modality}_{date}
```
e.g. `pick_place_glass_cup_polarization_20270110`.

## Media files

See [`docs/media_manifest.md`](media_manifest.md) — every file moved into
`media/` during this reorganization is listed there with its original path,
so nothing is lost even though the files now live under organized,
by-test-type subfolders rather than their original flat/ad hoc names.
