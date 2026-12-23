# Renaming the repo to `wet-lab-so101`

The folder was **not** renamed as part of this reorganization (per your
instruction). Here's what would break and the safe order of steps to do it
yourself.

## What would break

1. **15 scripts hardcode the absolute path `/home/ishaan-iyer/so101-lerobot`**
   (every one does `cd /home/ishaan-iyer/so101-lerobot` near the top, so it
   works regardless of the caller's own `$PWD` — but it will stop working
   the instant the directory is renamed):
   ```
   scripts/data_collection/record_glass_cup_full.sh
   scripts/data_collection/resume_glass_cup_full.sh
   scripts/data_collection/record_glass_cup_test.sh
   scripts/data_collection/record_glass_cup_test_single.sh
   scripts/training/train_smolvla_glass_cup.sh
   scripts/training/run_training_pi05.sh
   scripts/training/auto_resume_train.sh
   scripts/training/run_training_queue.sh
   scripts/training/train_with_autoresume.sh
   scripts/training/run_remaining_training_queue.sh
   scripts/training/resume_train_smolvla_glass_cup.sh
   scripts/training/run_training_queue_combo11.sh
   scripts/training/run_training_pi05_and_wristpol.sh
   scripts/monitoring/watch_and_restart.sh
   scripts/monitoring/outer_watchdog_combo11.sh
   ```
   (`stall_watchdog.sh`, still at the repo root as of this reorg, likely has
   the same pattern — check it once it's safe to touch.)

2. **The `uv` venv's editable install** (`.venv/`) records the absolute
   source path for the editable `lerobot` package. After a rename, imports
   will still probably work by luck (Python resolves via the `.pth`/
   `__editable__*` finder which may use a relative-ish mechanism depending on
   uv's version) but this is not guaranteed — **don't rely on it**, just
   re-sync (see steps below).

3. **No crontab, systemd user units, or shell rc files** on this machine
   reference the old path (checked) — nothing to fix there.

4. **Not affected**: the git remote URL, `CLAUDE.md` (a *relative* symlink
   to `AGENTS.md`), the Aravis conda-env `sys.path` fallback (uses
   `~/miniconda3/...`, not this repo's path), and `pyproject.toml`'s
   `name = "lerobot"` (the Python package name is independent of the
   checkout directory name).

5. **Anything outside this checkout** you haven't told me about: your shell
   history/aliases, any other machine/terminal session with this path open,
   IDE workspace settings, or a second clone — none of these are things I
   can see or verify from here.

## Safe rename steps

```bash
# 1. Make sure there's nothing running that depends on the old path --
#    in particular, scripts/monitoring/stall_watchdog.sh is live as of this
#    reorg. Wait for the pi0.5 training queue to finish (or kill the
#    watchdog + confirm no training process is active) first.
ps aux | grep -E "train|stall_watchdog"

# 2. Rename the directory
mv /home/ishaan-iyer/so101-lerobot /home/ishaan-iyer/wet-lab-so101
cd /home/ishaan-iyer/wet-lab-so101

# 3. Fix the hardcoded absolute path in all 15 (+ stall_watchdog.sh) scripts
grep -rl "/home/ishaan-iyer/so101-lerobot" --include="*.sh" . \
  | xargs sed -i 's#/home/ishaan-iyer/so101-lerobot#/home/ishaan-iyer/wet-lab-so101#g'

# 4. Re-sync the venv so the editable install points at the new path
uv sync --locked --extra all

# 5. Sanity check
uv run lerobot-train --help > /dev/null && echo OK
bash -n scripts/training/*.sh scripts/monitoring/*.sh scripts/data_collection/*.sh && echo OK

# 6. If you want the GitHub remote renamed too (separate from the local
#    folder), do it on GitHub's side, then:
git remote set-url origin <new-url>
```

Also update any Weights & Biases / HF Hub job configs or CI that reference
the GitHub repo name, if you rename it there too (this reorg did not touch
`origin`, which is still `ishaancoding11/so101-lerobot-ishaan`).
