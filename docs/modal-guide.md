# Modal setup guide: Volume with the Casting data (task #14)

Repeats every step from a fresh Modal account. Commands are run from the repo root, in PowerShell
or bash, through `uv run` so the pinned Modal client (`modal` in `pyproject.toml`) is used.

| Item | Value |
|---|---|
| Workspace | `dtaa2105ta` (shown by `uv run modal profile current`; yours will differ) |
| Volume | `hssiad-casting` (private, Volume v1, default; ~4k files is far below v1's recommended 50k) |
| Mount path in jobs | `/data` (so `/data/Casting_class1/...` and `/data/split.json`) |
| GPU for the hello job | `T4`, the smallest on Modal's list |
| Job file | `modal_jobs/hello_gpu.py` (directory is not named `modal/` so it cannot shadow the package) |

Dataset use is non-commercial with attribution. The Volume is private; nothing from `HSS-IAD/` is
committed to git (`.gitignore`).

## 1. Install

```bash
uv sync            # installs modal 1.x from the lockfile; no PyTorch or other DL library
uv run modal --version
```

## 2. Log in

```bash
uv run modal setup          # opens a browser; needs a Modal account (Starter plan: $30/month free credit)
uv run modal token info     # verifies; also shows the workspace
uv run modal profile current
```

The token is written to `~/.modal.toml` (Windows: `C:\Users\<you>\.modal.toml`), outside the repo.
Never paste it into the repo, an issue, or this guide. In CI/other machines use the
`MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` environment variables instead.

## 3. Before uploading: local counts

```bash
uv run python -c "from pathlib import Path; from project1.volume_counts import count_tree; import json; print(json.dumps(count_tree(Path('HSS-IAD')), indent=1))"
```

## 4. Create the Volume

```bash
uv run modal volume create hssiad-casting
uv run modal volume list
```

## 5. Upload data and `split.json`

```bash
uv run modal volume put hssiad-casting HSS-IAD/Casting_class1 /Casting_class1
uv run modal volume put hssiad-casting HSS-IAD/Casting_class2 /Casting_class2
uv run modal volume put hssiad-casting HSS-IAD/Casting_class3 /Casting_class3
uv run modal volume put hssiad-casting split.json /split.json
```

Check the structure right after the first put (the directory must not be nested twice):

```bash
uv run modal volume ls hssiad-casting /Casting_class1   # expect: DISthresh ground_truth test train
uv run modal volume ls hssiad-casting /                 # expect: Casting_class1..3 and split.json
```

If `ls` shows `/Casting_class1/Casting_class1`, delete the wrong path with
`uv run modal volume rm -r hssiad-casting /Casting_class1` and put again with another remote path.

### Re-upload after `split.json` changes

```bash
uv run modal volume put --force hssiad-casting split.json /split.json
```

The hello job compares the sha256 of `split.json` locally and on the Volume.

### Volume size

The CLI has no size command. Use the Modal dashboard (Storage > Volumes), or inside a container
`du -sh /data`. `df` returns placeholder values on Volumes.

## 6. Verify, detect an interrupted upload, resume

```bash
uv run modal run modal_jobs/hello_gpu.py
```

The job starts a T4 container, prints the GPU name, and compares file counts per class and per
subdirectory with the local `HSS-IAD/` counts (same counting rule, `src/project1/volume_counts.py`):
non-hidden regular files, recursive. It exits with code 1 and a one-line message if any count
differs, a class is missing, or `split.json` differs. Last line on success: `OK: Volume matches the local data.`

**Interrupted upload / count mismatch:** the table shows which `class/subdir` differs. Resume by
re-running the same `put` command with `--force` (it overwrites existing files, so it is safe to
repeat; ~350 MB). Then run the job again.

## 7. Failure messages (shown once)

Wrong Volume name:

```bash
# PowerShell
$env:HSSIAD_VOLUME = "does-not-exist"; uv run modal run modal_jobs/hello_gpu.py; Remove-Item Env:HSSIAD_VOLUME
```

The Modal CLI stops before the job starts, with a one-line message and no stack trace (output below). Missing data (a class not uploaded) prints `FAILED: ... Casting_classN/ is missing or empty on the
Volume ...`. Pasted output of both runs: see "Measured results" below.

## 8. Cost

- Price used: T4 = $0.000164 per second = $0.59 per hour (0.000164 x 3600), from
  <https://modal.com/pricing>, read 2026-11-25 (the page shows no effective date). Only the GPU
  line is estimated; CPU/memory lines are small and the Modal dashboard shows the actual bill.
- Cap for this issue: $0.5, counted against the $50 project cap. Maximum timeout from the cap:
  cap / price per second = 0.5 / 0.000164 = 3048 s (about 50.8 min). The job timeout is set to
  600 s, below that bound (`JOB_TIMEOUT_S` in `volume_counts.py`, tested).
- The job prints two estimates: in-container seconds (lower bound of the bill) and wall-clock
  seconds (includes cold start and result transfer, upper bound).

## Measured results

Run of 2026-11-25, workspace `dtaa2105ta`, Volume `hssiad-casting`.

| Item | Value |
|---|---|
| GPU name reported by `nvidia-smi` | Tesla T4, 15360 MiB |
| In-container | 1.3 s = 0.00036 GPU-h = $0.00021 |
| Wall-clock (incl. cold start) | 5.8 s = 0.00160 GPU-h = $0.00094 |
| Volume size (dashboard) | 337.6 MiB (local `HSS-IAD/` is 348 MB by `du`, same data in different units) |
| Budget used vs cap | about $0.001 of $0.5 |

Count comparison (local vs Volume), as printed by the job:

| class | subdir | local | volume | match |
|---|---|---:|---:|---|
| Casting_class1 | DISthresh/good | 440 | 440 | yes |
| Casting_class1 | ground_truth/defective | 19 | 19 | yes |
| Casting_class1 | test/defective | 19 | 19 | yes |
| Casting_class1 | test/good | 12 | 12 | yes |
| Casting_class1 | train/good | 440 | 440 | yes |
| Casting_class2 | DISthresh/good | 1242 | 1242 | yes |
| Casting_class2 | ground_truth/defective | 49 | 49 | yes |
| Casting_class2 | test/defective | 49 | 49 | yes |
| Casting_class2 | test/good | 39 | 39 | yes |
| Casting_class2 | train/good | 1242 | 1242 | yes |
| Casting_class3 | DISthresh/good | 95 | 95 | yes |
| Casting_class3 | ground_truth/defective | 23 | 23 | yes |
| Casting_class3 | test/defective | 23 | 23 | yes |
| Casting_class3 | test/good | 18 | 18 | yes |
| Casting_class3 | train/good | 341 | 341 | yes |
| **total** | | 4051 | 4051 | yes |

`split.json` sha256 is the same locally and on the Volume
(`b9b9b8d3731e52ac701c0890e6ab6d761fe6ea51cde5de6109943a9ebb45c39b`).

The total is 4051, not 4052 (the plain file count under the class directories): the counting rule
skips hidden files and `HSS-IAD/Casting_class2/.DS_Store` is one of them.

### Failure message for a wrong Volume name

Output of `HSSIAD_VOLUME=nope` (2026-11-25):

```text
Stopping app - uncaught exception raised locally: NotFoundError("Volume 'nope' not found in environment 'main'").
Error: Volume 'nope' not found in environment 'main'
```
