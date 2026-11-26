# Modal setup guide: Volume with the Casting data (task #14)

Repeats every step from a fresh Modal account. Commands are run from the repo root, in PowerShell
or bash, through `uv run` so the pinned Modal client (`modal` in `pyproject.toml`) is used.

| Item | Value |
|---|---|
| Workspace | `dtaa2105ta` (shown by `uv run modal profile current`; yours will differ) |
| Volume | `hssiad-casting` (private, Volume v1, default; ~4k files is far below v1's recommended 50k) |
| Mount path in jobs | `/data` (so `/data/Casting_class1/...` and `/data/split.json`) |
| GPU for the hello job | `T4`, the smallest on Modal's list |
| Job file | `modal_jobs/legacy/hello_gpu.py` (directory is not named `modal/` so it cannot shadow the package) |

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
uv run modal run modal_jobs/legacy/hello_gpu.py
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
$env:HSSIAD_VOLUME = "does-not-exist"; uv run modal run modal_jobs/legacy/hello_gpu.py; Remove-Item Env:HSSIAD_VOLUME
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

---

# Part 2: Modal image for Dinomaly2 (task #15)

Labels: [P] statement from the Dinomaly2 repo/README, [M] our measurement, [A] assumption.

| Item | Value |
|---|---|
| Submodule path | `third_party/Dinomaly2` (`.gitmodules`), upstream <https://github.com/guojiajeremy/Dinomaly2>, license Apache-2.0 [P] (README line 14) |
| **Pinned commit** | `d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17` (upstream `main` head on 2026-11-25, commit date 2026-11-03, message "Update") |
| Job file | `modal_jobs/legacy/dinomaly2_check.py` (helpers: `src/project1/dinomaly2_check.py`, tests: `tests/test_dinomaly2_check.py`) |
| GPU | `T4` (cheapest; the GPU for training is decided in #17) |
| Weights Volume | `project1-backbones`, mounted at `/weights` (created by the job on first run) |
| Cap for this issue | $1; timeout `JOB_TIMEOUT_S` = 900 s (cap / price per second = 6097 s is the bound; tested) |

The upstream code is not edited: `ruff` excludes `third_party/` (`pyproject.toml`), and the check job
refuses to run if the submodule has local modifications.

## 9. Get and update the submodule

```bash
git clone --recurse-submodules https://github.com/DTaa2105ta/Project1.git   # fresh clone
git submodule update --init --recursive                                       # existing clone
git submodule status      # a leading "-" = not checked out, "+" = not at the pinned commit
```

CPU CI (`actions/checkout` without `submodules:`) does not fetch it and does not need it: no CI test
reads upstream code (`tests/test_dinomaly2_check.py` builds its own throw-away git repos).

**Changing the pin on purpose** (a later task, never silently): in `third_party/Dinomaly2` run
`git fetch && git checkout <commit>`, then commit the new gitlink together with the new hash in the
README and in this guide (`test_readme_and_guide_record_the_pinned_commit` fails otherwise), and
re-run the check job.

## 10. Versions the repo requires (resolves the plan's "unverified" note)

| Source line | Content |
|---|---|
| `requirements.txt:20-21` [P] | `torch==2.9.0+cu128`, `torchvision==0.24.0+cu128` |
| `requirements2.txt:3-4` [P] | `torch==2.9.0`, `torchvision==0.24.0` (with `--find-links https://download.pytorch.org/whl/torch_stable.html`, line 1) |
| `README.md:30` [P] | `conda create -n my_env python=3.10` |
| `README.md:36` [P] | "Our experiments are conducted on NVIDIA GeForce RTX 3090/4090/5090." |

Plan 11.1 said "torch/CUDA version of the repo is unverified [A]". **Now verified by running** [M]
(run of 2026-11-25 on Modal): the image has exactly `torch 2.9.0+cu128`, `torchvision 0.24.0+cu128`,
CUDA 12.8 (cuDNN 9.10.2), and the Dinomaly2 model (repo's default small config) does a finite
forward pass on a T4. The two requirements files agree on 2.9.0 / 0.24.0; they differ only in the
CUDA build tag. Not verified: that this torch version is what produced the paper's numbers (the repo
does not say).

Our deviations from upstream's environment [M]. Python and numpy differ because the project is on
Python 3.12 and `numpy>=2.5.5`; the others are what the lockfile resolved:

| Package | Upstream (`requirements.txt`) | Our image |
|---|---|---|
| Python | 3.10 (README:30) | 3.12.6 |
| numpy | 2.4.4 | 2.5.5 |
| opencv-python-headless | 4.12.0.88 | 4.14.0.94 (constrained `<5`; 5.x is not used) |
| timm | 1.0.26 | 1.0.31 |
| pandas / scikit-image / tifffile | 3.0.2 / 0.25.2 / 2025.5.10 | 3.1.1 / 0.26.0 / 2026.11.16 |
| scikit-learn / scipy / Pillow | 1.8.0 / 1.17.1 / 12.2.0 | from the project's lock (newer) |
| not installed | fvcore, open3d, omegaconf, openpyxl, matplotlib, regex, ftfy, setuptools, tqdm | not on the import path of `dinomaly_2D.py` (the check job imports it successfully) |

No numeric effect has been measured yet; #17/#20 reproduce training, where it would show.

## 11. The image and the check job

Dependencies live in the `dl` group of `pyproject.toml` (torch, torchvision, timm, opencv,
scikit-image, pandas, tifffile, natsort). `uv sync` and CI do not install it (default groups =
`dev`); the Modal image does:

```text
modal.Image.debian_slim("3.12").uv_sync(groups=["dl"], extra_options="--no-dev")   # = uv sync --frozen
    + add_local_dir(third_party/Dinomaly2 -> /opt/Dinomaly2, no .git)
    + add_local_python_source("project1")
```

On Linux `torch`/`torchvision` come from `https://download.pytorch.org/whl/cu128`
(`[tool.uv.sources]` with a `sys_platform == 'linux'` marker); on other platforms from PyPI, so
`uv lock` still resolves on Windows. `uv.lock` and the submodule gitlink are in the same PR.

Run from the repo root. On Windows set UTF-8 first, otherwise Modal's progress marks crash the CLI
with a `charmap` error:

```powershell
$env:PYTHONUTF8 = "1"
uv run modal run modal_jobs/legacy/dinomaly2_check.py
```

What it checks, in order:

1. **Locally, before building anything:** the submodule exists, is at the commit recorded in the
   superproject `HEAD`, and has no local edits. Messages (produced by the real job, exit code 1):

   ```text
   FAILED: third_party/Dinomaly2/ is missing or empty (the submodule is not checked out): run `git submodule update --init --recursive`.
   FAILED: third_party/Dinomaly2 is not at the pinned commit: checked out a10872b725df, recorded d03187ac76e1. Run `git submodule update --init` to return to the pin, or commit the new gitlink on purpose (and update the README/guide hash).
   FAILED: third_party/Dinomaly2 has local modifications; the upstream code must not be edited. Discard them with `git -C third_party/Dinomaly2 checkout -- .` and `git -C third_party/Dinomaly2 clean -fd`.
   ```

   The gitlink must be *committed*: with it only staged the job says "not a pinned submodule".
2. **On the GPU:** prints Python, torch, torchvision, CUDA, cuDNN, GPU and the torch arch list; fails if
   the GPU's `sm_xx` is not in that list.
3. Imports `dinomaly_2D`, `dataset`, `utils`, `optimizers`, `models.uad`, `models.vit_encoder`.
4. Downloads the weights through the repo's own `vit_encoder.load` (next section).
5. Builds `Dinomaly` with the repo's defaults (`dinomaly_2D.py`: small backbone, noisy bottleneck
   dropout 0.4, linear attention, 2 loose-constraint groups, context-aware recentering) and runs one
   forward pass (batch 2, 392 px, train mode). Fails on NaN/Inf.
6. Prints the weights table, sizes and cost; exits 0 only if every check passed.

The upstream code builds the model inline inside `train()` (`dinomaly_2D.py`), so there is no
importable constructor function; the job repeats those lines with the repo's classes. The adapter
(#17) must do the same or wrap them.

## 12. Weights: DINOv2 with registers

The repo's default backbone is `dinov2reg_vit_small_14` (`dinomaly_2D.py`, `--backbone` default).
`models/vit_encoder.py` `load()` downloads the file below with `torch.hub.download_url_to_file` into
`WEIGHTS_DIR` (default `./backbones/weights`, relative to the current directory; the job passes
`/weights/backbones/weights` on the Volume). A file that already exists is not downloaded again, and
the filename has no hash suffix, so **upstream does no checksum verification** [M].

Output of the job (fresh download, 2026-11-25) [M]:

| item | value |
|---|---|
| file name | `dinov2_vits14_reg4_pretrain.pth` |
| size on Volume | 88291785 B (84.2 MiB) |
| size announced by server (HEAD, Content-Length) | 88291785 |
| download complete (sizes equal) | yes |
| downloaded in this run | yes (the next run: "no (cached on the Volume)") |
| source URL | <https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_reg4_pretrain.pth> |
| sha256 | `f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb` |
| stored at | Volume `project1-backbones`, `/backbones/weights/dinov2_vits14_reg4_pretrain.pth` |
| missing / unexpected keys on load | none / none |

Upstream loads with `strict=False`, which would hide a mismatch; the job reloads the file and reports
the missing/unexpected keys itself (none). The download ran at about 170 MB/s (under 1 s). The base
and large variants (`dinov2_vitb14_reg4_pretrain.pth`, `dinov2_vitl14_reg4_pretrain.pth`) are not
downloaded; #17 decides the backbone.

To list or reset the cache: `modal volume ls project1-backbones /backbones/weights` and
`modal volume rm project1-backbones /backbones/weights/<file>`. In Git Bash set
`MSYS_NO_PATHCONV=1`, otherwise `/backbones` is rewritten into a Windows path.

## 13. Where the Dinomaly2 repo warns that behaviour differs from the paper

Commit `d03187a`. Quoted from `README.md` (line numbers of that commit):

1. **Line 15:** "Preview version. There might be some bugs, and some config is not exactly as in the
   paper." This is the only sentence that says the code differs from the paper, and it does not say
   *which* config differs. Every default of `dinomaly_2D.py` is therefore unverified against the
   paper [A] until #20 reproduces training and #22 scores it. (Not compared line by line with the
   paper in this task.)
2. **Line 20:** "**Preview Code released**" (05.2026): the release status behind item 1.
3. **Line 34:** "You can also try `requirements2.txt` which is simpler." Two environment recipes
   exist and differ in the CUDA tag and package versions (section 10); the repo does not say which
   one produced the reported results.
4. **Line 36:** "Our experiments are conducted on NVIDIA GeForce RTX 3090/4090/5090." Modal's T4
   (15 GB) is smaller and older; VRAM at 392/644/1022 px is measured in #17/#18.
5. **Lines 206-208 (Note A):** "We now set the learning rate of first layer of NB to a smaller value
   for training stablility." and "If you encounter training instability or Loss=NaN ... simply use a
   smaller eps (1e-8 by default) in the LinearAttention2 module". The code has `lr=2e-4` for
   `bottleneck[0]` against `2e-3` elsewhere (`dinomaly_2D.py`). The word "now" suggests this differs
   from earlier versions or the paper; the README does not say, so this is [A].

Also true at this commit [M] (checked with `grep` over README and code):

6. **No published weights.** The README has no checkpoint or weights link, the GitHub repo has no
   releases, and `dinomaly_2D.py` comments out both `torch.save` lines (`:208`, `:245`), so a run does
   not even save its own model (only `dinomaly_multiview.py` and `dinomaly_mvtec3d.py` do). Our
   adapter must save checkpoints itself (#20).
7. **No standalone inference script.** Inference exists only as `evaluation_batch` in `utils.py`,
   called inside the training loop every 5000 iterations (`dinomaly_2D.py:216`) with
   `max_ratio=0.01, resize_mask=256`. Per-image scores and anomaly maps for our contracts (#47/#48)
   need an adapter.

Found by reading the code, not stated in the README [M]; for the adapter (#17, #20):

8. `--cuda` defaults to **3** (`dinomaly_2D.py:280`): on a one-GPU container `cuda:3` does not exist.
9. `setup_seed(1)` is hard-coded (`:64`), not a parameter; our protocol logs a per-run seed.
10. `CUDA_LAUNCH_BLOCKING=1` is set in `__main__` (`:251`): slower; irrelevant if we do not run the script.
11. The README commands use `--image_size 448 --crop_size 392` for most datasets: `dataset.py` resizes
    to 448 and **center-crops** to 392, which drops the outer border (about 23% of the area). Defects
    near the edge of a Casting image would vanish. Our resolutions (392/644/1022) must be a plain
    resize without a crop (task #16).
12. The repo's own metrics (`utils.py`: `max_ratio=0.01`, masks resized to 256) are not our protocol;
    we use `project1.metrics` only (CLAUDE.md, hard rules).

## 14. Cost, build time and image size [M]

Price: T4 $0.000164/s (section 8). Only the GPU line is estimated.

| Item | Value |
|---|---|
| Image build (first time, Modal log "Built image ... in") | 30.7 s; the whole first `modal run` took 63 s wall |
| Python environment in the image (`du -sm /.uv/.venv`) | 7414 MiB (about 7.2 GiB; torch and the `nvidia-*-cu12` packages dominate) |
| Upstream code in the image | 7 MiB |
| Total image size | not shown by the Modal CLI; the environment above is the dominant part |
| Check job, in-container time | 12-18 s per run (e.g. 14.0 s = 0.0039 GPU-h = $0.0023) |
| Check job, wall-clock incl. cold start | 18-28 s per run (e.g. 22.1 s = 0.0061 GPU-h = $0.0036) |
| Peak VRAM of the one forward pass (batch 2, 392 px, train mode) | 612 MiB |
| Trainable parameters (small backbone, default head) | 37,337,344 |
| GPU containers started for this issue | 7 (the first returned a value my local side could not unpickle; the GPU function itself ran) |
| Upper bound of the total GPU cost for #15 | 7 x about 30 s = about 210 s = 0.058 GPU-h = **about $0.03** of the $1 cap |

A re-run costs about $0.003. Modal caches the image until `pyproject.toml`, `uv.lock` or the
submodule content changes.

## 15. Draft entry for plan section 14 (for the owner; the plan was not edited)

> | 2026-11-25 | **Xác minh phiên bản torch/CUDA của Dinomaly2 (mục 11.1, 4.2)** | Repo yêu cầu `torch 2.9.0+cu128`, `torchvision 0.24.0+cu128` (`requirements.txt`), Python 3.10. Đã chạy trên Modal (T4): image dựng từ `uv.lock` có đúng các phiên bản này, import repo và một lần forward đều chạy. Python 3.12 và numpy/opencv/timm mới hơn repo, chưa đo ảnh hưởng. Submodule ghim commit `d03187a`. README chỉ cảnh báo chung "some config is not exactly as in the paper"; chưa có trọng số công bố, chưa có script inference. |
