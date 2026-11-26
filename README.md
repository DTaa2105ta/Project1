# project1: HSS-IAD x Dinomaly2

**Purpose.** Measure how well an unsupervised anomaly detector, Dinomaly2, finds and localizes very
small surface defects on cast parts (HSS-IAD, subsets Casting 1-3). It is trained on good images
only. The measurement follows a frozen protocol with 95% bootstrap confidence intervals. This is a
personal, non-commercial project, with no DENSO data or process assumptions. Plan: `_docs/plan.md`;
backlog: `_docs/tasks.md`; model card: [docs/model-card.md](docs/model-card.md).

GIF: pending

## Quickstart (no GPU, no dataset)

```bash
git clone <this repository> project1 && cd project1
uv sync                      # Python 3.12 environment from uv.lock (CPU only)
uv run pytest                # all tests run on synthetic data
uv run python -m project1.score_cell report reports/score_cell reports/score_cell/report.md
git diff --exit-code reports/score_cell/report.md   # the regenerated report is byte-identical
```

The last two commands rebuild the results report from the committed metric tables
(`reports/score_cell/<run-id>/<aggregation>.{json,csv}`) and print the gate line.

## With the dataset and the checkpoint

The checkpoint is not published. This path needs the HSS-IAD images in `HSS-IAD/` (see
Attribution) and access to the project's Modal Volume `project1-runs`. No GPU is used here.

```bash
git submodule update --init --recursive
# Local mirror of the dev inference outputs (Git Bash: MSYS_NO_PATHCONV=1 is needed for modal volume get)
MSYS_NO_PATHCONV=1 uv run modal volume get project1-runs outputs/<run-id>/attempt-1 runs/outputs/<run-id>
# Dev metrics with CIs. 19 workers ran out of memory on Windows; this completed:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m project1.score_cell score --run-id <run-id> \
    --attempt 1 --aggregation top_1pct --aggregation top_0.1pct --aggregation max --workers 6
uv run python -m project1.score_cell report reports/score_cell reports/score_cell/report.md
```

Training and inference themselves run on Modal (see the task sections below and
`reports/baseline_392/report.md`, section 10).

### Demo (offline HTML and GIFs, dev images only)

```bash
D=reports/score_cell/baseline392-20261125T200809Z-l4-small
PYTHONUTF8=1 uv run python -m project1.demo --run-id baseline392-20261125T200809Z-l4-small \
    --metrics-csv $D/top_1pct.csv --metrics-csv $D/top_0.1pct.csv --metrics-csv $D/max.csv \
    --hit 14_28_33_913-1_1_1 --hit 15_33_59_940-3_1_1 --hit 14_32_14_792-1_1_3 \
    --miss 14_35_30_213-1_2_1 --good 10_02_14_060-3_2_1
```

The output goes to `demo_out/`, which is ignored by git because it contains dataset images. The
examples are hand-picked to show localization; they are not detections and not a measure of
performance.

## Results [M]

Run `baseline392-20261125T200809Z-l4-small`: 392 px, DINOv2 ViT-S/14 with registers, one
multi-class model, **one training seed**. The **dev split** has 95 images (41 good, 54 defective),
pooled over the three classes. Cells are `estimate [95% CI]` (2000 bootstrap replicates). FNR is
at an image-level FPR target of 5%; the achieved FPR is 0.0488 for every aggregation.

| metric (pooled, dev) | top_1pct (first in config) | top_0.1pct | max |
|---|---|---|---|
| I-AUROC | 0.6631 [0.5515, 0.7846] | 0.6626 [0.5488, 0.7782] | 0.6685 [0.5560, 0.7809] |
| AU-PRO@0.05 | 0.1347 [0.0806, 0.2081] | 0.1347 [0.0806, 0.2081] | 0.1347 [0.0806, 0.2081] |
| AU-PRO@0.30 | 0.5175 [0.4416, 0.5981] | 0.5175 [0.4416, 0.5981] | 0.5175 [0.4416, 0.5981] |
| FNR@FPR@0.05 | 1.0000 [0.7222, 1.0000] | 1.0000 [0.6477, 1.0000] | 1.0000 [0.6296, 1.0000] |

The gate of plan section 14 (2026-11-26) is PASS. That is only a minimum check (better than
chance); it does not mean the model is usable. At FPR 5%, no defective dev image is flagged under
any aggregation. Details, per-class tables and secondary metrics: `reports/score_cell/report.md`.
Inference on an L4 GPU took a median of 19.5 ms per image (batch 1, warm) with 0.193 GiB peak VRAM
(definitions in the model card).

### Short error analysis

- [M] `scores.json`, first aggregation (`top_1pct`): **3 of the 41 good dev images score above the
  highest-scored defective image.** All 3 are Casting_class3. This is why FNR at FPR 5% is 1.0:
  the threshold that lets at most 2 good images through sits above every defective score.
- [M] For 2 of those 3 images, the highest map cell lies within 10 cells of the 256 x 256 map
  border.
- [M] Dev ground-truth regions by size (256-grid masks, units of one 392 px patch, about 9.14 px):
  611 smaller than 1 patch, 10 of 1-2 patches, 2 of 2-4 patches, 0 larger (623 in total).
- [H] Possible causes, not tested: responses at image borders and on part edges or bores that look
  unusual but are normal; defects much smaller than one patch, so the anomaly signal is diluted
  before the image score is taken; few class 3 training images (341) for a part with varied
  structure.

## Attribution and license

- Dataset: HSS-IAD (Wang et al., ICME 2025, arXiv:2504.12689,
  <https://github.com/Qiqigeww/HSS-IAD-Dataset>), used non-commercially with attribution. No
  dataset image is in this repository.
- Method: Dinomaly2 (Guo et al., arXiv:2510.17611, <https://github.com/guojiajeremy/Dinomaly2>);
  encoder: DINOv2 with registers (Meta, Apache-2.0).
- This repository's code: Apache License 2.0 ([LICENSE](LICENSE)); third-party notices:
  [NOTICE](NOTICE).

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is used; the virtual environment is named `project1`.

```bash
uv venv --prompt project1   # creates .venv, shown as (project1)
uv sync                      # installs the project and dev dependencies from uv.lock
```

Dinomaly2 is a git submodule (`third_party/Dinomaly2`), so clone with `--recurse-submodules` or run
`git submodule update --init` after cloning. The deep-learning dependencies are in the separate `dl` group,
which `uv sync` and CI do not install; the Modal image does (see below).

## Run the tests

```bash
uv run pytest
```

## Code quality

```bash
uv run ruff check .
uv run ruff format --check .   # drop --check to reformat
uv run pre-commit install      # once per clone; runs ruff lint + format on each commit
uv run pre-commit run --all-files
```

CI (`.github/workflows/ci.yml`) runs `uv sync --locked`, ruff lint, ruff format check and pytest
on every push to `main` and every pull request. It is CPU-only and needs no dataset.

## Frozen configuration

All frozen protocol parameters are read from one YAML file through `project1.config`:

```python
from project1.config import config_hash, load_config

cfg = load_config("path/to/config.yaml")  # validated pydantic object
print(config_hash(cfg))  # sha256 of the validated, normalized config
```

The hash is over the validated configuration (sorted keys, schema defaults filled in), not the
file bytes, so comments, key order and line endings do not change it. The normalization rule and
supported values are documented in the `project1/config.py` docstring. The real frozen values are in `configs/round0.yaml` (task #4);
`tests/fixtures/config_example.yaml` is a test-only example.

## Casting data statistics (task #5)

CPU-only image statistics for `HSS-IAD/Casting_class1..3`. Replaces plan 4.3 (v1 script).

```bash
uv run python -m project1.casting_stats --data HSS-IAD --out reports/casting_stats
```

Rewrites `reports/casting_stats/summary.json` (byte-identical across runs) and `report.md`
(definitions, plan 4.3 comparison, unchecked claims, data issues). Both hold aggregates only and
are committed; the dataset is not.

## Count discrepancies (task #7)

Report on the 12,075 vs 8,580 image count and the class3 foreground gap (95 vs 341):
[reports/discrepancies/report.md](reports/discrepancies/report.md). Reproduce with
`uv run python -m project1.count_discrepancies --data HSS-IAD --out reports/discrepancies`.

## Dev/holdout split (task #8)

`split.json` (committed, frozen) splits the 160 official test images of `Casting_class1..3` into
60% dev / 40% holdout, stratified by class x (good/defective). Ratio and seed (`split.seed`, 42)
come from `configs/round0.yaml`; near-duplicate groups from `reports/duplicates/` (task #6) are kept
on one side. Only file names and labels are used; no image is read.

```bash
uv run python -m project1.split --data HSS-IAD --config configs/round0.yaml \
    --groups reports/duplicates/near_duplicate_groups.json --out split.json
```

- Image id: path relative to the dataset root, forward slashes (`Casting_class1/test/good/x.jpg`).
  Sets `dev` / `holdout`; labels `good` / `defective`. Train images are not in the file.
- Per-stratum rounding: `n_dev = floor(n * 0.6 + 0.5)`. Result: dev 54 defective / 41 good,
  holdout 37 defective / 28 good (plan 7.2 says about 55/41 and 36/27: the plan's figures are
  approximate; per-stratum rounding of 19, 49, 23 defective gives 11 + 29 + 14 = 54).
- **sha256**: hash of the canonical JSON (`sort_keys`, compact separators, ASCII) of the document
  without its `sha256` key, stored in the `sha256` key of the file itself. The file is written with
  sorted keys and LF endings, so it is identical on Windows and Linux. `split.json` also records
  the seed and the sha256 of the config (`config_sha256`).
- The script refuses to overwrite a `split.json` that would change: the split is never regenerated
  after results exist (plan 7.2). Without a group list it fails unless `--no-group-list` is given
  (recorded in the file).
- Group rule: a group with >= 2 test images goes wholly to one side (smaller overshoot of the stratum
  targets); deviations are listed in `deviations`. The #6 groups contain no test images, so none
  applies to the committed file.

## Data loading (task #16)

`project1.data.CastingDataset(root, split_file, subset, resolution)` (`subset` = `train`, `dev` or
`holdout`; `resolution` = any positive multiple of 14, passed in from the config) returns a dict
`image` (float32 `(3,R,R)` in [0,1], RGB), `mask` (uint8 `(1,R,R)` of {0,1}), `label` (0 good /
1 defective), `id` (path relative to the dataset root) and `class_name`. No augmentation and no
normalization: those belong to the training adapter (#17, #20).

- `train` = all `train/good` images of the three classes (2023, no split entry needed); `dev` /
  `holdout` = the test images `split.json` assigns to that set. Order is sorted by id.
- Image: Pillow bicubic. Mask: binarised (> 127), bilinear on floats (area-weighted when
  reducing), re-binarised at >= 0.5 (the same rule as task #5), so it stays binary. A defective
  image whose mask is empty after the resize is kept and listed in `dataset.empty_mask_ids`
  plus one warning line. At 392 and 1022 px none of the 54 dev defective masks is empty [M].
- Errors name the image id: id in `split.json` without a file, defective image without a mask,
  mask size different from the image, id whose folder disagrees with its label. Test files that
  are not in `split.json` are ignored with one warning line. `split.json`'s sha256 is verified on
  every load.
- Holdout: `subset="holdout"` raises `HoldoutAccessError` unless `allow_holdout=True` (only task
  #37). Every allowed open appends a JSON line (count, UTC timestamp, image count, split hash) to
  `holdout_access.jsonl` (override with `holdout_log=`) before any holdout file is touched.
- Torch is only in the `dl` group, so CPU CI never installs it: everything except the tensor
  conversion is torch-free (`dataset.get_arrays(i)` returns numpy) and is tested in CI. The
  DataLoader test is marked `dl`; run it with `uv run --group dl pytest -m dl` (or, without installing the group, `uv run --with torch pytest -m dl`).

## Dinomaly2 on Modal (task #15)

Upstream `guojiajeremy/Dinomaly2` is a git submodule at `third_party/Dinomaly2`, pinned to commit
`d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17`; the upstream code is never edited. The Modal image is
built from `uv.lock` (group `dl`: torch 2.9.0+cu128, torchvision 0.24.0+cu128, as upstream pins).
The check job imports the model on a T4, downloads the DINOv2-with-registers weights to a Volume and
fails with a clear message if the submodule is missing, unpinned or edited:

```bash
uv run modal run modal_jobs/legacy/dinomaly2_check.py     # Windows: set PYTHONUTF8=1 first
```

Steps, measured results, the list of places where the repo warns that it differs from the paper, and
cost: [docs/modal-guide.md](docs/modal-guide.md), Part 2.

## Smoke test at 392 px (task #17)

A few hundred training steps and a 12-image dev inference pass on Modal, to measure VRAM, speed and
cost for round 0 (the backbone and the 392 px GPU are owner decisions D1-D3, recorded in the report
and in plan sections 12 and 14). It is not a baseline: no checkpoint is saved, no metric is
computed, the holdout is not opened.

```bash
uv run modal run modal_jobs/legacy/smoke_392.py --gpu L4 --backbone dinov2reg_vit_small_14   # Windows: PYTHONUTF8=1
uv run python -m project1.smoke_test reports/smoke_392/results                       # table of all runs
uv run python -m project1.smoke_report reports/smoke_392/results reports/smoke_392/report.md   # the whole report
```

The job refuses to start if the submodule is unpinned, `configs/round0.yaml` no longer matches its
hash, or the issue's $3 cap would be exceeded (the Modal timeout is derived from the cap). Each run
writes `reports/smoke_392/results/<run-id>.json` (also when the remote call fails or times out, with
the project git commit and a dirty flag). `reports/smoke_392/report.md` is **generated** from those
files by the `smoke_report` command above (every number and data-dependent sentence; do not edit it
by hand; a test fails if it is stale); it holds the findings, the owner decisions, the projected
costs and the list of differences from the Dinomaly2 README/paper.
The adapter around the upstream code is `src/project1/dinomaly2_adapter.py`.

## Smoke tests at 644 px and 1022 px (task #18)

The same smoke test as #17 (300 steps, batch 16, the small backbone, seed 9, 12 dev images), as four
fixed jobs, one at a time and in this order: (644 px, L4), (1022 px, L4), (644 px, L40S),
(1022 px, L40S). A job that runs out of memory or times out is a recorded result, not a reason to
change the setup. No checkpoint is saved, no metric is computed, the holdout is not opened.

```bash
uv run python -m project1.smoke_highres_report --estimate   # [H] cost estimate (posted on #18 before the first job)
uv run modal run modal_jobs/legacy/smoke_highres.py --gpu <L4|L40S> --resolution <644|1022> --seed 9   # Windows: PYTHONUTF8=1
uv run python -m project1.smoke_highres_report reports/smoke_highres/results reports/smoke_highres/report.md   # the whole report
```

The job refuses to start (`project1.smoke_highres.launch_check`) unless it is one of the four jobs, all
earlier jobs have a result, it is not done (one rerun is allowed only after an `error`, never for
`oom` or `timeout`), the seed is 9, and the issue's $4 cap would not be exceeded. Each job's Modal
timeout is floor($1 / price per second). Each run writes `reports/smoke_highres/results/<run-id>.json`
(failed runs included); `reports/smoke_highres/report.md` is **generated** from those files (do not
edit it by hand; a test fails if it is stale) and holds the table, the checks per run, the GPU and cost
comparison, a draft plan section 14 entry if 1022 px does not run on the L40S, and the differences
from the Dinomaly2 README/paper.

## Dev metrics with bootstrap CIs, one cell (task #22)

CPU only. Reads the #21 outputs of one run-id from the local mirror `runs/` (made with
`modal volume get project1-runs ...`) through the `project1.contracts` readers, the native dev masks
from `HSS-IAD/`, and writes `reports/score_cell/<run-id>/<aggregation>.{json,csv}` (the metric table,
`_docs/data-contracts.md` section 9). Each table is also logged to the local MLflow store
`mlruns/runs` (run_kind `metrics`). `report` regenerates `reports/score_cell/report.md` with the
gate of plan section 14 (2026-11-26) that #23 reads; do not edit it by hand.

Repeat `--aggregation` to score several cells in one run: the pixel metrics (AU-PRO, P-AP, recall by
size) are bootstrapped once and shared, and the bootstrap jobs run in `--workers` processes (default:
CPU count - 1; the values do not depend on it). Point estimates, the seconds per evaluation and an
ETA are printed before the first bootstrap; `--eta-only` stops there and writes nothing.

```bash
uv run python -m project1.score_cell score --run-id <run-id> --attempt <n> --aggregation top_1pct --aggregation top_0.1pct --aggregation max --eta-only
uv run python -m project1.score_cell score --run-id <run-id> --attempt <n> --aggregation top_1pct --aggregation top_0.1pct --aggregation max
uv run python -m project1.score_cell report reports/score_cell reports/score_cell/report.md
```

## Offline demo (HTML and GIFs)

Needs the local dataset in `HSS-IAD/` and the pulled run (`uv run modal volume get project1-runs / runs`).
No GPU. Dev images only; holdout ids are refused.

```bash
uv run python -m project1.demo --run-id <run-id> --attempt 1
uv run python -m project1.demo --run-id <run-id> --hit <part-of-image-id> --miss <part> --good <part>
```

Output in `demo_out/` (ignored by git, contains dataset images): `index.html` (opens offline),
`hero.gif`, `hit_*.gif`, `miss_*.gif`, `good_*.gif`, `cv_still_*.png`, `contact_sheet.png`.
Add result tables with `--metrics-csv <file>`. The examples are selected, not a performance measure.
