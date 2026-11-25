# project1: HSS-IAD x Dinomaly2

Detection of very small surface defects on cast parts (HSS-IAD, Casting 1-3) with Dinomaly2 as baseline.
See `_docs/plan.md` for the plan and `_docs/tasks.md` for the backlog.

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

## Dinomaly2 on Modal (task #15)

Upstream `guojiajeremy/Dinomaly2` is a git submodule at `third_party/Dinomaly2`, pinned to commit
`d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17`; the upstream code is never edited. The Modal image is
built from `uv.lock` (group `dl`: torch 2.9.0+cu128, torchvision 0.24.0+cu128, as upstream pins).
The check job imports the model on a T4, downloads the DINOv2-with-registers weights to a Volume and
fails with a clear message if the submodule is missing, unpinned or edited:

```bash
uv run modal run modal_jobs/dinomaly2_check.py     # Windows: set PYTHONUTF8=1 first
```

Steps, measured results, the list of places where the repo warns that it differs from the paper, and
cost: [docs/modal-guide.md](docs/modal-guide.md), Part 2.
