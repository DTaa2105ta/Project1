# project1: HSS-IAD x Dinomaly2

Detection of very small surface defects on cast parts (HSS-IAD, Casting 1-3) with Dinomaly2 as baseline.
See `_docs/plan.md` for the plan and `_docs/tasks.md` for the backlog.

## Setup

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 is used; the virtual environment is named `project1`.

```bash
uv venv --prompt project1   # creates .venv, shown as (project1)
uv sync                      # installs the project and dev dependencies from uv.lock
```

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
supported values are documented in the `project1/config.py` docstring. The real frozen values are
filled in by task #4; `tests/fixtures/config_example.yaml` is a test-only example.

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
