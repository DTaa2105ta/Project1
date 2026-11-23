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

## Count HSS-IAD Casting images

The script counts image files (without opening them) in `train/`, `test/good/`,
and `test/defective/` for each Casting class:

```bash
uv run python -m project1.count_hssiad_images
```

To use a dataset directory elsewhere, pass its path:

```bash
uv run python -m project1.count_hssiad_images path/to/HSS-IAD
```
