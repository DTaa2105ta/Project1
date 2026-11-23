# project_1: HSS-IAD x Dinomaly2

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
