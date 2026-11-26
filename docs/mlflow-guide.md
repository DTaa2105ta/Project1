# MLflow guide

Every run of the project (training, inference, metrics, calibration) is logged to an MLflow **file
store** on the Modal Volume `project1-mlflow`, through `project1.tracking.track_run` (task #19).
The store is plain files: no server, no database. You copy it to your machine and open it with
`mlflow ui`. Choice and reasons: plan section 14 (row of 2026-11-25).

Commands below run from the repo root. On Windows set `PYTHONUTF8=1` for Modal commands.

## 1. One-time setup

1. Create the Volume once. A job never creates it (a job that finds no Volume stops):

   ```bash
   uv run modal volume create project1-mlflow
   ```

2. The first launch of `modal_jobs/legacy/mlflow_check.py` creates the experiment `project1` in both store
   directories (`/mlflow/runs` for real runs, `/mlflow/check` for the proof run). It is idempotent.
   **No job that logs runs may start before that first launch**: `track_run` raises
   `ExperimentMissingError` when the experiment does not exist, and never creates it.

   ```bash
   uv run modal run modal_jobs/legacy/mlflow_check.py
   ```

   The job is CPU only and capped at a total of 0.50 USD over all launches
   (`project1.mlflow_check.JOB_CAP_USD`); it refuses to launch past the cap.

## 2. Pull the store to your machine

The local folder `mlruns` must exist before the pull (Modal's CLI fails on Windows when the
destination does not exist [M]). The Volume folder `check` lands in `mlruns/check`, `runs` in
`mlruns/runs`:

```bash
mkdir -p mlruns
uv run modal volume get project1-mlflow check mlruns
uv run modal volume get project1-mlflow runs mlruns
```

PowerShell: `New-Item -ItemType Directory -Force mlruns`, then the same `modal volume get` lines.
To refresh a copy that already exists, add `--force` (`uv run modal volume get --force ...`) and
rebase again. `mlruns/` is ignored by git; never commit it.

## 3. Rebase the local copy

The file store writes absolute artifact paths (`/mlflow/check/...` on the Volume). In a copy they
point nowhere, so the UI cannot open the config artifact. Rewrite them once after every pull:

```bash
uv run python -m project1.tracking rebase mlruns/check
```

It only edits the local copy and is idempotent (a second call changes 0 files).

## 4. Open the UI

The UI runs the full `mlflow` package through `uvx`, at the same version as the pinned
`mlflow-skinny` in `pyproject.toml` (a test keeps them equal). It is bound to `127.0.0.1`: never
expose it beyond your own machine, and never run an MLflow server on a public address.

bash:

```bash
MLFLOW_ALLOW_FILE_STORE=true uvx --from mlflow==3.18.0 mlflow ui --backend-store-uri mlruns/check --host 127.0.0.1 --port 5000
```

PowerShell:

```powershell
$env:MLFLOW_ALLOW_FILE_STORE = "true"
uvx --from mlflow==3.18.0 mlflow ui --backend-store-uri mlruns/check --host 127.0.0.1 --port 5000
```

Open <http://127.0.0.1:5000>, experiment `project1`. For real runs use `mlruns/runs` instead of
`mlruns/check`. `MLFLOW_ALLOW_FILE_STORE=true` is needed because the file backend is in maintenance
mode upstream; that is also why the version is pinned.

To read the proof run without the UI: `uv run python -m project1.mlflow_check mlruns/check <run-id>`
(prints the tags, params, metrics with their bounds and the config artifact).

## 5. Which run is which

The MLflow run **name** and the tag `run_id` are the project's run-id: the id of the training run
that produced a checkpoint. Later steps on that checkpoint log their own MLflow run with the same
run-id, told apart by the tag `run_kind`:

| `run_kind` | Written by |
|---|---|
| `train` | training jobs: #20, #23, #26 and later retrains |
| `inference` | inference job: #21 |
| `metrics` | metrics job: #22 |
| `calibration` | calibration jobs: #45, #46 |
| `check` | the proof run of this guide (#19) |

A run is identified by its **slot** `(run_id, run_kind, aggregation)`. The tag `aggregation` is an
entry of the config's `aggregations` for per-aggregation runs (#22 scores every aggregation of one
run-id) and `none` otherwise.

Re-running a slot never overwrites: the new run gets the tag `attempt` = (number of runs of the slot)
plus one, and the earlier runs stay as they are. A run counts as **complete** only if its status is
`FINISHED` and its tag `complete` is `true`; a run that failed has `complete = false` and the reason
in the tag `failure_reason`. The run to read for a slot is the complete one with the highest
`attempt` (`project1.tracking.find_run` does exactly this).

Filter strings for the UI search box:

```text
tags.run_id = "<run-id>"
tags.run_id = "<run-id>" and tags.run_kind = "metrics" and tags.aggregation = "top_1pct"
tags.run_id = "<run-id>" and tags.complete = "true" and attributes.status = "FINISHED"
```

Add the columns `run_kind`, `aggregation`, `attempt` and `complete` (Columns menu) to see them in the
table. Metric keys are `<scope>/<name>`: `pooled/I-AUROC`; `@` is written `_at_`
(`pooled/AU-PRO_at_0.05`); a confidence interval is the two extra metrics with the suffixes
`_ci_lower` and `_ci_upper`.

## 6. Find the run-id of a checkpoint

The run-id is in the checkpoint's path on the checkpoint Volume and in its `run_metadata.json`
(tasks #20 and #47). Take it from there, then filter the UI on `tags.run_id = "<run-id>"` as above.
A retrain always gets a new run-id.
