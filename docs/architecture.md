# Architecture

How a dev result is produced, stage by stage: what each stage reads and writes, and where Modal and
MLflow plug in. Cross-task files are the data contracts of `_docs/data-contracts.md`, read and
written only through `project1.core.contracts`. Nothing here opens a holdout image: every contract
reader refuses an id that `split.json` puts in the holdout.

## Code layout

| package | contents |
|---|---|
| `project1.core` | frozen config (`config`), dataset access and split (`data`, `split`), data contracts (`contracts/`), the one metric module (`metrics/`), bootstrap (`stats`), selection rule (`selection`), input checks (`validation`) |
| `project1.model` | `dinomaly2_adapter`: the thin adapter around the pinned upstream submodule (`third_party/Dinomaly2`, never edited) |
| `project1.pipeline` | `inference` (map post-processing and image scores), `score_cell` (metrics with CIs), `compare` (paired differences), `leaderboard`, `monitor` (deployment drift) |
| `project1.ops` | `tracking` (MLflow file store), `experiment_env` and `experiment` (run overrides, experiment files), `cost`, `git`, `run_checks` |
| `project1.analysis` | data studies and their report generators (data statistics, duplicates, mask loss, count discrepancies), plus the submodule pin check and volume hashing used by the jobs |
| `project1.legacy` | finished one-off smoke tests and checks (smoke 392 / high-res / 1022 retry, baseline report, MLflow check), kept only so their committed reports regenerate; live code must not import it |
| `project1.cli` | the `p1` command; each subcommand calls one of the functions above |
| `modal_jobs/` | `train.py`, `infer.py` (GPU jobs on Modal); `legacy/` holds the finished smoke and check jobs |

## Stages

| # | stage | runs on | reads | writes (contract) |
|---|---|---|---|---|
| 1 | split | CPU, once (#8) | `HSS-IAD/` file list, `configs/round0.yaml` (`split.*`) | `split.json` with its sha256 (owner #8) |
| 2 | train | **Modal GPU** (`modal_jobs/train.py`; `p1 train --exp configs/experiments/<x>.yaml` prints the recipe and the launch command) | dev-free train images, frozen config, `split.json`, `P1_*` overrides | Volume `project1-runs`: `checkpoints/<run-id>/model.pt` and `run_metadata.json` (**TrainMetadata**); job record `reports/.../results/<run-id>.json`; MLflow run on Volume `project1-mlflow` |
| 3 | infer | **Modal GPU, L4** (`modal_jobs/infer.py`) | checkpoint + TrainMetadata, dev images only | Volume `project1-runs`: `outputs/<run-id>/attempt-<n>/` with `maps.npy` + index (**maps**), `scores.json` (**ScoresFile**), `inference_metadata.json` (**InferenceMetadata**); job record `reports/infer_dev/results/<run-id>.launch-<k>.json`; MLflow run |
| 4 | mirror | local | Volume `project1-runs` (`modal volume get`) | `runs/` (gitignored) |
| 5 | evaluate | local CPU (`p1 evaluate score ...`) | maps, scores, TrainMetadata from `runs/`; dev masks from `HSS-IAD/` | `reports/score_cell/<run-id>/<aggregation>.{json,csv}` (**MetricTable**); MLflow run in `mlruns/runs` |
| 6 | compare | local CPU (`p1 compare --run-a A --run-b B`) | as stage 5, for two runs on the same dev images | `reports/compare/<A>__vs__<B>.{md,json}` |
| 7 | leaderboard | local CPU (`p1 leaderboard`) | metric tables, compare JSON, inference and training records | `reports/leaderboard.{md,json}` |
| 8 | demo | local CPU (`p1 demo ...`) | scores, maps, InferenceMetadata, dev images and masks | `demo_out/` (gitignored: contains dataset pixels) |
| 9 | monitor | deployment (not deployed) | dev good image scores (reference), deployed image scores | PSI per window (`project1.pipeline.monitor.score_drift`), see `docs/monitoring.md` |

```mermaid
flowchart LR
  D[HSS-IAD/] --> S[split.json]
  C[configs/round0.yaml + sha256] --> T
  S --> T[train<br/>Modal GPU]
  E[configs/experiments/*.yaml] -. P1_* .-> T
  T -->|model.pt + TrainMetadata| V[(Volume project1-runs)]
  V --> I[infer<br/>Modal L4]
  I -->|maps, ScoresFile, InferenceMetadata| V
  T & I -->|runs| M[(Volume project1-mlflow)]
  V -->|modal volume get| R[runs/]
  R --> EV[evaluate<br/>score_cell]
  D -->|dev masks| EV
  EV -->|MetricTable| ST[reports/score_cell]
  R --> CP[compare]
  CP --> RC[reports/compare]
  ST & RC --> LB[leaderboard]
  LB --> L[reports/leaderboard.md]
  EV --> ML[(mlruns/runs, local)]
```

## Modal

GPU work runs only on Modal (no usable local GPU). Each job checks the frozen config hash and the
split hash before any step, derives its timeout from its issue's cost cap, and refuses to start
past the cap. Checkpoints and outputs live on the Volume `project1-runs`; the repository holds only
the small job records. `p1` never launches a job: it prints the `modal run` command.

## MLflow

A file store (`MLFLOW_ALLOW_FILE_STORE=true`, `mlflow-skinny==3.18.0`): the jobs log to the Volume
`project1-mlflow`; local scoring logs to `mlruns/runs`. A local copy is browsed with
`p1 mlflow-ui` (or `docker compose up -d mlflow`), bound to 127.0.0.1 only. Public results are the
static files under `reports/`; no MLflow server is exposed (plan 11.1). Guide:
`docs/mlflow-guide.md`.

## Docker

`Dockerfile` builds a CPU image with the default dependency group of `uv.lock` (no torch); the
compose service `app` runs `p1` over the mounted `reports/`, `runs/` and `mlruns/`, and `mlflow`
serves the UI on 127.0.0.1:5000.
