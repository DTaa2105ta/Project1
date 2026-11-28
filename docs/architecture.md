# Architecture

How a dev result is produced, stage by stage: what each stage reads and writes, and where Modal and
MLflow plug in. Files that cross a stage are the data contracts of `_docs/data-contracts.md`, read
and written only through `project1.core.contracts`. No stage opens a holdout image: every contract
reader refuses an id that `split.json` puts in the holdout.

## Code layout and layers

A package imports only its own layer or a lower one. `tests/unit/test_architecture.py` checks
this, and also that `torch` stays in `model`, `mlflow` in `ops.tracking` and `modal` in
`modal_jobs/`.

| layer | package | what it holds | one line for an interview |
|---|---|---|---|
| 0 | `project1.core` | frozen config (`config`), dataset and split (`data`, `split`), data contracts (`contracts/`), the one metric module (`metrics/`), bootstrap CIs (`stats`), image score from a map (`aggregation`), input checks (`validation`) | "what is measured and how", pure numpy, tested on CPU |
| 1 | `project1.ops` | MLflow wrapper (`tracking`), Modal prices and caps (`cost`), experiment files and `P1_*` overrides (`experiment`, `experiment_env`), git state, submodule pin check, run checks | "running experiments safely and traceably" |
| 2 | `project1.model` | `dinomaly2_adapter`: thin wrapper around the pinned upstream submodule (`third_party/Dinomaly2`, never edited); the only torch code | "the model, and nothing else" |
| 3 | `project1.pipeline` | `inference` (CPU side: checks, score rows, attempt files), `score_cell` (metrics + 95% CIs for one run and aggregation), `compare` (paired differences), `leaderboard` | "the stages from saved maps to the results table" |
| 4 | `project1.viz` | `demo` (README GIFs, HTML page), `dev_viz` (one panel per dev image with the pixel-FPR outlines) | "pictures from saved results; no model needed" |
| 4 | `project1.kaizen2` | kaizen round 2 (file prefix `k2b`): `defect_geometry`, `sweep` (map post-processing on CPU), `phase_b`, `phase_c` (arms vs A0, selection rule) | "the research code of one improvement round" |
| 4 | `project1.analysis` | one-off data studies and their reports (image statistics, duplicates, file-count gaps, mask loss); imported by nobody | "the data audit before training" |
| 5 | `project1.cli`, `modal_jobs/` | `p1` command; Modal jobs `train.py`, `infer.py`, `infer_groups.py` (K2 group maps), `eval_k2b.py` (K2 evaluation on a CPU container) | entry points; nothing imports them |

## Stages

| # | stage | runs on | reads | writes |
|---|---|---|---|---|
| 1 | split | CPU, once | `HSS-IAD/` file list, `configs/round0.yaml` (`split.*`), near-duplicate groups | `split.json` with its sha256 |
| 2 | train | **Modal GPU** (`modal_jobs/train.py`; `p1 train --exp configs/experiments/<x>.yaml` prints the recipe and the launch command) | train/good images, frozen config, `split.json`, `P1_*` overrides | Volume `project1-runs`: `checkpoints/<run-id>/model.pt` + `run_metadata.json` (**TrainMetadata**); job record `reports/.../results/<run-id>.json`; MLflow `train` run |
| 3 | infer | **Modal GPU, L4** (`modal_jobs/infer.py`; K2: `infer_groups.py`) | checkpoint + TrainMetadata, dev images only | Volume: `outputs/<run-id>/attempt-<n>/` with `maps.npy` + index (**maps**), `scores.json` (**ScoresFile**), `inference_metadata.json` (**InferenceMetadata**); job record; MLflow `inference` run |
| 4 | mirror | local | Volumes (`modal volume get`) | `runs/`, `mlruns/` (gitignored) |
| 5 | evaluate | local CPU (`p1 evaluate score ...`; K2: `eval_k2b.py`) | maps, scores, TrainMetadata; dev masks | `reports/score_cell/<run-id>/<aggregation>.{json,csv}` (**MetricTable**); K2: `reports/k2b/phase_c_metrics.csv`; MLflow `metrics` runs |
| 6 | compare | local CPU (`p1 compare --run-a A --run-b B`) | as stage 5, two runs on the same dev images | `reports/compare/<A>__vs__<B>.{md,json}` |
| 7 | leaderboard | local CPU (`p1 leaderboard`) | metric tables, compare JSON, K2 CSV, inference and training records | `reports/leaderboard.{md,json}` |
| 8 | pictures | local CPU (`p1 dev-viz ...`, `p1 demo ...`) | scores, maps, dev images and masks | `demo_out/` (gitignored: dataset pixels) |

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
  K2[reports/k2b/phase_c_metrics.csv] --> LB
  LB --> L[reports/leaderboard.md]
  EV --> ML[(mlruns/runs, local)]
  R --> VZ[dev-viz / demo<br/>demo_out/]
```

## Modal

GPU work runs only on Modal (no usable local GPU). Each job checks the frozen config hash and the
split hash before any step, derives its timeout from its cost cap, and refuses to start past the
cap. Checkpoints and outputs live on the Volume `project1-runs`; the repository holds only the
small job records. `p1` never launches a job: it prints the `modal run` command.

## MLflow

A file store (`MLFLOW_ALLOW_FILE_STORE=true`, `mlflow-skinny==3.18.0`): the jobs log to the Volume
`project1-mlflow`; local scoring logs to `mlruns/runs`. A local copy is browsed with
`p1 mlflow-ui` (or `docker compose up -d mlflow`), bound to 127.0.0.1 only. Why MLflow, and what
to show from it: [mlflow.md](mlflow.md). Setup and failures: [operations.md](operations.md).

## Docker

`Dockerfile` builds a CPU image with the default dependency group of `uv.lock` (no torch); the
compose service `app` runs `p1` over the mounted `reports/`, `runs/` and `mlruns/`, and `mlflow`
serves the UI on 127.0.0.1:5000. Commands: [runbook.md](runbook.md), step 9.
