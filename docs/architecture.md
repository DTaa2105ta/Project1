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
| `project1.ops` | `tracking` (MLflow file store), `experiment_env` and `experiment` (run overrides, experiment files), `cost` (prices, caps, file hash), `git`, `submodule` (Dinomaly2 pin check), `run_checks` |
| `project1.analysis` | data studies and their report generators (data statistics, duplicates, mask loss, count discrepancies); live code (core, model, pipeline, ops, `cli`, `demo`, `dev_viz`, the two jobs) must not import it (`tests/unit/test_legacy_boundary.py`) |
| `project1.cli` | the `p1` command; each subcommand calls one of the functions above |
| `modal_jobs/` | `train.py`, `infer.py` (GPU jobs on Modal). The finished smoke and check jobs and their report generators were removed; they are kept at tag `archive/pre-cleanup-2026-11-27`, their reports under `reports/archive/` |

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
| 8b | dev-viz | local CPU (`p1 dev-viz ...`) | as stage 8, every dev image; frozen pixel-FPR thresholds from the dev good maps (in-sample) | `demo_out/dev_viz/<run-id>/` per-image folders, `manifest.json`, `summary.csv`, `index.html` (gitignored) |
| 9 | monitor | deployment (not deployed) | dev good image scores (reference), deployed image scores | PSI per window (`project1.pipeline.monitor.score_drift`), see [Monitoring](#monitoring) |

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
static files under `reports/`; no MLflow server is exposed (plan 11.1). Setup, commands and known
failures: [operations.md](operations.md).

## Docker

`Dockerfile` builds a CPU image with the default dependency group of `uv.lock` (no torch); the
compose service `app` runs `p1` over the mounted `reports/`, `runs/` and `mlruns/`, and `mlflow`
serves the UI on 127.0.0.1:5000.

## Monitoring

Deployment watch list.

Nothing is deployed: this is the watch list a deployment of the chosen configuration would need.
It uses no holdout image and sets no quantitative target for the model (plan section 9.1: targets
come only after calibration). Thresholds below marked [A] are common rules of thumb, not measured.

| signal | how | reference | why |
|---|---|---|---|
| **Image-score drift** | PSI of the deployed image scores of a window (e.g. one shift) against the **dev good** image scores of the deployed run-id and aggregation: `project1.pipeline.monitor.score_drift(ref, new)` (10 bins at the deciles of the reference, ties to the lower bin, proportions clipped at 1e-4) | dev good scores from `scores.json` of the deployed run (41 images) | a shift in lighting, camera, part type or process moves the score distribution before any label is known. [A] PSI < 0.1 stable, 0.1-0.25 watch, > 0.25 investigate. With 41 reference images the deciles are coarse; a larger reference set of good production images should replace it once available. |
| **Review rate** | share of images whose score falls in the REVIEW band `[t_review, t_ng)`, and share in NG, per window | the rates on dev good images at the calibrated thresholds (#45) | the three-state decision only works if REVIEW stays within `review_rate_cap` (plan section 14). **Not computable yet**: no threshold pair has been calibrated (#27, #45). |
| **Latency** | median and p90 per image of the scoring call (same definition as the model card: batch 1, warm, post-processing included, file reading excluded), per window | the L4 dev measurement of the deployed run (model card; `reports/leaderboard.md`) | a slower path (other GPU, CPU fallback, cold start) changes throughput; latency on other hardware is not comparable with the L4 number. |

Also worth logging per window, without a target: number of images, share of images rejected by
input checks (size, channels), endpoint errors and cold starts. Uploaded images are never stored
or logged (plan 11.2); only scores and counts are.

Why PSI and not a mean shift: the image score of this model is a max/top-k statistic with a long
upper tail; PSI compares the whole binned distribution and is symmetric in the two directions of
shift. It does not say whether detection quality changed; only labelled samples can.
