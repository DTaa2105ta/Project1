# Runbook: one flow from start to end

Two flows. **Flow A** needs no GPU, no dataset and no Modal account: it rebuilds every committed
result table and runs the tests (about 2 minutes). **Flow B** is the full pipeline for one model,
from the raw images to the results table, MLflow and the pictures. Commands run from the repo root.
Windows: set `PYTHONUTF8=1` before any `modal` command; Git Bash also needs `MSYS_NO_PATHCONV=1`.

What each stage reads and writes: [architecture.md](architecture.md). Failures and spend:
[operations.md](operations.md). MLflow screenshots: [mlflow.md](mlflow.md).

## Flow A: check the committed results (CPU, 2 minutes)

```bash
uv sync                          # Python 3.12 from uv.lock (CPU only, no torch)
uv run pytest                    # unit, integration and regression tiers
uv run p1 leaderboard            # rebuild reports/leaderboard.{md,json} from committed files
git diff --exit-code reports/    # nothing changes: the tables are byte-identical
uv run p1 leaderboard --trace | head   # every shown number and the file and field it comes from
```

The regression tier (`tests/regression/`) does the same comparison automatically, so CI fails if a
committed table no longer matches the code.

## Flow B: one model end to end

Example: the 392 px baseline (`configs/experiments/r0_392_vits.yaml`, about 1.7 USD on an L4 for
training plus about 0.25 USD for inference, [M] from the committed records). Every other run uses
the same steps with its own experiment file.

### 0. One-time setup

```bash
uv sync && uv run pre-commit install
git submodule update --init --recursive          # third_party/Dinomaly2 at the pinned commit
uv run modal setup                               # browser login; token in ~/.modal.toml
uv run modal volume create hssiad-casting        # data (private)
uv run modal volume create project1-runs         # checkpoints and outputs
uv run modal volume create project1-mlflow       # MLflow file store
uv run modal volume put hssiad-casting HSS-IAD/Casting_class1 /Casting_class1   # also class2, class3
uv run modal volume put hssiad-casting split.json /split.json
```

### 1. Split (once, already done)

`split.json` is committed with its sha256 and must not change (every job checks it). To see how it
was built:

```bash
uv run python -m project1.core.split --data HSS-IAD --groups reports/duplicates/near_duplicate_groups.json --out /tmp/split.json
```

### 2. Train on Modal (GPU)

```bash
uv run p1 train --exp configs/experiments/r0_392_vits.yaml --dry-run   # recipe, checks, launch command
# copy the printed command, for example:
uv run modal run --detach modal_jobs/train.py --seed 9
```

The job checks the config hash, the split hash and the submodule pin, sets its timeout from its
cost cap, trains on `train/good` images only, saves `checkpoints/<run-id>/model.pt` and
`run_metadata.json` on the Volume, writes a job record under `reports/.../results/<run-id>.json`
and logs an MLflow `train` run. Note the printed `<run-id>`.

### 3. Infer on the dev images (Modal L4)

```bash
uv run p1 infer --run-id <run-id> --dry-run
uv run modal run modal_jobs/infer.py --run-id <run-id>      # one launch = one attempt
```

Writes `outputs/<run-id>/attempt-1/` (256 x 256 maps, `scores.json`, `inference_metadata.json`)
and an MLflow `inference` run. A second launch is a run-to-run check (attempt 2).

### 4. Mirror the outputs and the MLflow store

```bash
MSYS_NO_PATHCONV=1 uv run modal volume get project1-runs outputs/<run-id>/attempt-1 runs/outputs/<run-id>
mkdir -p mlruns && uv run modal volume get project1-mlflow runs mlruns    # first pull only; never --force (below)
uv run python -m project1.ops.tracking rebase mlruns/runs                 # fix artifact paths; idempotent
```

**Refresh warning [M]:** `modal volume get ... --force` replaces the local experiment folder and
deletes the local-only `metrics` runs (seen 2026-11-28; restored from the backup). To refresh,
zip `mlruns/` first, pull into a side folder (`modal volume get project1-mlflow runs mlruns/_vol`; gitignored),
copy into `mlruns/runs/<experiment id>/` only the run folders that are missing there, then rebase.

### 5. Evaluate: metrics with 95% bootstrap CIs (local CPU, needs `HSS-IAD/` for the dev masks)

```bash
uv run p1 evaluate score --run-id <run-id> --attempt 1 --aggregation top_1pct --aggregation top_0.1pct --aggregation max --workers 6
uv run p1 evaluate report reports/score_cell reports/score_cell/report.md
```

Writes `reports/score_cell/<run-id>/<aggregation>.{json,csv}` and one MLflow `metrics` run per
aggregation in `mlruns/runs` (local only: back up `mlruns/` before deleting it).

### 6. Compare two runs, paired on the same dev images

```bash
uv run p1 compare --run-a <run A> --run-b <run B> --workers 6   # reports/compare/<A>__vs__<B>.{md,json}
```

### 7. Results table

```bash
uv run p1 leaderboard          # reports/leaderboard.{md,json}; copy rows into the README by hand
```

### 8. Pictures (local CPU; output has dataset pixels, never committed)

```bash
uv run p1 dev-viz --run-id <run-id> --attempt 1                 # demo_out/dev_viz/<run-id>/: one panel per dev image
uv run p1 demo --run-id <run-id> --attempt 1                    # demo_out/: GIFs, contact sheet, index.html
uv run modal run modal_jobs/eval_k2b.py --arm A2m=k2ba2m518-20261127T190623Z-l40s-base:1 --panels   # K2 panels
```

### 9. MLflow UI and Docker

```bash
uv run p1 mlflow-ui --store mlruns/runs           # http://127.0.0.1:5000, experiment "project1"
# or, without uv:
docker build -t project1-app .
docker compose run --rm app p1 leaderboard && git diff --exit-code reports/
docker compose up -d mlflow                        # http://127.0.0.1:5000 ; docker compose down
```

Docker notes: the image is CPU only (no torch); the GPU image is built by Modal from the same
`uv.lock`. The `mlflow` service downloads `mlflow==3.18.0` with `uvx` when it starts, so it needs
network on the first start. On Linux, if your user id is not 1000, run the `app` service with
`--user "$(id -u):$(id -g)"` so it can write `reports/`.

## Kaizen 2 (K2) in one paragraph

K2 adds two stages to flow B: `modal_jobs/infer_groups.py` keeps the per-layer-group maps of a
checkpoint (attempt `n`), and `modal_jobs/eval_k2b.py` (CPU container) runs
`project1.kaizen2.phase_c`: the frozen post-processing (shallow group S1, no blur), the metrics and
paired CIs of each arm against A0, the selection rule, the CSV `reports/k2b/phase_c_metrics.csv`
and the panels. Its MLflow `metrics` runs are logged locally afterwards from the JSON. Full record:
`reports/k2b/phase_c.md`.
