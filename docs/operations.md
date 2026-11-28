# Operations: Modal, MLflow, commands, failures, spend

Commands run from the repo root through `uv run` (pinned clients). Windows: set `PYTHONUTF8=1`
before any `modal` command; in Git Bash also `MSYS_NO_PATHCONV=1` for Volume paths. GPU work runs
only on Modal; `p1` never launches a job (it prints the `modal run` command). Labels: [M] our
measurement, [P] upstream statement, [A] assumption.

## 1. One-time setup

```bash
uv sync                                    # CPU environment from uv.lock (no torch)
git submodule update --init --recursive    # third_party/Dinomaly2, pinned to d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17
uv run modal setup                         # browser login; token in ~/.modal.toml, never in the repo
uv run modal token info && uv run modal profile current

# Data Volume (private; dataset never committed). Check `ls` shows no nested Casting_class1/Casting_class1.
uv run modal volume create hssiad-casting
uv run modal volume put hssiad-casting HSS-IAD/Casting_class1 /Casting_class1   # same for class2, class3
uv run modal volume put hssiad-casting split.json /split.json
uv run modal volume ls hssiad-casting /     # expect Casting_class1..3 and split.json

# Run and tracking Volumes
uv run modal volume create project1-runs    # checkpoints/<run-id>/, outputs/<run-id>/attempt-<n>/
uv run modal volume create project1-mlflow  # MLflow file store: /mlflow/runs
```

- Jobs mount the data at `/data`, the weights Volume `project1-backbones` at `/weights` (created on
  first use; DINOv2-reg weights are downloaded by upstream `vit_encoder.load`, which does no
  checksum check [M]).
- The Modal image installs the `dl` group of `pyproject.toml` (`torch 2.9.0+cu128`, as upstream
  `requirements.txt` [P]); `uv sync` and CI never do.
- MLflow: the experiment `project1` must exist in the store before any job logs a run
  (`track_run` raises `ExperimentMissingError` and never creates it). It exists on the current
  Volume; on a fresh account create it once with the check job kept at tag
  `archive/pre-cleanup-2026-11-27` (`modal_jobs/legacy/mlflow_check.py`).

## 2. Commands

```bash
uv run pytest -m unit          # or -m integration, -m regression; all tiers: uv run pytest
uv run ruff check . && uv run ruff format --check .

uv run p1 train --exp configs/experiments/<r0_392_vits|r0_644_vits|k1_644_vitb>.yaml --dry-run [--record <train record>]
uv run p1 infer --run-id <run-id> --dry-run
uv run p1 evaluate score --run-id <run-id> --attempt <n> --aggregation <name> [--workers N] [--eta-only]
uv run p1 evaluate report reports/score_cell reports/score_cell/report.md
uv run p1 compare --run-a <A> --run-b <B> --workers 6
uv run p1 leaderboard [--trace]
uv run p1 demo --run-id <run-id> --attempt 1 [--metrics-csv <csv> ...] [--hit/--miss/--good <id part>]
uv run p1 dev-viz --run-id <run-id> --attempt <n> [--parity-attempt <m>]   # demo_out/dev_viz/<run-id>/, every dev image
uv run p1 mlflow-ui [--store mlruns/runs] [--print-only]   # 127.0.0.1:5000 only
```

Owner-approved GPU launches (each job checks the config and split hashes, derives its timeout from
its cap, and refuses to start past the cap):

```bash
uv run modal run modal_jobs/train.py --seed 9 --dry-run          # with the P1_* env printed by p1 train
uv run modal run --detach modal_jobs/train.py --seed 9
uv run modal run modal_jobs/train.py --seed 9 --loadback <run-id>
uv run modal run modal_jobs/infer.py --run-id <run-id>            # one launch = one attempt
uv run modal run modal_jobs/infer.py --run-id <run-id> --cap-usd 0.5   # same job, smaller launch cap
```

Local mirror of outputs and of the MLflow store (`runs/`, `mlruns/` are gitignored):

```bash
MSYS_NO_PATHCONV=1 uv run modal volume get project1-runs outputs/<run-id>/attempt-<n> runs/outputs/<run-id>
mkdir -p mlruns && uv run modal volume get project1-mlflow runs mlruns   # first pull only; never --force (below)
uv run python -m project1.ops.tracking rebase mlruns/runs               # after every pull; idempotent
```

**Refresh warning [M]:** `modal volume get ... --force` replaces the local experiment folder and
deletes the local-only `metrics` runs (seen 2026-11-28; restored from the backup). To refresh,
zip `mlruns/` first, pull into a side folder (`modal volume get project1-mlflow runs mlruns/_vol`; gitignored),
copy into `mlruns/runs/<experiment id>/` only the run folders that are missing there, then rebase.

MLflow runs: name and tag `run_id` = the training run-id; tag `run_kind` is `train`, `inference`,
`metrics` or `calibration`; a slot is `(run_id, run_kind, aggregation)`, a rerun adds `attempt`+1
and never overwrites; read the complete run (`complete = true`, `FINISHED`) with the highest
`attempt` (`project1.ops.tracking.find_run`). Metric keys: `pooled/I-AUROC`, `@` written `_at_`,
CIs as `_ci_lower` / `_ci_upper`. Docker: `docker compose run --rm app p1 leaderboard`;
`docker compose up -d mlflow` serves the UI on 127.0.0.1:5000.

## 3. Known failures and fixes

| symptom | cause | fix |
|---|---|---|
| `UnicodeEncodeError: 'charmap'` from the Modal CLI | Windows console encoding | `PYTHONUTF8=1` |
| `/backbones` or `/runs` turned into `C:/Program Files/Git/...` | Git Bash path conversion | `MSYS_NO_PATHCONV=1` |
| `modal volume get` fails on Windows | local destination folder missing | create it first (`mkdir -p mlruns`) |
| MLflow UI cannot open artifacts of a pulled store | absolute `/mlflow/...` paths | `python -m project1.ops.tracking rebase <store>` |
| `ExperimentMissingError` | experiment `project1` not created in that store | see section 1 (never created by a job) |
| `NotFoundError("Volume '...' not found")` | wrong or missing Volume | `modal volume list`; create it (section 1) |
| job stops: `split.json on the Volume differs from the local one` [M] | Volume copy is stale | `modal volume put --force hssiad-casting split.json /split.json` |
| job stops: submodule missing / not at the pinned commit / local modifications | submodule state | `git submodule update --init --recursive`; never edit upstream |
| job stops: config hash or split hash mismatch | frozen file changed | restore `configs/round0.yaml` / `split.json`; never re-pin silently |
| CUDA OOM at 1022 px on L40S [M] | allocator fragmentation | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` passed (#77); 1022 px is not run in round 0 (owner decision, plan section 14, 2026-11-27) |
| `ls` shows `/Casting_class1/Casting_class1` | wrong remote path on `put` | `modal volume rm -r hssiad-casting /Casting_class1`, put again |

## 4. Spend (from the committed job records) [M]

`upper` = wall-clock seconds x (GPU + reserved CPU + reserved memory price); the Modal dashboard
holds the actual bill. Prices: `project1.ops.cost` (modal.com/pricing, read 2026-11-25/26).

| record | job | GPU | seconds | upper USD |
|---|---|---|---:|---:|
| `reports/baseline_392/results/baseline392-20261125T200809Z-l4-small.json` | train | L4 | 4276.3 | 1.714 |
| `reports/baseline_392/results/baseline392-20261125T200809Z-l4-small.loadback.json` | loadback | L4 | 18.3 | 0.084 |
| `reports/experiments/r0s/results/r0s644-20261126T135424Z-l40s-small.json` | train | L40S | 4229.9 | 2.672 |
| `reports/experiments/k1b/results/k1b644-20261126T141828Z-h100-base.json` | train | H100 | 5664.8 | 6.742 |
| `reports/infer_dev/results/baseline392-20261125T200809Z-l4-small.launch-1.json` | infer | L4 | 36.5 | 0.234 |
| `reports/infer_dev/results/baseline392-20261125T200809Z-l4-small.launch-2.json` | infer | L4 | 23.8 | 0.011 |
| `reports/infer_dev/results/r0s644-20261126T135424Z-l40s-small.launch-1.json` | infer | L4 | 34.9 | 0.016 |
| `reports/infer_dev/results/k1b644-20261126T141828Z-h100-base.launch-1.json` | infer | L4 | 39.8 | 0.115 |
| `reports/infer_dev/results/k1b644-20261126T141828Z-h100-base.launch-2.json` | infer (#36 dev viz, cap 0.50) | L4 | 37.7 | 0.024 |
| **total of these records** | | | | **11.612** |

Not in this total: the smoke and check jobs (their records are under `reports/archive/`), and
three train records that are not committed (a failed R0-644 launch, an invalid K1 launch and the
S1 timing smoke; about 0.535 USD upper together). Project cap: 50 USD (`CLAUDE.md`, GPU spend).

**K2b** (records under `reports/k2b/results/` and `reports/experiments/k2b*/results/`; the column
is the upper bound). Phase B: the K1 group-map inference `k1b644-...groups-launch-1.json`, L4,
**0.245**. Phase C (owner cap $15, Amendment 2), one line per kind; every launch is listed in
`reports/k2b/phase_c.md` section 1:

| kind | records | USD upper |
|---|---|---:|
| 100-step timing smokes A2m / A1m on H100 and L40S (2 failed: MLflow refused 518; 1 OOM) | `k2bs1h`, `k2bs1l`, `k2bs2h`, `k2bs2l`, `k2bt2h`, `k2bt2l` | 0.610 |
| A2m training, seed 9 (L40S, 10,000 steps) | `k2ba2m518-20261127T190623Z-l40s-base.json` | 4.141 |
| A2m extra seeds 10, 11 (L40S) | `k2ba2ms10518-...`, `k2ba2ms11518-...` | 7.586 |
| dev inference (L4): smoke test, A2m seeds 9/10/11, K1 parity re-run | `*.groups-launch-*.json` | 0.574 |
| evaluation on Modal CPU (3 failed attempts included) | `eval-*.json` | 0.927 |
| **phase C total** | | **13.838** |

New failure mode [M]: on a machine with under 1 GiB of free RAM, numpy/OpenBLAS cannot allocate,
even in the Modal client. Set `OPENBLAS_NUM_THREADS=1` for `modal run`, and run the k2b evaluation
with `modal_jobs/eval_k2b.py` (CPU container) instead of locally.
