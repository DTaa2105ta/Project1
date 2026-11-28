# MLflow: why, what is logged, and the screenshots to take

## Why MLflow here (the interview answer)

The project ran five model steps, R0-392 -> R0-644 -> K1 -> K2 A0 -> K2 A2m, over four days, on
three GPU types (L4, L40S, H100), with two inference attempts per checkpoint and several
evaluation reruns. Each step changed exactly one thing (input size, encoder size, map
post-processing, training crops). To claim "this change caused that difference" you need, for
every number:

1. **the exact inputs**: config hash, split hash, git commit and dirty flag, Dinomaly2 submodule
   commit, training seed, resolution, GPU type;
2. **which job produced it**: the same run-id links the `train`, `inference` and `metrics` runs of
   one checkpoint (tag `run_kind`);
3. **reruns that never overwrite**: a rerun of the same slot `(run_id, run_kind, aggregation)` gets
   `attempt + 1`; a run counts only when it finished and has `complete = true`;
4. **cost**: `wall_seconds`, `gpu_hours`, `cost_usd` on every run, against the $50 project cap.

`project1.ops.tracking.track_run` refuses to start a run when one of the required fields is
missing, so a run without its provenance cannot exist. MLflow then gives the run table, the filter
box and the compare view for free. What MLflow is **not** used for: the public results. Those are
the committed static files (`reports/leaderboard.md`), rebuilt and checked byte for byte by the
tests; MLflow cannot draw confidence intervals (a CI is two extra metrics) and a file store on a
laptop is not a review artifact.

Why a file store and not a server: no server to run or secure (the plan forbids exposing one), the
store is plain files on a Modal Volume that every job can write, and it is copied to a laptop with
one `modal volume get`. The file backend is in maintenance mode upstream, so the version is pinned
(`mlflow==3.18.0`) and `MLFLOW_ALLOW_FILE_STORE=true` is required.

## Where the runs are

| run_kind | written by | store |
|---|---|---|
| `train` | `modal_jobs/train.py` | Volume `project1-mlflow`, folder `runs` |
| `inference` | `modal_jobs/infer.py`, `modal_jobs/infer_groups.py` | Volume |
| `metrics` | `p1 evaluate score` (round 0, K1); `project1.kaizen2.phase_c --mlflow` (K2) | **local only**, `mlruns/runs` |

So the full picture exists only on your machine after the pull: back up `mlruns/` before deleting
or re-pulling it. Run **name** = the project run-id (`baseline392-...`, `r0s644-...`, `k1b644-...`,
`k2ba2m518-...`). K2 runs also carry the tags `experiment = k2b`, `arm`, `backbone`.

## Open the UI

```bash
mkdir -p mlruns && uv run modal volume get project1-mlflow runs mlruns     # first pull only; never --force (below)
uv run python -m project1.ops.tracking rebase mlruns/runs                  # fix artifact paths
uv run p1 mlflow-ui --store mlruns/runs                                    # http://127.0.0.1:5000
```

**Refresh warning [M]:** `modal volume get ... --force` replaces the local experiment folder and
deletes the local-only `metrics` runs (seen 2026-11-28; restored from the backup). To refresh,
zip `mlruns/` first, pull into a side folder (`modal volume get project1-mlflow runs mlruns/_vol`; gitignored),
copy into `mlruns/runs/<experiment id>/` only the run folders that are missing there, then rebase.

`p1 mlflow-ui` runs this command (also usable directly; PowerShell: set the variable with
`$env:MLFLOW_ALLOW_FILE_STORE = "true"` first). Never bind it to anything but 127.0.0.1:

```bash
MLFLOW_ALLOW_FILE_STORE=true uvx --from mlflow==3.18.0 mlflow ui --backend-store-uri mlruns/runs --host 127.0.0.1 --port 5000
```

Then open the experiment `project1` (switch the sidebar to "Model training"). Columns menu: add
the tags `run_kind`, `step`, `aggregation`, `attempt`, `complete`, the params `resolution`, `gpu_type`, `seed`, `config_hash`, and the metrics
below. Metric keys: `pooled/I-AUROC`, `pooled/AU-PRO_at_0.30`; a CI is `..._ci_lower` and
`..._ci_upper`. The store also holds `AU-PRO_at_0.05` and `FNR_at_FPR_...` (the frozen protocol
computes them); leave those columns out, the README does not report them.

## The six screenshots (evidence of the work)

Take them in this order; each shows one property the project relies on. They contain no dataset
pixels, so they live here in `docs/img/` (taken 2026-11-28 at commit `0f038b4`, MLflow 3.18.0,
store pulled from the Volume plus the local `metrics` runs).

The `metrics` runs carry a tag `step` (`R0-392`, `R0-644`, `K1`, `K2-A0`, `K2-A2m`), added on
2026-11-28 with `MlflowClient.set_tag`. Without it, K1 and K2 A0 are two runs with the same name
(the K1 checkpoint), and the charts label runs by name.

| # | view | search box | what it proves | file |
|---|---|---|---|---|
| 1 | Runs table, all runs, sorted by start time | `attributes.status = "FINISHED"` | the whole history: train, inference, metrics runs of five steps, with GPU and cost columns (37 runs; the one FAILED run is the L40S A1m OOM smoke) | [png](img/mlflow_1_all_runs.png) |
| 2 | Runs table, the metrics runs at the first aggregation | `tags.run_kind = "metrics" and tags.aggregation = "top_1pct" and tags.complete = "true"` | the five steps side by side: I-AUROC, AU-PRO@0.30 with their CI columns | [png](img/mlflow_2_metrics_top1pct.png) |
| 3 | Same runs, Chart view, "Group by" tag `step`, chart search `pooled/AU-PRO_at_0.30` | (as 2) | the localization gain from R0-392 to K2 A2m in one bar chart, with the CI bounds beside it | [png](img/mlflow_3_compare_aupro030.png) |
| 4 | One `train` run page (K1): Parameters and Tags | `attributes.run_name = "k1b644-20261126T141828Z-h100-base" and tags.run_kind = "train"` | provenance: config hash, split hash, git commit, submodule commit, seed, GPU, cost | [png](img/mlflow_4_k1_train_provenance.png) |
| 5 | Same run, Artifacts tab, `config.json` opened | (same run) | the frozen config travels with every run | [png](img/mlflow_5_k1_config_artifact.png) |
| 6 | Runs table of one checkpoint | `attributes.run_name = "k1b644-20261126T141828Z-h100-base"` with columns `run_kind`, `attempt`, `complete`, `step` | the train -> inference (attempts 1-4) -> metrics chain (K1 attempt 1, K2 A0 attempt 2), reruns that never overwrite | [png](img/mlflow_6_k1_chain.png) |

Optional seventh: `tags.experiment = "k2b"` to show the K2 arms and seeds (`k2ba2ms10518-...`,
`k2ba2ms11518-...`).

## The story across the rounds (what to say over screenshot 3)

- **Round 0** (`baseline392`, `r0s644`): measure the published method under a frozen protocol,
  then the same model at 644 px. Localization improves (AU-PRO@0.30 +0.054, interval excludes 0);
  image-level detection does not.
- **Kaizen 1** (`k1b644`): one change, ViT-S -> ViT-B, registered before running. Localization
  improves again (+0.047); I-AUROC interval includes 0.
- **Kaizen 2** (`k2b`): the error analysis showed the defects are mostly smaller than one patch.
  First the map post-processing (shallow layers, no blur, on the K1 checkpoint: A0), then training
  on native-resolution crops scored with tiles (A2m). AU-PRO@0.30 reaches 0.80 and small-region
  recall 0.86; it was chosen on the same dev images (post-hoc), costs 9 tiles per image, and the
  holdout is still closed.

MLflow is what makes each of these sentences checkable: every number in the leaderboard has a run
with its inputs, its attempt and its cost behind it.
