# CLAUDE.md — HSS-IAD × Dinomaly2

Guidance for coding agents working in this repo. Keep this file short; details live in `_docs/plan.md` and `_docs/tasks.md`.

## What this project is

Research-to-engineering MVP: detect and localize **very small surface defects** on cast parts (HSS-IAD, `Casting_class1..3`) using **Dinomaly2** as baseline, with disciplined measurement (confidence intervals, frozen protocol, pre-registered improvement rounds), a 3-state decision (OK / REVIEW / NG), error analysis, and a public demo.

Negative results are valid deliverables if measured correctly and explained.

## Sources of truth (read before acting)

1. `_docs/plan.md` (v0.8, written in Vietnamese): problem, frozen protocol (§7), metrics (§8), success criteria (§9), roadmap (§10), tech stack (§11), decision log (§14).
2. `_docs/tasks.md`: backlog of small tasks, numbered 1:1 with GitHub issues #1–#48 (#55 is the GPU spend ledger and has no task). **Do one task per session.** Task 1 comes first; the rest are loosely ordered. Read the task's own description plus the plan sections it references.

If code, tasks and plan disagree, **the plan wins**. Never silently resolve a conflict: report it and, if a plan change is needed, draft an entry for plan §14.

## Hard rules (frozen protocol, do not violate)

- **Holdout:** never load, score, or inspect holdout images except in task 37, and only once. Dev work uses dev images only. Log and count every holdout open.
- **Frozen config:** resolutions `392/644/1022`; pixel-score aggregation `top 1% / top 0.1% / max`; `fpr_targets=[0.05]`; dev/holdout split 60/40, stratified by class × (good/defective), fixed seed; `selection.*` (metrics, weights equal, `tie_handling=average_rank`, `close_gap=0.5`, `cost_tiebreak=latency then VRAM`). All of these are read from the YAML config, **never hard-coded**. The config is hashed (sha256) into every run. Changing a frozen value after results exist requires a plan §14 entry and must not be used to re-pick the chosen configuration. The training seed is a per-run parameter, logged per run; it is not a config key and not part of the config hash (only `split.seed` is).
- **Split:** `split.json` carries its sha256. Near-duplicate image groups must sit on the same side of the split.
- **One evaluation module** (`src/project1/core/metrics/`, same metric code) for every model. No ad-hoc metric re-implementations in notebooks or scripts.
- **Co-primary metrics (equal rank):** I-AUROC, AU-PRO@0.05, AU-PRO@0.30, FNR@FPR. Secondary (report only, never used to select): P-AP, recall by defect size, latency/VRAM/cost.
- **Always report all 9 round-0 combinations** (3 resolutions × 3 aggregations), not just the winner. Only 3 trainings are needed since aggregation is post-inference.
- **Statistics:** report 95% bootstrap CIs; compare configurations **paired** on the same images. "Evidence of improvement" = paired-difference CI excludes 0 on the metric(s) the round pre-registered, with no clear degradation elsewhere. Pooled 3-class numbers are the meaningful ones; per-class numbers are descriptive only (very few images).
- **Kaizen rounds (max 4):** register hypothesis, success criteria (target metric, multiple-comparison handling), evaluation method, and leakage risks **before running**. Never change criteria after seeing results.
- **GPU spend:** total project cap $50 (30 free credit + 20 top-up). Each GPU issue states its own cap in Constraints; a job stops at its cap (set the Modal job timeout from cap / price per hour); a rerun beyond the cap needs the owner's approval from the reserve, logged in the spend ledger issue.
- **No quantitative targets** until the baseline is reproduced and scored on dev.
- **1022px infeasible?** Do not silently substitute. Record the reason and draft a plan §14 entry.
- **Never invent numbers.** Numbers from the paper/repo are [P], our measurements are [M], hypotheses [H], assumptions [A]. Keep these labels when writing docs/reports, and state which numbers differ from plan §4.3.

## Scope guardrails

- In scope: Casting 1–3 only; multi-class model by default (train-per-class is an optional independent experiment); one shared threshold pair for all 3 classes.
- Out of scope: other HSS-IAD subclasses/datasets, 3D/multi-view, training a backbone from scratch, commercial use, and **any DENSO data or process assumptions (strictly none)**.
- Do not expand scope or add features not in the current task.

## Tech stack (plan §11.1)

- Python 3.12 + PyTorch; `uv` with lockfile; venv named `project1`.
- **Training/inference run on Modal** (no usable local GPU). CI is CPU-only; never add GPU steps or steps that need the HSS-IAD data to CI.
- Dinomaly2 = **git submodule pinned to a commit** (`guojiajeremy/Dinomaly2`) + thin adapter. Do not edit the upstream code. Repo is "preview": note every deviation from the paper/README.
- MLflow on a Modal Volume, synced locally (`modal volume get`) for `mlflow ui`. Public results are **static JSON/CSV** rendered in the Streamlit app. Never expose an MLflow server publicly.
- Config: YAML + pydantic. Quality: ruff, pytest, pre-commit, GitHub Actions.
- Demo: Streamlit on HF Spaces. **Precomputed mode is the base; live Modal inference is an add-on** and the app must degrade gracefully (endpoint off, no credit, cold start). Live endpoint pins a run-id, scales to zero, limits upload size/rate, never stores or logs uploaded images, and the UI warns that out-of-distribution images are meaningless.
- **Data contracts are the exception:** files that cross task boundaries (anomaly maps, score files, run metadata, thresholds file) are defined once in `_docs/data-contracts.md` (task 47) and read/written only through `src/project1/core/contracts/`. Do not invent a format in your own task; if a contract is missing or wrong, comment on the owning issue.

## Data and licensing

- The `HSS-IAD/` dataset, checkpoints and temp files are **never committed** (`.gitignore`). Dataset is used non-commercially with attribution; keep attribution in the demo.
- Open facts (task 7, `reports/discrepancies/report.md`): 12,075 real images vs README's 8,580 is unexplained; class3 has 95 foreground images vs 341 train images, which is partly explained (what, not why). Don't assume either is fully explained.
- The plan's [M] table (§4.3) comes from the v1 script and is superseded by `reports/casting_stats/report.md` (task 5); cite the report, not §4.3.

## Commands

Only commands that exist are listed; update this section as tasks add them. Code layout:
`src/project1/{core,model,pipeline,ops,analysis,legacy}` (`docs/architecture.md`); every older
`python -m project1.<name>` still works through a shim. Windows: `PYTHONUTF8=1` for any modal command.

```bash
# Setup and quality
uv sync
uv run pytest                                   # all tiers; or one: -m unit | -m integration | -m regression
uv run ruff check . && uv run ruff format --check .
uv run pre-commit install && uv run pre-commit run --all-files
uv run pytest tests/unit/test_contracts.py      # data contracts (task 47)
uv run pytest tests/unit/test_frozen_config.py  # configs/round0.yaml must match configs/round0.sha256 (task 4)
git submodule update --init --recursive         # Dinomaly2 submodule; the dl group is installed only by the Modal image

# p1 CLI (never launches a Modal job; prints the launch command instead)
uv run p1 train --exp configs/experiments/<r0_392_vits|r0_644_vits|k1_644_vitb>.yaml --dry-run [--record <train record>]
uv run p1 infer --run-id <run-id> --dry-run     # the inference job's local checks
uv run p1 evaluate score --run-id <run-id> --attempt <n> --aggregation <name> [...] [--workers N] [--eta-only]
uv run p1 evaluate report reports/score_cell reports/score_cell/report.md
uv run p1 compare --run-a <A> --run-b <B> --workers 6   # reports/compare/<A>__vs__<B>.{md,json}
uv run p1 leaderboard [--trace]                 # reports/leaderboard.{md,json}; --trace prints the source of every number
uv run p1 demo --run-id <run-id> --attempt 1 [--metrics-csv <csv> ...] [--hit/--miss/--good <id part>]   # demo_out/, never committed
uv run p1 mlflow-ui [--store mlruns/runs] [--print-only]   # MLflow UI on 127.0.0.1:5000 (MLFLOW_ALLOW_FILE_STORE=true)

# GPU jobs on Modal (owner-approved launches only; each refuses to start past its cap)
uv run modal run modal_jobs/train.py --seed 9 --dry-run      # with P1_* from `p1 train --exp ... --dry-run`
uv run modal run --detach modal_jobs/train.py --seed 9       # one training per results folder
uv run modal run modal_jobs/train.py --seed 9 --loadback <run-id>
uv run modal run modal_jobs/infer.py --run-id <run-id> [--dry-run]   # one launch = one attempt on project1-runs
# Finished smoke/check jobs: modal_jobs/legacy/ (dinomaly2_check, hello_gpu, mlflow_check, smoke_392, smoke_highres, smoke_1022_retry)

# Local mirror and MLflow (guide: docs/mlflow-guide.md)
uv run modal volume create project1-runs        # once; also project1-mlflow
MSYS_NO_PATHCONV=1 uv run modal volume get project1-runs outputs/<run-id>/attempt-<n> runs/outputs/<run-id>
mkdir -p mlruns && uv run modal volume get project1-mlflow check mlruns && uv run python -m project1.tracking rebase mlruns/check

# Report generators (committed reports must stay byte-identical: tests/regression)
uv run python -m project1.smoke_report reports/smoke_392/results reports/smoke_392/report.md
uv run python -m project1.smoke_highres_report reports/smoke_highres/results reports/smoke_highres/report.md
uv run python -m project1.baseline_report reports/baseline_392/results reports/baseline_392/report.md

# Docker (CPU image, default dependency group only)
docker compose run --rm app p1 leaderboard
docker compose up -d mlflow && docker compose down   # UI on 127.0.0.1:5000

# The release demo (D=reports/score_cell/baseline392-20261125T200809Z-l4-small):
uv run p1 demo --run-id baseline392-20261125T200809Z-l4-small --metrics-csv $D/top_1pct.csv --metrics-csv $D/top_0.1pct.csv --metrics-csv $D/max.csv --hit 14_28_33_913-1_1_1 --hit 15_33_59_940-3_1_1 --hit 14_32_14_792-1_1_3 --miss 14_35_30_213-1_2_1 --good 10_02_14_060-3_2_1
```

Run tests from the repo root with `uv run pytest`. The pytest temp dir is `.pytest_tmp` (set in pyproject, inside the repo, wiped on every run). Do not run tests or the agent from an elevated (admin) shell.

Do not add PyTorch or other DL libraries to the default dependencies or to CI; they belong to the `dl` group, added by the first issue that needs it. Network for package installs may be restricted in some sandboxes; if an install is refused, say so rather than working around it.

## Working style

- **Small, testable steps.** Metrics, bootstrap, selection and config-hash code must have unit tests with hand-computed expected values (ties, tiny samples, unreachable FPR targets). State threshold/tie conventions in docstrings.
- Before finishing a task: `ruff` and `pytest` pass; the task's "Goal" is demonstrably met; docs/README for that task updated.
- Seeds fixed and logged; runs reproducible from a run-id. Log GPU-hours and estimated cost for every Modal run.
- Prefer standard, well-known libraries (numpy/scipy/sklearn, imagehash, etc.) over hand-rolled algorithms; for AU-PRO, cross-check once against public reference code.
- If a requirement is ambiguous or the plan seems wrong, **ask or flag it**; do not guess and proceed silently.
- Commit messages and code in English; all discussion, code and edits in English; `plan.md` stays Vietnamese. Terms: *kaizen* = pre-registered improvement round, *genba* = inspecting actual failure cases.
- Commit and PR text use `Refs #N`, never `Closes #N`; only the owner closes an issue.
- Final reply for a task: what was done, what was verified, any plan deviations or open questions. No step-by-step recap.

## Documents

- `_docs/plan.md` - the plan (Vietnamese): protocol, metrics, roadmap, decision log
- `_docs/tasks.md` - the task backlog
- `docs/architecture.md`, `docs/monitoring.md`, `docs/model-card.md`, `docs/tasks-history.md` - architecture, deployment watch list, model card, per-task notes
- `_docs/data-contracts.md` - the data contracts (file layouts, provenance, shared conventions); code in `src/project1/core/contracts/`
- `_docs/process.md`, `_docs/task-template.md`, `_docs/team/` - flow, issue template, and the PM / engineer / ML / QA / architect role files with their session prompts