# Data contracts

Files that cross task boundaries are defined here once and read or written only through the package
`src/project1/contracts/` (task #47; the shared conventions were task #48, merged into #47 by plan
section 14, 2026-11-25). If this document, the module and an issue disagree, say so on the owning
issue; the plan wins over all three. Hashes in the examples are shortened to `aaaa...` (64 hex
characters in a real file).

Contents: 1 Shared conventions, 2 Provenance and versioning, 3 Anomaly maps, 4 Score file,
5 Run metadata, 6 Thresholds file and index, 7 Storage, 8 Conflicts, 9 Metric table.

## 1. Shared conventions

- **Scores and labels.** Anomaly score: higher = more anomalous. Label: `1` = defective, `0` = good
  (`split.json` strings `defective` / `good` map to them). A decision is `score >= threshold`
  (same as #9 and #27). Score arrays are 1-D, float64, one entry per image; results never depend on
  image order (files are written in one canonical order, see 4).
- **Image id.** The relative-path string used in `split.json` (#8): forward slashes, case preserved,
  never absolute, never containing a local path. #8 owns the exact string (`id_root` in
  `split.json`); this document does not redefine it.
- **Names.** Classes are exactly `Casting_class1`, `Casting_class2`, `Casting_class3`. Subsets are
  exactly `train`, `dev`, `holdout`: `split.json` assigns only `dev` and `holdout` (to test images);
  `train` is the good-only training set of the dataset and appears in no result file. Aggregation
  names are the entries of the `aggregations` list of the config (#3, #4) and are never re-spelled
  in code. `resolution` is an integer number of pixels (392, 644 or 1022 in round 0).
- **Run identity.** `run_id` identifies the **training run that produced a checkpoint**. It is the
  MLflow run name and the MLflow tag `run_id` (MLflow's own run id is secondary). A run-id names one
  training job and is never reused for another training and never overwritten (#19); a retrain gets
  a new run-id. Later steps on that checkpoint (inference #21, metrics #22, calibration #45/#46)
  keep the **same** `run_id` and are told apart by `run_kind` (`train`, `inference`, `metrics`,
  `calibration`, `check`; `check` is only the proof run of #19), `aggregation` and `attempt`. "Never
  reused" does not mean one MLflow run per run-id. A run slot is `(run_id, run_kind, aggregation)`.
- **Provenance fields** every later contract carries, as top-level keys (section 2): `schema_version`,
  `run_id`, `resolution`, `aggregation` (only where it applies), `config_hash`, `split_hash`.
- **Holdout rule.** Any file that holds per-image results carries dev ids only. The check is
  `assert_dev_only(image_ids, split)` in `contracts/dev_only.py`: it reads each id's subset from
  `split.json` (names only, no image is opened) and raises naming the first id that is `holdout` or
  not in the split. The score and map readers and writers call it; nobody re-implements it.

## 2. Provenance block and versioning

| Field | Type | Where |
|---|---|---|
| `schema_version` | integer, starts at 1 | every file |
| `run_id` | string, `^[A-Za-z0-9][A-Za-z0-9._-]*$` | every file |
| `resolution` | positive integer (px) | every file |
| `aggregation` | string, an entry of the config's `aggregations` | only where it applies: thresholds file (and the metric table #22 and exports #29); **omitted**, never `"none"`, elsewhere |
| `config_hash` | 64 lowercase hex, `project1.config.config_hash` | every file |
| `split_hash` | 64 lowercase hex, the `sha256` key of `split.json` | every file |

`config_hash` and `split_hash` are computed by the caller and passed in; a reader compares them with
the values the caller passes and raises naming the one that differs. `schema_version` of the contract
files counts the layout of these files and is **separate** from the MLflow tag `schema_version`
(`tracking.SCHEMA_VERSION`, the layout of the MLflow record); both start at 1 and move
independently. A reader that meets a version it does not know fails with a message naming the file
and both versions. **Breaking change** (bump the version): any field removed, renamed or retyped, a
changed array dtype, shape or order, or a changed meaning of a value. Adding an optional field is not
breaking.

MLflow mapping: `aggregation` is always present in MLflow, with the string `none` where it does not
apply; the contract files omit the field there, and the exporter (#29) omits it when the tag is
`none`. The `seed` of the run metadata is the MLflow param `seed`, never `split.seed`. Metric scope
is `pooled` or a class name (`tracking.POOLED_SCOPE`).

All JSON files: sorted keys, indent 2, LF, UTF-8, no NaN or inf, floats written with `repr` (float64
round-trips). No wall-clock time and no absolute path is written, so equal content gives
byte-identical files. A writer refuses to overwrite an existing file.

## 3. Anomaly maps

Owner #47; writer #21; readers #22, #28, #30, #33. Directory `outputs/<run-id>/attempt-<n>/`.

- `maps.npy`: shape `(n_images, 256, 256)`, dtype **float32** (the model output precision; never
  cast), C order, no pickle. The grid is **256 x 256 after the upstream post-processing** (bilinear
  to 256x256, then Gaussian 5x5 sigma 4), the same at 392, 644 and 1022 px (plan section 14,
  2026-11-25; `reports/mask_loss/report.md`). Maps are **before any score aggregation**.
- `maps_index.json`: provenance block (no `aggregation`), `image_ids` (list, same order as the
  array rows: row `i` is `image_ids[i]`), `shape`, `dtype`. Ids are dev ids, unique, sorted ascending
  by Unicode code point (the row order of `scores.json`).
- Expected size: `expected_map_bytes(n_images)` = `n_images * 256 * 256 * 4` bytes of payload plus
  the 128-byte .npy header, with `n_images = dev_count(split)`; the same at the three resolutions.
- Invariants: NaN or inf in a map is an error; dtype, shape and ids are checked on write and read.

Example `maps_index.json` (two images):

```json
{
  "config_hash": "aaaa...", "dtype": "float32",
  "image_ids": ["Casting_class1/test/defective/d1.jpg", "Casting_class1/test/good/g1.jpg"],
  "resolution": 392, "run_id": "baseline392-20260101T000000Z-l4-small", "schema_version": 1,
  "shape": [2, 256, 256], "split_hash": "bbbb..."
}
```

(the real file is indented as in section 2; the example is folded to save space).

## 4. Score file

Owner #47; writer #21; readers #22, #28, #30, #45. `outputs/<run-id>/attempt-<n>/scores.json`.

- Top level: provenance block (no `aggregation`), `aggregations` (list, in the order of the config's
  `aggregations`), `rows`.
- One row per **dev** image: `image_id`, `class`, `label` (int 0/1), `scores` (object: aggregation
  name -> float64). Rows are sorted by `image_id` ascending by Unicode code point
  (`scores.sort_rows`); this is the same order as the map index.
- Invariants: dev ids only; ids unique; each row's `scores` has exactly the keys of `aggregations`;
  NaN, inf or a missing key is an error naming file, field and image id; `class` and `label` agree
  with `split.json`.
- In memory the reader gives one 1-D float64 array per aggregation (`scores_array(name)`) and a 1-D
  int64 array of 0/1 (`labels_array()`), ready for the functions of `project1.metrics` as they are.

Example `scores.json` (one row shown; `aggregations` names are placeholders, the real ones come from the config):

```json
{
  "aggregations": ["agg_a", "agg_b", "agg_c"], "config_hash": "aaaa...", "resolution": 392,
  "rows": [{"class": "Casting_class1", "image_id": "Casting_class1/test/defective/d1.jpg",
            "label": 1, "scores": {"agg_a": 0.1, "agg_b": 0.2, "agg_c": 0.30000000000000004}}],
  "run_id": "baseline392-20260101T000000Z-l4-small", "schema_version": 1, "split_hash": "bbbb..."
}
```

## 5. Run metadata

Two files, because the training record must stay immutable while inference can be re-run. Both carry
the provenance block (no `aggregation`); a reader joins them by `run_id`. `seed` is the **training
seed** of the run (a per-run parameter): not `split.seed`, not a bootstrap or resample seed.

| File | Writer | Readers | Path | Fields (after the provenance block) |
|---|---|---|---|---|
| `run_metadata.json` | #20, once, never rewritten | #22, #30, #33 | `checkpoints/<run-id>/` | `submodule_commit`, `git_commit`, `git_dirty`, `seed`, `backbone`, `steps`, `gpu_type`, `price_usd_per_second`, `cuda_alloc_conf`, `wall_seconds`, `gpu_hours`, `cost_usd`, `checkpoint` (relative to the Volume root) |
| `inference_metadata.json` | #21, per attempt | #22, #30, #33 | `outputs/<run-id>/attempt-<n>/` | `attempt`, `git_commit`, `git_dirty`, `gpu_type`, `price_usd_per_second`, `cuda_alloc_conf`, `n_images`, `latency_median_seconds` (per image, warm, batch size 1), `peak_vram_gib`, `wall_seconds`, `gpu_hours`, `cost_usd` |

Types: commits are 40 lowercase hex; `git_dirty` bool; `steps`, `attempt`, `n_images` positive
integers; the rest are finite non-negative floats; `checkpoint` has forward slashes, is not
absolute and has no `..` (value `checkpoints/<run-id>/model.pt`).

Mirrored in MLflow (#19): the provenance block, `seed`, `submodule_commit`, `git_commit`,
`git_dirty`, `gpu_type`, `price_usd_per_second`, `wall_seconds`, `gpu_hours`, `cost_usd`. MLflow
stays the source for the public export (#29); these files serve offline readers without MLflow.

Example `run_metadata.json` (every field; the commits are made up):

```json
{
  "backbone": "dinov2reg_vit_small_14",
  "checkpoint": "checkpoints/baseline392-20260101T000000Z-l4-small/model.pt",
  "config_hash": "aaaa...",
  "cost_usd": 0.25,
  "cuda_alloc_conf": "expandable_segments:True",
  "git_commit": "0123456789abcdef0123456789abcdef01234567",
  "git_dirty": false,
  "gpu_hours": 0.343,
  "gpu_type": "L4",
  "price_usd_per_second": 0.0002,
  "resolution": 392,
  "run_id": "baseline392-20260101T000000Z-l4-small",
  "schema_version": 1,
  "seed": 9,
  "split_hash": "bbbb...",
  "steps": 10000,
  "submodule_commit": "89abcdef0123456789abcdef0123456789abcdef",
  "wall_seconds": 1234.5
}
```

Example `inference_metadata.json` (every field; the same `run_id`, a first attempt):

```json
{
  "attempt": 1,
  "config_hash": "aaaa...",
  "cost_usd": 0.02,
  "cuda_alloc_conf": "expandable_segments:True",
  "git_commit": "0123456789abcdef0123456789abcdef01234567",
  "git_dirty": false,
  "gpu_hours": 0.03,
  "gpu_type": "L4",
  "latency_median_seconds": 0.045,
  "n_images": 4,
  "peak_vram_gib": 3.2,
  "price_usd_per_second": 0.0002,
  "resolution": 392,
  "run_id": "baseline392-20260101T000000Z-l4-small",
  "schema_version": 1,
  "split_hash": "bbbb...",
  "wall_seconds": 108.0
}
```

## 6. Thresholds file and index

**Thresholds file** (`thresholds.json`; content and schema owned by #27; readers #28, #30, #31,
#33, #37, #45). This issue fixes the header: the provenance block **including** `aggregation`, and
the two fields `t_review`, `t_ng` with `t_review <= t_ng` (equal = empty REVIEW band; OK below
`t_review`, REVIEW from `t_review` up to but not including `t_ng`, NG from `t_ng`).
**+infinity in JSON:** the string `"+inf"` (no image falls in that state). Only `t_review` and
`t_ng` may carry it; `-inf`, NaN, `"inf"` and a bare `null` are errors. Readers convert it with
`decode_threshold`; writers use `encode_threshold`. Extra fields of #27 are carried through and must
be finite.

Example `thresholds.json` with an empty NG state (the REVIEW band is not empty):

```json
{"aggregation": "agg_a", "config_hash": "aaaa...", "resolution": 392,
 "run_id": "baseline392-20260101T000000Z-l4-small", "schema_version": 1,
 "split_hash": "bbbb...", "t_ng": "+inf", "t_review": 2.0}
```

Example `thresholds.json` with an empty REVIEW band (both thresholds `+inf`: every image is OK;
`"t_review": 2.0, "t_ng": 2.0` is the finite form of the same rule, REVIEW empty, NG from 2.0):

```json
{"aggregation": "agg_a", "config_hash": "aaaa...", "resolution": 392,
 "run_id": "baseline392-20260101T000000Z-l4-small", "schema_version": 1,
 "split_hash": "bbbb...", "t_ng": "+inf", "t_review": "+inf"}
```

**Index of contracts owned elsewhere** (a pointer, not a copy):

| Contract | Owner | Note |
|---|---|---|
| `split.json` | #8 (`project1.split`) | `sha256` key is the `split_hash` |
| Config and its hash | #3, #4 (`project1.config`) | `config_hash` |
| Metric table | #22 | defined in section 9 (`contracts/metric_table.py`) |
| MLflow run record | #19 (`project1.tracking`) | own `schema_version`; `aggregation` is `none` there |
| Exported static files | #29 | omits `aggregation` when the tag is `none` |
| Label file for the genba walk | #28 | not defined here |

## 7. Storage

Modal Volume `project1-runs` and the local mirror (`runs/` by default, a configurable root argument
of every path function in `contracts/paths.py`; `modal volume get project1-runs / runs`):

```
checkpoints/<run-id>/model.pt                      (#20)
checkpoints/<run-id>/run_metadata.json             (#20)
outputs/<run-id>/attempt-<n>/maps.npy              (#21)
outputs/<run-id>/attempt-<n>/maps_index.json       (#21)
outputs/<run-id>/attempt-<n>/scores.json           (#21)
outputs/<run-id>/attempt-<n>/inference_metadata.json (#21)
```

`attempt` is an integer from 1; a re-run of the inference slot writes a new `attempt-<n>` directory
(`next_attempt`) and never overwrites. A reader takes the highest complete attempt (MLflow tag
`complete` = `true`, #19).

| Artifact | In git? |
|---|---|
| `_docs/data-contracts.md`, small tables, `thresholds.json` | allowed |
| `maps.npy`, dataset images, `model.pt`, anything under `runs/` | never (`/runs/` is in `.gitignore`) |

## 8. Conflicts

Nothing is silently resolved; each line names the issue that has to change.

- **#20 `run_metadata.json` fields.** #20 lists `run_id`, `config_hash`, `split_hash`,
  `submodule_commit`, `resolution`, `seed`, `backbone`, `steps`. The contract adds `schema_version`,
  `git_commit`, `git_dirty`, `gpu_type`, `price_usd_per_second`, `cuda_alloc_conf`, `wall_seconds`,
  `gpu_hours`, `cost_usd`, `checkpoint` (the MLflow required params and metrics plus the checkpoint
  reference, as criterion 5 of #47 asks). #20 must write them, through
  `write_train_metadata`. The shipped code of #20 wins on conflict.
- **#16 subsets.** #16's dataset takes `subset` in `train`, `dev`, `holdout`; `split.json` (#8,
  `split.SETS`) knows only `dev` and `holdout`. Not a conflict for result files (dev only), noted so
  that no reader looks for a `train` set in `split.json`.
- **#20 run-id shape.** #20's `baseline<resolution>-<UTC stamp>-<gpu>-<vit size>` matches
  `RUN_ID_PATTERN`; #20 says #47 wins on conflict, so nothing changes.
- Wording of #20, #21, #22, #27, #28, #29, #30, #45 is not changed here; the PM does it after this
  issue is accepted.

## 9. Metric table

Owner #22 (`src/project1/contracts/metric_table.py`); writer `project1.score_cell score`; readers its
`report` and #24 (the 9 combinations). One table per cell of the round-0 table (one run-id, one
aggregation), as two files with the same content: `<out>/<run-id>/<aggregation>.json` and
`<out>/<run-id>/<aggregation>.csv` (`metric_table_paths`; `<out>` is `reports/score_cell` in round 0).

- JSON: the provenance block **with** `aggregation` (section 2) as top-level keys, and `rows`.
- CSV: header `metric, scope, estimate, ci_lower, ci_upper, achieved_fpr, n_good, n_defective,
  n_regions, note`, then the provenance columns `schema_version, run_id, resolution, aggregation,
  config_hash, split_hash` (the same on every line). LF line ends, UTF-8.
- A row: `metric` (name, below), `scope` (`pooled` or a class name; per-class rows are descriptive
  only), `estimate` (the metric on all images of the scope), `ci_lower` / `ci_upper` (95% percentile
  bootstrap, `project1.stats.bootstrap_ci`), `achieved_fpr` (FNR@FPR rows only: the image-level FPR
  `fnr_at_fpr` reached), `n_good` / `n_defective` (images behind the row), `n_regions` (recall rows
  only: defect regions in the size group), `note` (free text: "descriptive only", "secondary, not
  used for selection", the pixel-FPR label).
- Metric names: `I-AUROC`, `AU-PRO@0.05`, `AU-PRO@0.30` (`config.KNOWN_METRICS`); `FNR@FPR@<target>`
  per entry of `fpr_targets`; `P-AP`; `recall@pixel-FPR<target>/size<low>-<high>` per entry of
  `recall_by_size.pixel_fpr_targets` and size group (`SIZE_BIN_EDGES`, in 392 px patch units, the
  last group `size<edge>-inf`). Names use only characters MLflow accepts on every platform after
  `tracking.metric_key`.
- Invariants: `(metric, scope)` unique; `estimate`, `ci_lower`, `ci_upper` all present or all empty
  (empty = the metric is undefined on those images, e.g. a size group without a region) and
  `ci_lower <= ci_upper`; an empty field is absent from a JSON row and an empty CSV cell; floats use
  `repr` in both files; rows keep the writer's order (pooled first, then the classes). The writer
  never overwrites.

Example `agg_a.json` (two rows; values made up):

```json
{
  "aggregation": "agg_a", "config_hash": "aaaa...", "resolution": 392,
  "rows": [
    {"achieved_fpr": 0.04878048780487805, "ci_lower": 0.75, "ci_upper": 1.0, "estimate": 0.9,
     "metric": "FNR@FPR@0.05", "n_defective": 54, "n_good": 41, "note": "image-level FPR target 0.05",
     "scope": "pooled"},
    {"metric": "recall@pixel-FPR0.05/size4-inf", "n_defective": 11, "n_good": 7, "n_regions": 0,
     "note": "no region in this group; descriptive only", "scope": "Casting_class1"}
  ],
  "run_id": "baseline392-20260101T000000Z-l4-small", "schema_version": 1, "split_hash": "bbbb..."
}
```
