# Model card: Dinomaly2 on HSS-IAD Casting 1-3 (baseline 392 px, R0-644, K1, K2b A2m)

Labels: [P] published by the Dinomaly2 / HSS-IAD authors, [M] our measurement, [H] hypothesis or
judgement, [A] assumption. Every metric below is [M], on the **dev** split, from **one training
seed** per run. They are measurements, not a usable inspection model.

Sections "Model" to "Inference cost" describe the 392 px baseline (#20); "Results" covers
all five model steps (R0-392, R0-644, K1, K2 A0, K2 A2m). The 1022 px cells of round 0 were not trained (owner decision on
cost and time, plan section 14, 2026-11-27); the selection rule of plan 7.6 is therefore not
applied in round 0. All rows side by side: `reports/leaderboard.md`.

## Purpose and use

- Non-commercial research and portfolio project: unsupervised anomaly detection and localization of
  very small surface defects on cast parts, measured under a frozen protocol (`_docs/plan.md`).
- Personal project. No DENSO data, no DENSO process and no assumptions about any factory are used.
- Not for production, inspection decisions or any commercial use. There is no OK / NG decision:
  the three-state decision was dropped from the MVP (plan section 14, 2026-11-28).

## Model

| item | value |
|---|---|
| Method | Dinomaly2 (upstream `guojiajeremy/Dinomaly2`, git submodule pinned to `d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17`, code not edited) |
| Encoder | DINOv2 ViT-S/14 with registers (`dinov2reg_vit_small_14`), frozen, ImageNet-pretrained weights from Meta |
| Setting | one multi-class model for Casting_class1, Casting_class2 and Casting_class3, trained on good images only |
| Input | 392 x 392 px, whole image resized (Pillow bicubic), ImageNet mean/std |
| Anomaly map | upstream post-processing: bilinear to 256 x 256, then 5 x 5 Gaussian blur (sigma 4) |
| Image scores | three aggregations of the 256 x 256 map, in config order: `top_1pct`, `top_0.1pct`, `max` (mean of the top k pixels) |
| Checkpoint | **not published.** It stays on a private Modal Volume (149436059 bytes, sha256 `d2addd9a6ad77d2581550527db2f5a0c44999d48b3e002053ae2bf2852907cc0`) |

## Data

HSS-IAD (Wang et al., ICME 2025, arXiv:2504.12689), subsets `Casting_class1..3` only. Used
non-commercially with attribution; the dataset is not in this repository.

| set | images | source of the count |
|---|---|---|
| train (good only) | 2023: class1 440, class2 1242, class3 341 | `reports/archive/baseline_392/report.md` [M] |
| dev | 95: 41 good, 54 defective (class1 7 / 11, class2 23 / 29, class3 11 / 14) | `split.json`, metric CSVs [M] |
| holdout | 65: 28 good, 37 defective; **never opened** in this work (0 holdout opens logged) | `split.json` |

The dev/holdout split is 60/40, stratified by class x (good/defective), `split.seed` 42, with
near-duplicate groups on one side. Pixel metrics use the 256 x 256 grid. The native dev masks hold
625 ground-truth regions, of which 1 disappears when each region is resized alone to 256 (plan
section 14, 2026-11-25; `reports/mask_loss/report.md`). The score-cell tables label regions on the
256-grid masks and count 623 (column `n_regions`); the extra difference of one region is not
analysed here ([H]: two regions merge after resizing).

## Provenance

| item | value |
|---|---|
| run-id | `baseline392-20261125T200809Z-l4-small` |
| inference attempt used | 1 (attempt 2 was a run-to-run check: largest score difference 0.0) |
| frozen config `configs/round0.yaml`, sha256 | `fe2b1e76505ff71b118fee246040cb3b6ff95cb4870cd5d3b43e1b5eed994529` |
| `split.json` document sha256 | `f3047971aa9a1e478bc2c75253d079a7fa61dd47952604728c95a880187c3caf` |
| project commit, training / inference | `2602ff36dc8c2b45548763c9c3b49d046198b17c` / `147165f9e395fb649e2831bdd7d439b8662b31b5` (both clean) |
| MLflow run, training (private store) | `0548b2c29d0148feac2e2a8738f771fc` |

## Seeds

| seed | value | used for |
|---|---|---|
| training seed | 9 | the one training run (job argument; not part of the config hash) |
| `split.seed` | 42 | the dev/holdout split only |
| bootstrap seed | 0 | every 95% CI (2000 replicates, percentile, stratified good / defective) |

One training seed means there is **no estimate of run-to-run training variance**.

## Training recipe and every deviation

Training: 10000 steps, batch 16, L4 GPU, fp32, 1.19 GPU-hours [M]; loss 0.9767 at step 1 and
0.0152 at step 10000 [M]. Differences from the pinned repo [P] and paper (arXiv 2510.17611v2) [P]:

| setting | published | used here |
|---|---|---|
| training length | 40000 steps (`--total_iters`) | 10000 steps (owner decision, plan section 14) |
| learning-rate schedule | repo: 100-step warm-up, then constant; paper: cosine to 2e-4 | as the repo (constant): a deviation from the paper |
| preprocessing | `Resize(448)` + `CenterCrop(392)` | whole image resized to 392 px, bicubic, no crop, no augmentation |
| training data | one model per dataset | one multi-class model for the three Casting classes |
| seed | `setup_seed(1)` hard-coded | 9 (per-run parameter), same cuDNN flags |
| `CUDA_LAUNCH_BLOCKING` | set to 1 | not set |
| GPU / allocator | RTX 3090/4090/5090 | NVIDIA L4, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| environment | Python 3.10, numpy 2.4.4 | Python 3.12.6, numpy 2.5.5 (torch 2.9.0+cu128 as upstream) |
| evaluation in the loop | upstream metrics every 5000 steps | none; all metrics from one project module (`src/project1/core/metrics/`) |
| image score | top 1% only | three aggregations, all reported |
| upstream status | README: "Preview version ... some config is not exactly as in the paper." | upstream defaults are themselves unverified against the paper [A] |

The full list (26 rows, with file and line references) is section 6 of
`reports/archive/baseline_392/report.md`.

## Inference cost: definition and values [M]

- **Latency:** median over the 95 dev images of the per-image time, batch 1, after one un-timed
  warm-up call, from "image tensor on the GPU" to "image scores on the CPU" (forward pass, map,
  post-processing and the three scores). File reading and the device-to-host copy of the map are
  not timed. GPU: NVIDIA L4.
- **Peak VRAM:** `torch.cuda` peak allocated memory from the first inference call on (reserved
  memory is higher).

| item | value |
|---|---|
| median latency per image | 19.5 ms (attempt 1); 19.0 ms (attempt 2) |
| peak VRAM (allocated) | 0.193 GiB (197.7 MiB); reserved 218 MiB |

## Results [M]

All runs side by side, with every number traced to its source file: **`reports/leaderboard.md`**
(`uv run p1 leaderboard`). Reported metrics (owner decision 2026-11-28, plan section 14): I-AUROC
(image level, three aggregations), AU-PRO@0.30 (pixel level, region overlap up to a pixel FPR of
30%) and the recall of ground-truth regions smaller than one 392 px patch at a pixel FPR of 5%.
The raw tables (`reports/score_cell/`, `reports/compare/`, `reports/k2b/phase_c_metrics.csv`) also
hold the frozen protocol's other co-primary metrics.

Dev, pooled over the three classes, seed 9, `estimate [95% CI]`:

| step | what changed | I-AUROC top_1pct | AU-PRO@0.30 | recall < 1 patch @ pixel-FPR 5% | latency ms (L4) |
|---|---|---|---|---|---|
| R0-392 | baseline: ViT-S, 392 px | 0.6631 [0.5515, 0.7846] | 0.5175 [0.4416, 0.5981] | 0.4386 [0.2151, 0.6099] | 19.5 |
| R0-644 | input 644 px | 0.6134 [0.4937, 0.7349] | 0.5711 [0.4997, 0.6473] | 0.4795 [0.3021, 0.6347] | 44.8 |
| K1 | encoder ViT-B | 0.6396 [0.5253, 0.7611] | 0.6186 [0.5445, 0.6941] | 0.5630 [0.3658, 0.6889] | 128.6 |
| K2 A0 | K1 checkpoint, shallow-layer map, no blur | 0.6549 [0.5329, 0.7742] | 0.7121 [0.6593, 0.7674] | 0.7038 [0.6165, 0.7939] | 125.3 |
| K2 A2m | trained on native 518 px crops, 9 tiles | 0.6649 [0.5524, 0.7823] | 0.7978 [0.7490, 0.8441] | 0.8625 [0.7907, 0.9162] | 710.6 |

What the numbers say:

- **Localization improved at every step** on dev: each paired AU-PRO@0.30 difference against the
  step before excludes 0 (leaderboard, "Paired differences"). Small-region recall rose from 0.44
  to 0.86.
- **Image-level detection did not improve in a measurable way:** I-AUROC stays at 0.61-0.67 for the
  `top_1pct` score, with paired intervals that include 0, except K2 A0 vs K1 with `top_0.1pct` and
  `max`. The cause seen in the error analysis: three good class 3 images score above every
  defective image (border and bore responses), and 611 of 623 defects are smaller than one patch.
- **K2 is post-hoc on dev.** Its map post-processing (S1, no blur) and its arm were chosen on the
  same 95 dev images that score it, so its rows are optimistic. Three training seeds of A2m are in
  `reports/k2b/phase_c_seeds.json`.
- **Cost of the gain:** A2m needs 9 tiles per image, 0.71 s per image on L4 against 0.13 s for K1.

How each round was decided (registrations and verdicts, unchanged): plan section 14 (K1, rows of
2026-11-26 and 2026-11-27) and `_docs/kaizen/k2b.md`, `reports/k2b/phase_c.md` (K2).

## Limitations

- One seed per run, dev split only (95 images). 392 and 644 px were trained; the 1022 px cells
  were not run (owner decision 2026-11-27). The holdout evaluation has not been done.
- Wide confidence intervals; per-class numbers rest on 18 to 52 images and are descriptive only.
- Not usable for decisions: no OK / REVIEW / NG threshold exists (dropped, plan section 14,
  2026-11-28), and for the baseline the top three dev scores (first aggregation) are good images.
- Almost all defects are tiny: 611 of the 623 dev regions are smaller than one 392 px patch
  (about 9.14 px on the 256 grid); 10 are 1-2 patches, 2 are 2-4 patches, none larger.
- Latency and VRAM were measured on one GPU type (L4) with batch 1; they do not transfer to other
  hardware. Training GPUs differ between runs (L4, L40S, H100/H200), which does not change the
  recipe but makes training time and cost not comparable across runs.
- Upstream is a preview release; its defaults may differ from the paper.
- The checkpoint is not published, so the numbers can be reproduced only by retraining
  (`reports/archive/baseline_392/report.md`, section 10).
