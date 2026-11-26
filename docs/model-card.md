# Model card: Dinomaly2 baseline at 392 px on HSS-IAD Casting 1-3

Labels: [P] published by the Dinomaly2 / HSS-IAD authors, [M] our measurement, [H] hypothesis or
judgement, [A] assumption. Every metric below is [M], on the **dev** split, from **one training
seed**. It is a baseline measurement, not a usable inspection model.

## Purpose and use

- Non-commercial research and portfolio project: unsupervised anomaly detection and localization of
  very small surface defects on cast parts, measured under a frozen protocol (`_docs/plan.md`).
- Personal project. No DENSO data, no DENSO process and no assumptions about any factory are used.
- Not for production, inspection decisions or any commercial use. There is no OK / NG decision: no
  threshold has been calibrated.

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
| train (good only) | 2023: class1 440, class2 1242, class3 341 | `reports/baseline_392/report.md` [M] |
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
| evaluation in the loop | upstream metrics every 5000 steps | none; all metrics from one project module (`src/project1/metrics/`) |
| image score | top 1% only | three aggregations, all reported |
| upstream status | README: "Preview version ... some config is not exactly as in the paper." | upstream defaults are themselves unverified against the paper [A] |

The full list (26 rows, with file and line references) is section 6 of
`reports/baseline_392/report.md`.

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

Dev split, pooled over the three classes, one seed. Cells are `estimate [95% CI]`, 2000 bootstrap
replicates. The four co-primary metrics have equal rank; FNR is at an image-level FPR target of 5%
(achieved FPR 2 of 41 good images = 0.0488 for every aggregation). Source:
`reports/score_cell/baseline392-20261125T200809Z-l4-small/<aggregation>.csv`.

| metric (pooled, dev) | top_1pct (first in config) | top_0.1pct | max |
|---|---|---|---|
| I-AUROC | 0.6631 [0.5515, 0.7846] | 0.6626 [0.5488, 0.7782] | 0.6685 [0.5560, 0.7809] |
| AU-PRO@0.05 | 0.1347 [0.0806, 0.2081] | 0.1347 [0.0806, 0.2081] | 0.1347 [0.0806, 0.2081] |
| AU-PRO@0.30 | 0.5175 [0.4416, 0.5981] | 0.5175 [0.4416, 0.5981] | 0.5175 [0.4416, 0.5981] |
| FNR@FPR@0.05 | 1.0000 [0.7222, 1.0000] | 1.0000 [0.6477, 1.0000] | 1.0000 [0.6296, 1.0000] |

- AU-PRO does not depend on the image aggregation (it uses the map), hence identical columns.
- **FNR at FPR 5% is 1.0 for every aggregation:** at the score that keeps the false-positive rate
  of good images at or below 5%, no defective dev image is flagged.
- The gate of plan section 14 (2026-11-26) is **PASS** (`reports/score_cell/report.md`). The gate
  is a minimum check that the pipeline is better than chance; it does **not** mean the model is
  usable.
- Per-class numbers, P-AP and recall by defect size are in `reports/score_cell/report.md`
  (descriptive or secondary only).

## Limitations

- One seed, one resolution (392 px), dev split only (95 images). The 644 / 1022 px runs and the
  holdout evaluation have not been done.
- Wide confidence intervals; per-class numbers rest on 18 to 52 images and are descriptive only.
- Not usable for decisions: FNR at FPR 5% is 1.0, and the top three dev scores (first aggregation)
  are good images.
- Almost all defects are tiny: 611 of the 623 dev regions are smaller than one 392 px patch
  (about 9.14 px on the 256 grid); 10 are 1-2 patches, 2 are 2-4 patches, none larger.
- Latency and VRAM were measured on one GPU type (L4) with batch 1; they do not transfer to other
  hardware.
- Upstream is a preview release; its defaults may differ from the paper.
- The checkpoint is not published, so the numbers can be reproduced only by retraining
  (`reports/baseline_392/report.md`, section 10).
