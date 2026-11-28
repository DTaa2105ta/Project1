# Model card: Dinomaly2 on HSS-IAD Casting 1-3 (baseline 392 px, R0-644, K1, K2b A2m)

Labels: [P] published by the Dinomaly2 / HSS-IAD authors, [M] our measurement, [H] hypothesis or
judgement, [A] assumption. Every metric below is [M], on the **dev** split, from **one training
seed** per run. They are measurements, not a usable inspection model.

Three trained runs are described. Sections "Model" to "Results" describe the 392 px baseline
(#20); the section "Runs at 644 px: R0-644 and K1" adds the round-0 644 px cell (R0-644) and
the first kaizen round (K1). The 1022 px cells of round 0 were not trained (owner decision on
cost and time, plan section 14, 2026-11-27); the selection rule of plan 7.6 is therefore not
applied in round 0. All rows side by side: `reports/leaderboard.md`.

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

## Runs at 644 px: R0-644 and K1 [M]

Registered in plan section 14 (2026-11-26) before any of their metrics existed. Same recipe as the
baseline (10000 steps, batch 16, seed 9, same deviations as above) except the rows below. Inference
of both on an NVIDIA L4 (attempt 1, 0 holdout opens), so latency is comparable with the baseline.

| item | R0-644 (round 0, 644 px cell) | K1 (kaizen 1) |
|---|---|---|
| run-id | `r0s644-20261126T135424Z-l40s-small` | `k1b644-20261126T141828Z-h100-base` |
| encoder | ViT-S/14 reg (`dinov2reg_vit_small_14`) | ViT-B/14 reg (`dinov2reg_vit_base_14`) |
| input | 644 x 644 px | 644 x 644 px |
| training GPU | L40S (the only difference from #23, registered) | requested H100; the container reported `NVIDIA H200` |
| training, GPU-hours / loss step 1 -> 10000 | 1.17 / 1.0405 -> 0.0133 | 1.57 / 1.0378 -> 0.0165 |
| train cost, in container / upper bound (USD) | 2.66 / 2.67 | 6.71 / 6.74 |
| checkpoint (not published) | 149436059 bytes, sha256 `0d4fb80b83efb1e95dd06548f9fc76ddf30aaf6f6433614f4f4d28f9fbe02d9f` | 586618523 bytes, sha256 `601658f2d5c786d77ebb6490f1c50a2f2eeb00f9ceb218fcc9c6374514e01b22` |
| project commit, training / inference | `9adf5e3cc9c268b795d89a79d6b78a7dd8b35e18` / `c14f567eb6d5cf6484ec7db8619c82afd55c2c3d` (clean) | same |
| MLflow run, training / inference (private store) | `37332262078a4ecd88a11519595d7bfc` / `ed78340e2a7840af8f2cce5e78311563` | `1ebdd68e367b4d2287408a89c994b3a9` / `078206a3cbd74db6a23834e9ad2578ba` |
| median latency per image (L4, batch 1) / peak VRAM allocated | 44.8 ms / 0.395 GiB | 128.6 ms / 1.040 GiB |

Dev, pooled, `estimate [95% CI]` (sources: `reports/score_cell/<run-id>/<aggregation>.csv`):

| run | aggregation | I-AUROC | AU-PRO@0.05 | AU-PRO@0.30 | FNR@FPR@0.05 |
|---|---|---|---|---|---|
| R0-644 | top_1pct | 0.6134 [0.4937, 0.7349] | 0.1843 [0.1172, 0.2642] | 0.5711 [0.4997, 0.6473] | 0.9630 [0.8148, 1.0000] |
| R0-644 | top_0.1pct | 0.6319 [0.5162, 0.7525] | 0.1843 [0.1172, 0.2642] | 0.5711 [0.4997, 0.6473] | 1.0000 [0.7963, 1.0000] |
| R0-644 | max | 0.6405 [0.5253, 0.7570] | 0.1843 [0.1172, 0.2642] | 0.5711 [0.4997, 0.6473] | 1.0000 [0.7963, 1.0000] |
| K1 | top_1pct | 0.6396 [0.5253, 0.7611] | 0.2484 [0.1627, 0.3430] | 0.6186 [0.5445, 0.6941] | 1.0000 [0.8704, 1.0000] |
| K1 | top_0.1pct | 0.6387 [0.5221, 0.7620] | 0.2484 [0.1627, 0.3430] | 0.6186 [0.5445, 0.6941] | 1.0000 [0.8519, 1.0000] |
| K1 | max | 0.6612 [0.5393, 0.7850] | 0.2484 [0.1627, 0.3430] | 0.6186 [0.5445, 0.6941] | 1.0000 [0.7963, 1.0000] |

### K1 conclusion (as registered)

The K1 registration (plan section 14, 2026-11-26) defines success as: *the 95% confidence interval
of the paired difference (K1 - R0-644, same dev images) excludes 0 on at least one of the two
target metrics (I-AUROC and AU-PRO@0.05, pooled), and no co-primary metric has a difference
interval lying entirely below 0.*

By that definition **the K1 criterion is met on dev**: AU-PRO@0.05, K1 - R0-644 = 0.0641
[0.0297, 0.1012], the interval excludes 0; no co-primary metric has a difference interval lying
entirely below 0 (AU-PRO@0.30: 0.0474 [0.0232, 0.0772]; FNR@FPR@0.05 includes 0 for all three
aggregations). **I-AUROC, the other target metric, has no interval excluding 0**: top_1pct 0.0262
[-0.0352, 0.0935], top_0.1pct 0.0068 [-0.0696, 0.0845], max 0.0208 [-0.0650, 0.1030].
**No multiple-comparison correction was applied** (two target metrics, as registered). The backbone
was assessed on dev, so the dev result is optimistic; one training seed; the holdout stays closed
until #37. K1 does not replace the round-0 table. Source:
`reports/compare/k1b644-20261126T141828Z-h100-base__vs__r0s644-20261126T135424Z-l40s-small.json`
(2000 paired replicates, seed 0).

## Kaizen 2 (K2b): A2m, native 518 px crops [M], post-hoc on dev

**Post-hoc on dev.** The round was registered after the K1 dev results were seen
(`_docs/kaizen/k2b.md`, section 0). Its map post-processing, **S1 only (encoder layers 2-5 group),
sigma 0, was chosen on the same 95 dev images that score every row** (phase B,
`_docs/kaizen/k2b_frozen.md`). Owner Amendment 2 (2026-11-28) made the arms multi-class, set A0 =
K1, and capped phase C at $15. Source of every number: `reports/k2b/phase_c_metrics.csv`. Each
value is printed next to the CSV cell (`estimate, ci_lower, ci_upper`). Report:
`reports/k2b/phase_c.md`.

| item | A0 (reference arm) | A2m (kept arm) |
|---|---|---|
| run-id | `k1b644-20261126T141828Z-h100-base` (K1) | `k2ba2m518-20261127T190623Z-l40s-base` |
| training input | whole image resized to 644 px (46 x 46 tokens) | native 518 x 518 crops, no resize (37 x 37 tokens), origins uniform |
| training GPU / cost (container, upper) | H100 (container: H200) / $6.71, $6.74 | L40S (the only deviation from K1's recipe) / $3.821, $4.141 |
| inference | one 644 px pass | 9 tiles of 518 px, stride 259, mean over covering tiles; 0.711 s per image on L4, 2.74 GiB (A0: 0.125 s, 1.07 GiB) |
| map post-processing | S1 only, sigma 0 (frozen) | same |
| code flag | none (default path; K1 parity re-run max abs score diff 0.0) | `P1_CROP=518` (default off) |
| checkpoint sha256 (not published) | `601658f2...` | `dae255ee8bd3c5e7dcbbbd6ec110f8ae41dfed49ba9e822f129bb27feb6d0704` |

| metric (pooled dev) | A0 | A2m | A2m - A0 (paired) |
|---|---|---|---|
| AU-PRO@0.05 | 0.3422 [0.2858, 0.4080] (CSV 0.342229, 0.285820, 0.407967) | 0.4278 [0.3584, 0.5089] (CSV 0.427754, 0.358414, 0.508920) | +0.0855 [0.0372, 0.1395] (CSV 0.085525, 0.037219, 0.139513) |
| AU-PRO@0.30 | 0.7121 [0.6593, 0.7674] (CSV 0.712094, 0.659305, 0.767412) | 0.7978 [0.7490, 0.8441] (CSV 0.797764, 0.748992, 0.844085) | +0.0857 [0.0559, 0.1159] (CSV 0.085670, 0.055885, 0.115926) |
| I-AUROC top_1pct | 0.6549 [0.5329, 0.7742] (CSV 0.654923, 0.532949, 0.774176) | 0.6649 [0.5524, 0.7823] (CSV 0.664860, 0.552383, 0.782328) | +0.0099 [-0.0795, 0.1012] (CSV 0.009937, -0.079494, 0.101197) |
| I-AUROC max | 0.7579 [0.6459, 0.8663] (CSV 0.757904, 0.645879, 0.866317) | 0.6969 [0.5880, 0.8062] (CSV 0.696929, 0.588031, 0.806244) | -0.0610 [-0.1635, 0.0330] (CSV -0.060976, -0.163528, 0.032972) |
| FNR@FPR@0.05 top_1pct | 0.9815 [0.7963, 1.0000] (CSV 0.981481, 0.796296, 1.000000) | 0.9630 [0.7778, 1.0000] (CSV 0.962963, 0.777778, 1.000000) | -0.0185 [-0.1671, 0.0741] (CSV -0.018519, -0.167130, 0.074074) |
| P-AP (200 replicates) | 0.0579 [0.0369, 0.0996] (CSV 0.057936, 0.036885, 0.099578) | 0.0641 [0.0463, 0.0914] (CSV 0.064135, 0.046309, 0.091396) | +0.0062 [-0.0137, 0.0242] (CSV 0.006199, -0.013672, 0.024202) |
| region recall, <1 patch, pixel FPR 5% (611 regions) | 0.7038 (CSV 0.703764) | 0.8625 (CSV 0.862520) | +0.1588 [0.0876, 0.2285] (CSV 0.158756, 0.087610, 0.228478) |

**Selection rule (k2b.md section 4, applied verbatim): A2m is kept.** The AU-PRO@0.05 paired CI
excludes 0 on the positive side, and no material regression shows in I-AUROC, AU-PRO@0.30 or
FNR at any of the three poolings. No multiplicity correction, as registered. The other poolings
and the recall groups (size, width, region type) are in `reports/k2b/phase_c.md`. The other two
seeds of A2m (10, 11) give AU-PRO@0.05 0.4572 and 0.4059 (three-seed mean 0.4303, sd 0.0257;
`reports/k2b/phase_c_seeds.json`); A0 has one seed. Per class (descriptive), A2m AU-PRO@0.05 is
class1 0.3759, class2 0.4891, class3 0.3550. Image-level detection stays weak: FNR@FPR5% is
0.91-1.00, so A2m is still not an inspection model. A1m (1022 px, SDPA attention) was not trained:
projected $17.80 on H100 against the $15 cap, and CUDA OOM at batch 16 on L40S.

## Limitations

- One seed per run, dev split only (95 images). 392 and 644 px were trained; the 1022 px cells
  were not run (owner decision 2026-11-27). The holdout evaluation has not been done.
- Wide confidence intervals; per-class numbers rest on 18 to 52 images and are descriptive only.
- Not usable for decisions: FNR at FPR 5% is between 0.96 and 1.00 for every run and aggregation,
  and for the baseline the top three dev scores (first aggregation) are good images.
- Almost all defects are tiny: 611 of the 623 dev regions are smaller than one 392 px patch
  (about 9.14 px on the 256 grid); 10 are 1-2 patches, 2 are 2-4 patches, none larger.
- Latency and VRAM were measured on one GPU type (L4) with batch 1; they do not transfer to other
  hardware. Training GPUs differ between runs (L4, L40S, H100/H200), which does not change the
  recipe but makes training time and cost not comparable across runs.
- Upstream is a preview release; its defaults may differ from the paper.
- The checkpoint is not published, so the numbers can be reproduced only by retraining
  (`reports/archive/baseline_392/report.md`, section 10).
