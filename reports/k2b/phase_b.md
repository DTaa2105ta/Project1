# K2b phase B: per-group re-inference of K1, post-processing sweep, freeze

Branch `k2b`. Dev images only (95: 41 good, 54 defective). No training, no holdout open (the
job's access-log count is 0). Labels: [M] our measurement, [A] assumption, [H] hypothesis.
**Post-hoc on dev** (`_docs/kaizen/k2b.md` section 0): every number below is optimistic for dev.

Commits on `k2b` in this phase:

| step | commit | time |
|---|---|---|
| Amendment 1 to `k2b.md` (before any phase B result) | `bc770c62e9dfad7256cc6e0497cebbdf0908c7eb` | 2026-11-28T00:17:58+07:00 |
| adapter `infer_group_maps` + job `modal_jobs/infer_groups.py` | `8324cba` | before the launch |
| `_docs/kaizen/k2b_frozen.md` (S1, sigma 0) | `9659b0725c17e393174b03c759adb229fd25e3fc` | 2026-11-28T01:13:19+07:00 |

Reproduce: `uv run modal run modal_jobs/infer_groups.py --run-id k1b644-20261126T141828Z-h100-base`
(GPU), then `uv run python -m project1.analysis.k2b_phase_b --attempt 3 --panels` (CPU, about
21 min; numbers in `reports/k2b/phase_b_results.json`).

## 1. Re-inference and parity

- New attempt **`outputs/k1b644-20261126T141828Z-h100-base/attempt-3`** on `project1-runs`.
  Attempts 1 and 2 are untouched: `next_attempt`, and the contract writer refuses existing files.
  The forward pass is `adapter.infer_group_maps`: the adapter's `built.model` forward and the
  upstream `cal_anomaly_maps`, with no model code re-written. Besides the four contract files
  (default 256 map, scores), the attempt stores `group_maps.npy`, float32 (95, 3, 46, 46):
  S1 (group `[0,1,2,3]`), S2 (group `[4,5,6,7]`) and the combined map at the 46 x 46 token grid.
  The combined map equals the mean of S1 and S2 exactly (max |diff| 0.0).
- **Parity of image scores** against the existing K1 `scores.json`, max |diff| per aggregation
  (`RUN_TOLERANCE` = 1e-5):

| against | top 1% | top 0.1% | max | within tolerance |
|---|---|---|---|---|
| attempt-1 | 0.0 | 0.0 | 0.0 | yes |
| attempt-2 | 0.0 | 0.0 | 0.0 | yes |

- **Offline reproduction** (numpy, `project1.analysis.k2b_sweep`) of the stored default maps
  from the token-grid maps (bilinear up to 644 with `align_corners=True`, mean, bilinear to 256
  with `align_corners=False`, upstream 5 x 5 sigma-4 kernel with zero padding): max |map diff|
  9.7e-8. Max |score diff| is 6.4e-9 / 1.6e-8 / 2.6e-8 (top 1% / top 0.1% / max), all within
  `RUN_TOLERANCE`. The sweep cells therefore use the same map path as the model's.
- **Cost:** projected $0.115 [H], from the longest earlier K1 inference launch (372 s). Actual:
  45 s of work in the container (L4, peak 1.07 GiB allocated, median 0.125 s per image; $0.014
  at the L4 price in the attempt metadata). The launch's upper bound from local wall time,
  including image start and queueing, is 792 s = 0.220 GPU-h = **$0.245**. Cap: $3.00. Launch
  record: `reports/k2b/results/k1b644-20261126T141828Z-h100-base.groups-launch-1.json`.

## 2. Offline sweep: every combination

Grid: 16 (fusion, sigma) map variants x 3 poolings = 48 cells, plus the reference row "K1
default", which is the stored attempt-3 maps (Amendment 1 (b)). Pooling changes only I-AUROC and
FNR, so each row carries the three poolings side by side. The pixel thresholds are recomputed
per row from the dev good pixels at pixel FPR 5% and 1%. Region denominators: **623** regions on
the 256 grid in 54 defective images, in every row. 254 are stamped discs, 116 scratch-like and
253 other (native counts 255 / 117 / 253: the one native region lost at 256 is a scratch, and
two stamped discs in class2 `2022-02-23_16_06_32_056-2_2_1` merge into one grid disc region). 196 regions are narrower
than half a 644 patch (11.13 native px). Recall by size uses the round-0 groups (patches of
392 px on the 256 grid). Width buckets are native px from the phase A table; no grid region
falls in [0,4) or >= 64.

### T1 co-primary + P-AP, every cell

| cell (fusion, sigma patch) | AU-PRO@0.05 | AU-PRO@0.30 | P-AP | I-AUROC top1% / top0.1% / max | FNR@FPR5% top1% / top0.1% / max |
|---|---|---|---|---|---|
| K1 default (mean, upstream 5x5 s4, zero pad) | 0.2484 | 0.6186 | 0.0234 | 0.6396 / 0.6387 / 0.6612 | 1.0000 / 1.0000 / 1.0000 |
| mean, 0 | 0.2713 | 0.6377 | 0.0256 | 0.6414 / 0.6463 / 0.6893 | 1.0000 / 1.0000 / 1.0000 |
| mean, 0.25 | 0.2458 | 0.6204 | 0.0228 | 0.6301 / 0.6301 / 0.6572 | 1.0000 / 1.0000 / 1.0000 |
| mean, 0.5 | 0.1820 | 0.5695 | 0.0169 | 0.6084 / 0.5989 / 0.6179 | 1.0000 / 1.0000 / 1.0000 |
| mean, 1 | 0.0861 | 0.4538 | 0.0091 | 0.5822 / 0.5628 / 0.5619 | 1.0000 / 1.0000 / 1.0000 |
| max, 0 | 0.1710 | 0.5419 | 0.0140 | 0.5547 / 0.5483 / 0.5781 | 1.0000 / 1.0000 / 1.0000 |
| max, 0.25 | 0.1499 | 0.5255 | 0.0129 | 0.5452 / 0.5321 / 0.5601 | 1.0000 / 1.0000 / 1.0000 |
| max, 0.5 | 0.1074 | 0.4772 | 0.0103 | 0.5330 / 0.5136 / 0.5321 | 1.0000 / 1.0000 / 1.0000 |
| max, 1 | 0.0503 | 0.3727 | 0.0065 | 0.5262 / 0.5077 / 0.5158 | 1.0000 / 1.0000 / 1.0000 |
| S1, 0 | 0.3422 | 0.7121 | 0.0579 | 0.6549 / 0.7204 / 0.7579 | 0.9815 / 1.0000 / 1.0000 |
| S1, 0.25 | 0.3238 | 0.6972 | 0.0520 | 0.6391 / 0.6983 / 0.7258 | 0.9815 / 0.9815 / 1.0000 |
| S1, 0.5 | 0.2711 | 0.6516 | 0.0363 | 0.6111 / 0.6481 / 0.6716 | 0.9815 / 0.9815 / 0.9815 |
| S1, 1 | 0.1625 | 0.5507 | 0.0149 | 0.5673 / 0.5790 / 0.5872 | 0.9815 / 0.9815 / 0.9815 |
| S2, 0 | 0.1710 | 0.5419 | 0.0140 | 0.5547 / 0.5483 / 0.5781 | 1.0000 / 1.0000 / 1.0000 |
| S2, 0.25 | 0.1499 | 0.5255 | 0.0129 | 0.5452 / 0.5321 / 0.5601 | 1.0000 / 1.0000 / 1.0000 |
| S2, 0.5 | 0.1073 | 0.4772 | 0.0103 | 0.5330 / 0.5136 / 0.5321 | 1.0000 / 1.0000 / 1.0000 |
| S2, 1 | 0.0503 | 0.3727 | 0.0065 | 0.5262 / 0.5077 / 0.5158 | 1.0000 / 1.0000 / 1.0000 |

### T2-0.05 pixel threshold (dev good pixels) and region recall at pixel FPR 0.05

| cell | threshold | achieved pixel FPR | all | under 1/2 patch@644 | over | size <1 / 1-2 / 2-4 / >=4 patch@392 | width [4,8) / [8,16) / [16,32) / [32,64) px |
|---|---|---|---|---|---|---|---|
| K1 default (mean, upstream 5x5 s4, zero pad) | 0.03398 | 0.0500 | 356/623 | 104/196 | 252/427 | 344/611 / 10/10 / 2/2 / 0/0 | 2/3 / 197/456 / 133/140 / 24/24 |
| mean, 0 | 0.03450 | 0.0500 | 379/623 | 112/196 | 267/427 | 367/611 / 10/10 / 2/2 / 0/0 | 2/3 / 219/456 / 134/140 / 24/24 |
| mean, 0.25 | 0.03430 | 0.0500 | 355/623 | 105/196 | 250/427 | 343/611 / 10/10 / 2/2 / 0/0 | 2/3 / 197/456 / 132/140 / 24/24 |
| mean, 0.5 | 0.03391 | 0.0500 | 305/623 | 85/196 | 220/427 | 294/611 / 9/10 / 2/2 / 0/0 | 1/3 / 158/456 / 122/140 / 24/24 |
| mean, 1 | 0.03313 | 0.0500 | 190/623 | 51/196 | 139/427 | 179/611 / 9/10 / 2/2 / 0/0 | 1/3 / 98/456 / 69/140 / 22/24 |
| max, 0 | 0.04771 | 0.0500 | 321/623 | 85/196 | 236/427 | 310/611 / 9/10 / 2/2 / 0/0 | 1/3 / 169/456 / 127/140 / 24/24 |
| max, 0.25 | 0.04738 | 0.0500 | 299/623 | 80/196 | 219/427 | 288/611 / 9/10 / 2/2 / 0/0 | 1/3 / 157/456 / 117/140 / 24/24 |
| max, 0.5 | 0.04676 | 0.0500 | 230/623 | 59/196 | 171/427 | 219/611 / 9/10 / 2/2 / 0/0 | 1/3 / 115/456 / 90/140 / 24/24 |
| max, 1 | 0.04560 | 0.0500 | 135/623 | 38/196 | 97/427 | 127/611 / 7/10 / 1/2 / 0/0 | 1/3 / 76/456 / 41/140 / 17/24 |
| S1, 0 | 0.02363 | 0.0500 | 442/623 | 135/196 | 307/427 | 430/611 / 10/10 / 2/2 / 0/0 | 2/3 / 278/456 / 138/140 / 24/24 |
| S1, 0.25 | 0.02344 | 0.0500 | 405/623 | 122/196 | 283/427 | 393/611 / 10/10 / 2/2 / 0/0 | 2/3 / 243/456 / 136/140 / 24/24 |
| S1, 0.5 | 0.02307 | 0.0500 | 357/623 | 105/196 | 252/427 | 345/611 / 10/10 / 2/2 / 0/0 | 1/3 / 197/456 / 135/140 / 24/24 |
| S1, 1 | 0.02242 | 0.0500 | 255/623 | 67/196 | 188/427 | 244/611 / 9/10 / 2/2 / 0/0 | 1/3 / 129/456 / 102/140 / 23/24 |
| S2, 0 | 0.04771 | 0.0500 | 321/623 | 85/196 | 236/427 | 310/611 / 9/10 / 2/2 / 0/0 | 1/3 / 169/456 / 127/140 / 24/24 |
| S2, 0.25 | 0.04738 | 0.0500 | 299/623 | 80/196 | 219/427 | 288/611 / 9/10 / 2/2 / 0/0 | 1/3 / 157/456 / 117/140 / 24/24 |
| S2, 0.5 | 0.04676 | 0.0500 | 230/623 | 59/196 | 171/427 | 219/611 / 9/10 / 2/2 / 0/0 | 1/3 / 115/456 / 90/140 / 24/24 |
| S2, 1 | 0.04559 | 0.0500 | 135/623 | 38/196 | 97/427 | 127/611 / 7/10 / 1/2 / 0/0 | 1/3 / 76/456 / 41/140 / 17/24 |

### T2-0.01 pixel threshold (dev good pixels) and region recall at pixel FPR 0.01

| cell | threshold | achieved pixel FPR | all | under 1/2 patch@644 | over | size <1 / 1-2 / 2-4 / >=4 patch@392 | width [4,8) / [8,16) / [16,32) / [32,64) px |
|---|---|---|---|---|---|---|---|
| K1 default (mean, upstream 5x5 s4, zero pad) | 0.04579 | 0.0100 | 93/623 | 11/196 | 82/427 | 85/611 / 7/10 / 1/2 / 0/0 | 1/3 / 25/456 / 47/140 / 20/24 |
| mean, 0 | 0.04652 | 0.0100 | 142/623 | 24/196 | 118/427 | 134/611 / 7/10 / 1/2 / 0/0 | 1/3 / 47/456 / 73/140 / 21/24 |
| mean, 0.25 | 0.04619 | 0.0100 | 91/623 | 10/196 | 81/427 | 83/611 / 7/10 / 1/2 / 0/0 | 1/3 / 25/456 / 45/140 / 20/24 |
| mean, 0.5 | 0.04558 | 0.0100 | 39/623 | 4/196 | 35/427 | 31/611 / 7/10 / 1/2 / 0/0 | 0/3 / 10/456 / 14/140 / 15/24 |
| mean, 1 | 0.04474 | 0.0100 | 4/623 | 0/196 | 4/427 | 2/611 / 1/10 / 1/2 / 0/0 | 0/3 / 1/456 / 0/140 / 3/24 |
| max, 0 | 0.06810 | 0.0100 | 43/623 | 9/196 | 34/427 | 37/611 / 5/10 / 1/2 / 0/0 | 0/3 / 16/456 / 15/140 / 12/24 |
| max, 0.25 | 0.06762 | 0.0100 | 19/623 | 2/196 | 17/427 | 15/611 / 4/10 / 0/2 / 0/0 | 0/3 / 5/456 / 3/140 / 11/24 |
| max, 0.5 | 0.06683 | 0.0100 | 7/623 | 1/196 | 6/427 | 5/611 / 2/10 / 0/2 / 0/0 | 0/3 / 2/456 / 0/140 / 5/24 |
| max, 1 | 0.06581 | 0.0100 | 0/623 | 0/196 | 0/427 | 0/611 / 0/10 / 0/2 / 0/0 | 0/3 / 0/456 / 0/140 / 0/24 |
| S1, 0 | 0.02981 | 0.0100 | 241/623 | 55/196 | 186/427 | 229/611 / 10/10 / 2/2 / 0/0 | 1/3 / 95/456 / 121/140 / 24/24 |
| S1, 0.25 | 0.02939 | 0.0100 | 202/623 | 40/196 | 162/427 | 191/611 / 9/10 / 2/2 / 0/0 | 1/3 / 71/456 / 106/140 / 24/24 |
| S1, 0.5 | 0.02867 | 0.0100 | 143/623 | 23/196 | 120/427 | 132/611 / 9/10 / 2/2 / 0/0 | 1/3 / 44/456 / 75/140 / 23/24 |
| S1, 1 | 0.02734 | 0.0100 | 52/623 | 10/196 | 42/427 | 43/611 / 8/10 / 1/2 / 0/0 | 0/3 / 22/456 / 18/140 / 12/24 |
| S2, 0 | 0.06810 | 0.0100 | 43/623 | 9/196 | 34/427 | 37/611 / 5/10 / 1/2 / 0/0 | 0/3 / 16/456 / 15/140 / 12/24 |
| S2, 0.25 | 0.06762 | 0.0100 | 19/623 | 2/196 | 17/427 | 15/611 / 4/10 / 0/2 / 0/0 | 0/3 / 5/456 / 3/140 / 11/24 |
| S2, 0.5 | 0.06683 | 0.0100 | 7/623 | 1/196 | 6/427 | 5/611 / 2/10 / 0/2 / 0/0 | 0/3 / 2/456 / 0/140 / 5/24 |
| S2, 1 | 0.06581 | 0.0100 | 0/623 | 0/196 | 0/427 | 0/611 / 0/10 / 0/2 / 0/0 | 0/3 / 0/456 / 0/140 / 0/24 |

### T3 region type (scratch question): recall at pixel FPR 5% / 1%, sigma 0 fusions and K1 default

| cell | stamped disc (254) | scratch-like (116) | other (253) |
|---|---|---|---|
| K1 default (mean, upstream 5x5 s4, zero pad) | 88 / 14 | 68 / 6 | 200 / 73 |
| mean, 0 | 102 / 20 | 72 / 16 | 205 / 106 |
| max, 0 | 78 / 7 | 48 / 5 | 195 / 31 |
| S1, 0 | 137 / 37 | 87 / 37 | 218 / 167 |
| S2, 0 | 78 / 7 | 48 / 5 | 195 / 31 |

### T4 CIs: winner (S1, 0) vs K1 default, paired

| metric | aggregation | winner | K1 default | winner - default | CI excludes 0 |
|---|---|---|---|---|---|
| I-AUROC | top_1pct | 0.6549 [0.5329, 0.7742] | 0.6396 [0.5253, 0.7611] | 0.0154 [-0.0646, 0.0967] | no |
| I-AUROC | top_0.1pct | 0.7204 [0.6030, 0.8352] | 0.6387 [0.5221, 0.7620] | 0.0818 [0.0059, 0.1653] | yes |
| I-AUROC | max | 0.7579 [0.6459, 0.8663] | 0.6612 [0.5393, 0.7850] | 0.0967 [0.0117, 0.1883] | yes |
| FNR@FPR@0.05 | top_1pct | 0.9815 [0.7963, 1.0000] | 1.0000 [0.8704, 1.0000] | -0.0185 [-0.1111, 0.0926] | no |
| FNR@FPR@0.05 | top_0.1pct | 1.0000 [0.8148, 1.0000] | 1.0000 [0.8519, 1.0000] | 0.0000 [-0.0926, 0.0556] | no |
| FNR@FPR@0.05 | max | 1.0000 [0.6111, 1.0000] | 1.0000 [0.7963, 1.0000] | 0.0000 [-0.2778, 0.0926] | no |
| AU-PRO@0.05 | pixel | 0.3422 [0.2858, 0.4080] | 0.2484 [0.1627, 0.3430] | 0.0938 [0.0288, 0.1555] | yes |
| AU-PRO@0.30 | pixel | 0.7121 [0.6593, 0.7674] | 0.6186 [0.5445, 0.6941] | 0.0935 [0.0565, 0.1304] | yes |
| P-AP (200 replicates) | pixel | 0.0579 [0.0369, 0.0996] | 0.0234 [0.0146, 0.0437] | 0.0346 [0.0192, 0.0556] | yes |
| region recall all | pixel FPR 0.05 | 0.7095 [0.6221, 0.7988] | 0.5714 [0.3743, 0.6966] | 0.1380 [0.0660, 0.2727] | yes |
| region recall half_patch_644:under | pixel FPR 0.05 | 0.6888 [0.5903, 0.8060] | 0.5306 [0.2688, 0.6506] | 0.1582 [0.1044, 0.3636] | yes |
| region recall half_patch_644:over | pixel FPR 0.05 | 0.7190 [0.6239, 0.8073] | 0.5902 [0.4215, 0.7273] | 0.1288 [0.0400, 0.2369] | yes |
| region recall type:stamped disc | pixel FPR 0.05 | 0.5394 [0.4000, 0.6782] | 0.3465 [0.1631, 0.5440] | 0.1929 [0.0600, 0.3132] | yes |
| region recall type:scratch-like | pixel FPR 0.05 | 0.7500 [0.6351, 0.8633] | 0.5862 [0.2956, 0.7334] | 0.1638 [0.0887, 0.4000] | yes |
| region recall type:other | pixel FPR 0.05 | 0.8617 [0.8019, 0.9217] | 0.7905 [0.6250, 0.8594] | 0.0711 [0.0315, 0.2101] | yes |
| region recall all | pixel FPR 0.01 | 0.3868 [0.2981, 0.4965] | 0.1493 [0.0260, 0.4502] | 0.2376 [0.0191, 0.3215] | yes |
| region recall half_patch_644:under | pixel FPR 0.01 | 0.2806 [0.1717, 0.4460] | 0.0561 [0.0000, 0.3676] | 0.2245 [0.0214, 0.2976] | yes |
| region recall half_patch_644:over | pixel FPR 0.01 | 0.4356 [0.3474, 0.5313] | 0.1920 [0.0372, 0.4986] | 0.2436 [0.0048, 0.3590] | yes |
| region recall type:stamped disc | pixel FPR 0.01 | 0.1457 [0.0753, 0.2573] | 0.0551 [0.0038, 0.2443] | 0.0906 [-0.0263, 0.1512] | no |
| region recall type:scratch-like | pixel FPR 0.01 | 0.3190 [0.1752, 0.5042] | 0.0517 [0.0000, 0.4136] | 0.2672 [0.0088, 0.3644] | yes |
| region recall type:other | pixel FPR 0.01 | 0.6601 [0.5560, 0.7609] | 0.2885 [0.0538, 0.7021] | 0.3715 [0.0316, 0.5564] | yes |

Notes on the CIs. The CIs are percentile bootstrap, stratified good/defective, seed 0 and paired
on the same images, with 2000 replicates; P-AP uses **200 replicates**, the reduced count of plan
section 14 (2026-11-25). That row tied the 200 to a 1024 evaluation grid, and the grid became
256, so its use here follows this phase's instruction, flagged [A]. Region-recall replicates
recompute the pixel threshold from the resampled good images, which is why some recall
intervals sit asymmetrically around their point estimate.

### Freeze (rule of `k2b.md` section 2)

**Frozen: fusion = S1 only, sigma = 0 patch** (no blur). Best AU-PRO@0.05 of the 16 sweep
variants, 0.3422 (next: S1 at sigma 0.25, 0.3238). No tie, dof 1. Written to
`_docs/kaizen/k2b_frozen.md`. Observations [M]:

- For every fusion, AU-PRO@0.05 falls as sigma grows. The K1 default (0.2484) sits next to
  "mean, 0.25" (0.2458), as phase A predicted (effective std of the truncated kernel = 0.25
  patch at 644).
- "max" equals "S2" to 4 decimals in almost every row. S2's raw values are higher than S1's
  almost everywhere (colour scales: S1 1st-99.9th percentile 0.007-0.043, S2 0.014-0.094), so
  the maximum is S2, and the mean is dominated by S2's spatial pattern.
- S1 alone beats the mean on every pixel metric, on I-AUROC at top 0.1% and max, and on region
  recall of every type at pixel FPR 5% and 1%. FNR@FPR5% stays at 0.98-1.00 in every row:
  pooled, no setting reaches a useful image-level operating point.

The winner was chosen on the same dev images it is scored on. Its paired CI against the K1
default is a diagnostic, not a kaizen result: K2b's decision is A1/A2 vs A0 in phase C, with
S1 and sigma 0 frozen for all arms.

## 3. Panels: the six most elongated GT scratches

`demo_out/k2b_panels/scratch_{1..6}.png` (not committed). Each panel shows the input crop, the
GT outline (green), then S1, S2 and the combined map, each upsampled bilinearly from the token
grid to native size. Each map type has one fixed colour scale over all dev token maps (1st to
99.9th percentile: S1 0.0073-0.0433, S2 0.0144-0.0939, combined 0.0123-0.0623). Peak inside the
region as a percentile of all good-image token-map values, S1 / S2 / combined:

| # | image (dev), region | elongation, width px | peak percentile S1 / S2 / combined | visual check |
|---|---|---|---|---|
| 1 | class1 `2022-02-23_14_22_04_577-1_1_2`, 14 | 19.0, 2.0 | 0.924 / 0.958 / 0.957 | A 1-2 px hairline (the region lost at 256). No map shows it; the hot spot in all three is a nearby machined feature. Missed everywhere. |
| 2 | class2 `2022-02-23_15_41_36_475-3_1_2`, 1 | 11.9, 10.2 | 0.988 / 0.928 / 0.966 | S1 is warm along the lower-left half of the scratch; S2 is flat; the combined map keeps a faint trace. |
| 3 | class2 `2022-02-23_15_06_02_441-2_2_1`, 2 | 11.3, 10.0 | 0.994 / 0.981 / 0.989 | S1 shows a clear streak along the whole scratch; S2 shows almost nothing; the combined map is a weaker copy of S1. |
| 4 | class3 `2022-02-23_14_35_30_213-1_2_1`, 1 | 11.2, 8.9 | 0.980 / 0.967 / 0.977 | Weak in all three: only the right end lights up a little. The brightest S1 spot is the specular rim above, not the defect. |
| 5 | class2 `2022-02-23_14_38_56_218-1_2_1`, 2 | 11.1, 10.0 | 0.994 / 0.978 / 0.988 | S1 is bright along the scratch's full length; S2 is blank there; the combined map is still visible but about halved. |
| 6 | class3 `2022-02-23_14_35_18_399-1_3_3`, 4 | 10.8, 8.9 | 0.991 / 0.970 / 0.983 | S1 shows a clear elongated blob on the scratch; S2 is faint; the combined map is visibly weaker. |

In panels 2-6 the GT is a thin drawn rectangle (polygon) around the scratch, not a traced
stroke, so the "width" of these scratches (9-10 px) is the annotation box width.

Quantitatively (table T3), scratch-like regions detected at pixel FPR 5% / 1% are 87 / 37 of
116 with S1 alone (sigma 0), 72 / 16 with the mean (sigma 0), 48 / 5 with S2, and 68 / 6 with
the K1 default.

## Deviations and open points

- The phase B job is a new file (`modal_jobs/infer_groups.py`). The task #21 job allows two
  launches per run-id and K1 already had two. The new job reuses #21's checks, contract writer,
  MLflow tagging (attempt 3 is consistent in MLflow and on the Volume) and `compare_attempts`.
- `adapter.infer_group_maps` has no CPU test: it needs torch, which CI does not install. It is
  verified by the parity above (0.0) and by the offline reproduction (9.7e-8).
- Region-type counts on the grid (254 / 116 / 253) differ from Amendment 1's native counts
  (255 / 117), as explained in section 2. No region is dropped: all 623 are in every recall, and
  a test (`tests/unit/test_k2b_sweep.py::test_recall_denominator_never_shrinks`) asserts that a
  region with no score is a miss.
- P-AP replicate count: see the CI notes above.

PHASE COMPLETE: parity max |diff| 0.0 against K1 attempts 1 and 2 for all three aggregations (offline reproduction 9.7e-8); frozen fusion = S1 only, sigma = 0 patch; pooled AU-PRO@0.05 K1 default 0.2484 vs winner 0.3422, paired diff +0.0938 [0.0288, 0.1555]; recall of regions under half a 644 patch (196) at pixel FPR 5% K1 default 104/196 = 0.531 vs winner 135/196 = 0.689, paired diff +0.158 [0.104, 0.364]; yes: in 5 of the 6 most elongated scratches the streak is visible in S1 and weak or absent in S2, and averaging with S2 roughly halves it (scratch-like recall at pixel FPR 5% / 1%: S1 87 / 37 of 116, mean 72 / 16).
