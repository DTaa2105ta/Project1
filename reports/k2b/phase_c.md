# K2b phase C: A0 (K1) vs A2m native 518 px crops, multi-class, dev only

Branch `k2b`. **Post-hoc on dev** (`_docs/kaizen/k2b.md` section 0): the K1 dev results were
seen before the hypotheses were written, and the frozen S1-only, sigma-0 post-processing was
chosen on **the same 95 dev images** (phase B). Every number below is optimistic for dev. No
holdout file was opened: every job reports a holdout access count of 0 or no access log. Labels:
[M] our measurement, [H] hypothesis or projection, [A] assumption. No comparison with paper numbers.

Spec: `_docs/kaizen/k2b_phase_c.md`, `_docs/kaizen/k2b.md` (Amendments 1 and 2),
`_docs/kaizen/k2b_frozen.md`. Numbers: `reports/k2b/phase_c_results.json` (all rows, CIs, the
selection verdict and the panel metadata), `reports/k2b/phase_c_metrics.csv` (the cells that README and the
model card cite), `reports/k2b/phase_c_seeds.json` (seed spread). Reproduce the evaluation with
`uv run modal run modal_jobs/eval_k2b.py --arm A2m=k2ba2m518-20261127T190623Z-l40s-base:1 --panels`
(Modal CPU) or `uv run python -m project1.analysis.k2b_phase_c --arm ...` (local, needs about
2 GiB of free RAM).

| step | commit | time (UTC+7) |
|---|---|---|
| Amendment 2 appended to `k2b.md` (before any phase C job) | `086e20239784209eab76f242a3295cf0d5fc41a8` | 2026-11-28T01:56:32 |
| flags `P1_CROP`, `P1_ATTN`, `P1_ARM` (default off), tiled inference | `e77c446` | 02:01:34 |
| MLflow kaizen-resolution opt-in, size groups in region recall | `bdaeada` | 02:03:41 |
| runner + selection rule, OOM/parity stops set `ok=False` (A2m seed 9 trained at this commit) | `11a8e3b` | 02:06:03 |
| evaluation job on Modal CPU | `05d7cb8` | 02:18:15 |
| sparse recall groups -> NaN (A2m inference and the K1 parity re-run at this commit) | `3b42393` | 02:41:31 |
| CIs only for non-empty groups | `462ebcb` | 04:20:35 |
| co-primary key fix + end-to-end test (the final evaluation ran this code) | `d99bfd7` | 04:48:39 |
| evaluation results, seed experiment files (seeds 10 and 11 trained at this commit) | `86f5bb7` | 05:31:16 |

## 1. Amendment 2, budget and the arm decision

The owner had $17 left on Modal. Per-class A0 alone projected to $19.93 (K1's measured 0.556 s per step
on H100, three 10,000-step models), so Amendment 2 (committed before any phase C job) makes every
arm **multi-class**, sets **A0 = the existing K1 run** with the frozen S1 sigma-0 maps of phase B
attempt 3 (no retraining), and sets a **$15 phase cap** that is never exceeded.

### 100-step timing smokes [M]

Seed 9, batch 16, the K1 recipe. The step time is the median of steps 11-100. The projection is
10,000 x step + 49 s, where 49 s is K1's measured container time outside the step loop, times the
price per second of `project1.ops.cost`.

| arm | GPU | step (s) | peak alloc (GiB) | projected 10,000 steps | record |
|---|---|---|---|---|---|
| A2m (518 crops) | H100 | 0.333 | 13.9 | 0.94 GPU-h, **$4.01** | `k2bt2h518-20261127T190357Z-h100-base` |
| A2m (518 crops) | L40S | 0.576 | 13.9 | 1.61 GPU-h, **$3.66** | `k2bt2l518-20261127T190402Z-l40s-base` |
| A1m (1022, SDPA) | H100 | 1.498 | 50.3 | 4.18 GPU-h, **$17.80** | `k2bs1h1022-20261127T190219Z-h100-base` |
| A1m (1022, SDPA) | L40S | CUDA OOM at batch 16 (44.8 of 45.5 GiB) | - | cannot run the K1 recipe | `k2bs1l1022-20261127T190217Z-l40s-base` |

- **A2m trains on L40S**, the lower projected cost. The GPU type is the only deviation from K1's
  recipe (K1 trained on H100; its container reported an H200).
- **A1m is infeasible under the cap.** Rule (e): A2m + A1m + $1.50 = $3.66 + $17.80 + $1.50 =
  **$22.96**, against $14.53 left after the smokes. A1m was not launched. The SDPA path itself
  works: eager vs SDPA on two fixed 1022 px train images gives a max |diff| of 6.7e-5 (encoder
  features) and 3.4e-6 (decoder), tolerance 1e-4 [A], H100 smoke.
- Two A2m smoke launches failed before any step (`k2bs2h`, `k2bs2l`): MLflow refused resolution
  518, which is not a round-0 resolution. The fix is an explicit opt-in, `allow_kaizen_resolution`
  (default off). It accepts a non-frozen input size only if it is a multiple of 14, and tags the
  run `kaizen_resolution=true`. The frozen config is unchanged.
- The L40S A1m OOM record says `ok: true`. This was a pre-existing bug in `modal_jobs/train.py`:
  an OOM stopped training without adding a problem. It is fixed (`11a8e3b`), and the OOM and
  SDPA-parity stops now set `ok=False`. The record is kept as written; its `train_oom` field holds the
  peak memory.

### Spend: every phase C launch (wall-clock upper bound, the convention of `docs/operations.md`) [M]

| record | where | wall (s) | upper USD |
|---|---|---:|---:|
| `k2bs1h1022-...-h100-base` (A1m smoke) | H100 | 183.1 | 0.217 |
| `k2bs1l1022-...-l40s-base` (A1m smoke, OOM) | L40S | 160.6 | 0.101 |
| `k2bs2h518-...-h100-base` (A2m smoke, MLflow refusal) | H100 | 16.5 | 0.019 |
| `k2bs2l518-...-l40s-base` (A2m smoke, MLflow refusal) | L40S | 224.8 | 0.142 |
| `k2bt2h518-...-h100-base` (A2m smoke) | H100 | 62.1 | 0.074 |
| `k2bt2l518-...-l40s-base` (A2m smoke) | L40S | 91.1 | 0.057 |
| `k2bt2l518-...` tiled inference test | L4 | 519.3 | 0.161 |
| CPU evaluation checks: `eval-smoke-1` (KeyError), `eval-smoke2` | CPU | 1325.7 | 0.187 |
| **A2m training** `k2ba2m518-20261127T190623Z-l40s-base` (seed 9) | L40S | 6573.2 | **4.141** |
| A2m dev inference (attempt 1) | L4 | 275.5 | 0.085 |
| K1 parity re-run, all flags off (attempt 4) | L4 | 362.3 | 0.112 |
| CPU evaluation `eval-phase_c-1`, `-2` (failed: empty size group, key mapping) | CPU | 2709.7 | 0.380 |
| **CPU evaluation `eval-phase_c`** | CPU | 2516.8 | 0.353 |
| A2m seed 10 training `k2ba2ms10518-20261127T223138Z-l40s-base` | L40S | 6037.9 | 3.803 |
| A2m seed 11 training `k2ba2ms11518-20261127T223137Z-l40s-base` | L40S | 6005.8 | 3.783 |
| seed 10 / seed 11 dev inference | L4 | 124.2 / 573.3 | 0.038 / 0.178 |
| CPU evaluation `eval-seeds` (points only) | CPU | 49.3 | 0.007 |
| **total** | | 27,811 s of jobs (7.73 h, partly in parallel); about 5.5 h elapsed | **13.838** |

**$1.162 of the $15 cap is left**, and the rest of the owner's $17 was not touched. Two notes:

- The failed evaluation attempts cost $0.567 together. They ran in a Modal CPU container because
  the local machine had under 1 GiB of free RAM.
- The seed 11 inference wall-clock (573 s, $0.178) exceeded its timeout-based worst case of $0.150.
  The Modal timeout bounds container time, and wall-clock also includes start-up and queueing.

## 2. Training A2m and the K1 parity check [M]

- **A2m** (`configs/experiments/k2b_a2m.yaml`, launch env `P1_CROP=518 P1_ARM=k2b:A2m
  P1_GPU=L40S P1_CAP_USD=4.5`, seed 9): multi-class, the 2023 good train images, all of them
  `<class>/train/good` and none in `split.json`. Native 518 x 518 crops with no resize (37 x 37
  tokens, no position-embedding interpolation), origins drawn uniformly over the 507 x 507 valid
  positions (`NativeCropDataset`), no DISthresh. 10,000 steps, StableAdamW, warm-up 100 then
  constant, loose loss to 0.9, batch 16, grad clip 0.1: K1's recipe. Loss 1.0509 -> 0.0223;
  median step 0.600 s; data wait 3 ms; peak 13.9 GiB; 1.68 GPU-h in the container ($3.821), wall
  upper $4.141. Clean commit `11a8e3b`. MLflow training run `9a170ffa337e4e0996b4721331f7fe68`
  (tags `experiment=k2b`, `arm=A2m`, `backbone=dinov2reg_vit_base_14`, `kaizen_resolution=true`).
  Checkpoint sha256 `dae255ee8bd3c5e7dcbbbd6ec110f8ae41dfed49ba9e822f129bb27feb6d0704` (not
  published).
- **A2m inference** (L4, `modal_jobs/infer_groups.py`, attempt 1): every dev image is read at
  its native 1024 px. 9 tiles of 518 px at origins {0, 259, 506}^2 form one batch, and every native
  pixel is covered by at least 1 tile. Per-tile token maps (S1, S2, mean) are stored. Median
  latency is **0.711 s per image** against 0.125 s for K1 (phase B), and peak allocation is 2.74
  GiB against 1.07 GiB [M]. The offline numpy stitch (mean over covering tiles, then bilinear to
  256) reproduces the job's stored default maps with max |diff| **1.4e-7**, so the evaluated S1 maps
  follow the same up-sampling path as phase B's offline reproduction.
- **K1 parity with all flags off** (attempt 4, after the training, same commit as the A2m
  inference): max |score difference| **0.0** against attempts 1, 2 and 3 for all three
  aggregations (tolerance 1e-5). The default training and inference path is unchanged.
- **Rules:** `assert_dev_only` on every evaluated id, and the denominator is fixed: **95 dev
  images, 54 defective, 623 regions on the 256 grid** in every row (254 stamped discs, 116
  scratch-like, 253 other; the one native region lost at 256 is reported in phase B). The tiled
  map path gives a pixel that no tile covers the lowest score (0), so a region there is a miss. A
  unit test asserts this
  (`tests/unit/test_k2b_sweep.py::test_region_outside_every_tile_is_a_miss_and_stays_counted`).

## 3. Dev evaluation, pooled first [M]

Rows: **A0** = K1 (multi-class 644, H100, seed 9), phase B attempt 3, frozen S1 sigma 0. **A2m**
= the arm, its attempt 1, frozen S1 sigma 0 at `R_eff` = 1024. **K1 default** = the stored
attempt 3 maps (mean fusion, upstream 5 x 5 sigma-4 blur). The K1 default row is a reference
only and takes no part in the selection. CIs: percentile bootstrap, 95%, stratified good/defective,
seed 0, 2000 replicates, paired on the same images. P-AP uses 200 replicates (phase B note).
Region-recall replicates recompute the pixel threshold from the resampled good images. All
metrics are computed by `core.metrics`.

### T1 co-primary + P-AP, pooled 3-class dev

| row | AU-PRO@0.05 | AU-PRO@0.30 | P-AP | I-AUROC top1% / top0.1% / max | FNR@FPR5% top1% / top0.1% / max |
|---|---|---|---|---|---|
| A0 | 0.3422 [0.2858, 0.4080] | 0.7121 [0.6593, 0.7674] | 0.0579 [0.0369, 0.0996] | 0.6549 [0.5329, 0.7742] / 0.7204 [0.6030, 0.8352] / 0.7579 [0.6459, 0.8663] | 0.9815 [0.7963, 1.0000] / 1.0000 [0.8148, 1.0000] / 1.0000 [0.6111, 1.0000] |
| **A2m** | **0.4278 [0.3584, 0.5089]** | **0.7978 [0.7490, 0.8441]** | 0.0641 [0.0463, 0.0914] | 0.6649 [0.5524, 0.7823] / 0.6983 [0.5903, 0.8098] / 0.6969 [0.5880, 0.8062] | 0.9630 [0.7778, 1.0000] / 0.9815 [0.7037, 1.0000] / 0.9074 [0.5741, 1.0000] |
| K1 default (reference) | 0.2484 [0.1627, 0.3430] | 0.6186 [0.5445, 0.6941] | 0.0234 [0.0146, 0.0437] | 0.6396 [0.5253, 0.7611] / 0.6387 [0.5221, 0.7620] / 0.6612 [0.5393, 0.7850] | 1.0000 [0.8704, 1.0000] / 1.0000 [0.8519, 1.0000] / 1.0000 [0.7963, 1.0000] |

### T2 paired differences X - A0 (same 95 images)

| metric | pooling | A2m - A0 | K1 default - A0 (reference) |
|---|---|---|---|
| AU-PRO@0.05 (target) | pixel | **+0.0855 [0.0372, 0.1395]** | -0.0938 [-0.1555, -0.0288] |
| AU-PRO@0.30 | pixel | +0.0857 [0.0559, 0.1159] | -0.0935 [-0.1304, -0.0565] |
| P-AP | pixel | +0.0062 [-0.0137, 0.0242] | -0.0346 [-0.0556, -0.0192] |
| I-AUROC | top 1% | +0.0099 [-0.0795, 0.1012] | -0.0154 [-0.0967, 0.0646] |
| I-AUROC | top 0.1% | -0.0221 [-0.1111, 0.0678] | -0.0818 [-0.1653, -0.0059] |
| I-AUROC | max | -0.0610 [-0.1635, 0.0330] | -0.0967 [-0.1883, -0.0117] |
| FNR@FPR5% | top 1% | -0.0185 [-0.1671, 0.0741] | +0.0185 [-0.0926, 0.1111] |
| FNR@FPR5% | top 0.1% | -0.0185 [-0.2407, 0.0556] | 0.0000 [-0.0556, 0.0926] |
| FNR@FPR5% | max | -0.0926 [-0.3704, 0.2222] | 0.0000 [-0.0926, 0.2778] |

### T3 region recall (623 regions) at pixel FPR 5% and 1%: counts, then the paired A2m - A0 CI

Pixel thresholds come from the dev good pixels of each row: A0 0.02363 / 0.02981, A2m 0.02232 / 0.02657, K1
default 0.03398 / 0.04579 (FPR 5% / 1%). Recall by size uses the round-0 groups (patches of 392
px on the 256 grid). The `>=4` group holds no region (0/0) and has no CI; it is listed as 0/0
and nothing is dropped from "all".

| group (n) | A0 5% | A2m 5% | K1 def 5% | A2m - A0 at 5% | A0 1% | A2m 1% | K1 def 1% | A2m - A0 at 1% |
|---|---|---|---|---|---|---|---|---|
| all (623) | 442 | **539** | 356 | +0.1557 [0.0851, 0.2255] | 241 | **357** | 93 | +0.1862 [0.0870, 0.2963] |
| size <1 patch (611) | 430 | 527 | 344 | +0.1588 [0.0876, 0.2285] | 229 | 345 | 85 | +0.1899 [0.0892, 0.3010] |
| size 1-2 (10) | 10 | 10 | 10 | 0.0000 [0.0000, 0.0000] | 10 | 10 | 7 | 0.0000 [-0.1429, 0.2000] |
| size 2-4 (2) | 2 | 2 | 2 | 0.0000 [0.0000, 0.0000] | 2 | 2 | 1 | 0.0000 [0.0000, 0.0000] |
| size >=4 (0) | 0/0 | 0/0 | 0/0 | n/a | 0/0 | 0/0 | 0/0 | n/a |
| width [4,8) px (3) | 2 | 3 | 2 | +0.3333 [0.0000, 1.0000] | 1 | 1 | 1 | 0.0000 [0.0000, 0.0000] |
| width [8,16) (456) | 278 | 372 | 197 | +0.2061 [0.1096, 0.2960] | 95 | 198 | 25 | +0.2259 [0.1052, 0.3434] |
| width [16,32) (140) | 138 | 140 | 133 | +0.0143 [0.0000, 0.0604] | 121 | 135 | 47 | +0.1000 [0.0116, 0.2469] |
| width [32,64) (24) | 24 | 24 | 24 | 0.0000 [0.0000, 0.0000] | 24 | 23 | 20 | -0.0417 [-0.1305, 0.0000] |
| under half a 644 patch (196) | 135 | 161 | 104 | +0.1327 [0.0295, 0.2332] | 55 | 92 | 11 | +0.1888 [0.0339, 0.3218] |
| over (427) | 307 | 378 | 252 | +0.1663 [0.0998, 0.2366] | 186 | 265 | 82 | +0.1850 [0.1037, 0.2886] |
| stamped disc (254) | 137 | 205 | 88 | +0.2677 [0.1548, 0.3774] | 37 | 100 | 14 | +0.2480 [0.1384, 0.3686] |
| scratch-like (116) | 87 | 101 | 68 | +0.1207 [0.0000, 0.2447] | 37 | 60 | 6 | +0.1983 [0.0250, 0.3940] |
| other (253) | 218 | 233 | 200 | +0.0593 [0.0112, 0.1144] | 167 | 197 | 73 | +0.1186 [0.0235, 0.2189] |

### Selection rule (k2b.md section 4, applied verbatim)

- Target: the paired 95% CI of A2m - A0 on AU-PRO@0.05 is **[0.0372, 0.1395]**, which excludes 0
  on the positive side.
- Material regression: no paired CI excludes 0 in the harmful direction. AU-PRO@0.30 is
  [0.0559, 0.1159]. I-AUROC upper bounds are 0.1012 / 0.0678 / 0.0330, all above 0. FNR lower
  bounds are -0.1671 / -0.2407 / -0.3704, all below 0. All three poolings were checked.
- **Verdict: A2m shows evidence of improvement. Keep A2m.** A1m was not run (infeasible under
  the cap), so there is no tie-break. Two arms were registered against A0 at 95% each, with no
  multiplicity correction (as registered); only one arm was run.
- Observation [M], not part of the rule: the I-AUROC point estimate at max pooling is lower for
  A2m (-0.061, CI [-0.164, 0.033]). Image-level detection stays poor in every row: FNR@FPR5% is
  0.91-1.00.

### Seeds of the winner (Amendment 2 (f): A2m passed and two seeds fit the cap) [M]

The same recipe and GPU with seeds 10 and 11 (`k2ba2ms10518-20261127T223138Z-l40s-base`,
`k2ba2ms11518-20261127T223137Z-l40s-base`). Point estimates on the same 95 dev images
(`reports/k2b/phase_c_seeds.json`):

| seed | AU-PRO@0.05 | AU-PRO@0.30 | P-AP | I-AUROC top1% / top0.1% / max | FNR@FPR5% top1% / top0.1% / max | recall all @5% / @1% | recall size<1 @5% / @1% |
|---|---|---|---|---|---|---|---|
| 9 | 0.4278 | 0.7978 | 0.0641 | 0.6649 / 0.6983 / 0.6969 | 0.9630 / 0.9815 / 0.9074 | 539 / 357 | 527 / 345 |
| 10 | 0.4572 | 0.8044 | 0.0784 | 0.7046 / 0.7213 / 0.7304 | 0.9259 / 0.9444 / 0.9259 | 543 / 379 | 531 / 367 |
| 11 | 0.4059 | 0.7536 | 0.0712 | 0.6942 / 0.7389 / 0.7376 | 0.8704 / 0.9815 / 0.9074 | 509 / 345 | 497 / 333 |
| **mean (sd), min-max** | **0.4303 (0.0257), 0.4059-0.4572** | 0.7853 (0.0276) | 0.0712 (0.0072) | 0.688 / 0.720 / 0.722 (sd 0.021 / 0.020 / 0.022) | 0.920 / 0.969 / 0.914 | 0.851 (0.030) at 5% | 0.848 (0.030) at 5% |

All three seeds lie above A0's AU-PRO@0.05 point estimate (0.3422). A0 has **one** seed, so its
own seed spread is unknown. The paired CI above is for seed 9 only (the seed that was evaluated
first, by the registered rule).

### Per class, best arm A2m (seed 9) and A0: descriptive only (Amendment 2 (d))

Read from the multi-class models. Few images per class (class1 7 good / 11 defective, class2 23 /
29, class3 11 / 14), so no CI is reported. Region recall uses the pooled pixel threshold at FPR 5%.

| class | row | AU-PRO@0.05 | AU-PRO@0.30 | I-AUROC top1% / top0.1% / max | FNR@FPR5% top1% / top0.1% / max | recall @5% |
|---|---|---|---|---|---|---|
| class1 | A2m | 0.3759 | 0.7617 | 0.7532 / 0.7532 / 0.7403 | 0.9091 / 0.9091 / 0.6364 | 122/150 |
| class1 | A0 | 0.2900 | 0.6320 | 0.5584 / 0.6883 / 0.7403 | 1.0000 / 1.0000 / 1.0000 | 91/150 |
| class2 | A2m | 0.4891 | 0.8279 | 0.5982 / 0.6672 / 0.6522 | 0.9310 / 0.9655 / 0.8966 | 293/326 |
| class2 | A0 | 0.4000 | 0.7587 | 0.6792 / 0.7586 / 0.8006 | 0.7931 / 0.6897 / 0.6552 | 243/326 |
| class3 | A2m | 0.3550 | 0.7731 | 0.6948 / 0.6753 / 0.7013 | 1.0000 / 1.0000 / 0.9286 | 124/147 |
| class3 | A0 | 0.2757 | 0.6912 | 0.6039 / 0.6234 / 0.6364 | 1.0000 / 1.0000 / 1.0000 | 108/147 |

## 4. Panels and visual check

`demo_out/k2b_phase_c/` (not committed): input crop | GT outline (green) | A0 S1 | A2m S1. The
maps are the evaluated 256-grid maps, upsampled bilinearly to native size. Each arm has one fixed colour
scale: the 1st-99.9th percentile of its own dev grid maps (A0 0.0077-0.0383, A2m 0.0078-0.0334).
"Peak pct" is the peak inside the native region as a percentile of all good-image grid pixels
(A0 / A2m).

| panel | image (dev), region | peak pct A0 / A2m | visual check |
|---|---|---|---|
| scratch 1 | class1 `2022-02-23_14_22_04_577-1_1_2`, 14 (elong 19.0, 2 px) | 0.935 / 0.966 | The 1-2 px hairline is invisible in both maps; the hot areas are the threaded boss. Missed by both. |
| scratch 2 | class2 `2022-02-23_15_41_36_475-3_1_2`, 1 | 0.991 / 0.991 | Both are warm at the lower-left end. A2m traces a little further along the stroke. Similar. |
| scratch 3 | class2 `2022-02-23_15_06_02_441-2_2_1`, 2 | 0.997 / 0.999 | Both show a streak along the scratch. A2m's background is more textured. Similar. |
| scratch 4 | class3 `2022-02-23_14_35_30_213-1_2_1`, 1 | 0.985 / 0.998 | A0 is dark in the box (its hot spot is the rim above). A2m shows a clear spot at the right end and warmth along the left part. **A2m better.** |
| scratch 5 | class2 `2022-02-23_14_38_56_218-1_2_1`, 2 | 0.996 / 0.995 | A0 shows a strong streak along the whole scratch; A2m only its upper part. **A0 better.** |
| scratch 6 | class3 `2022-02-23_14_35_18_399-1_3_3`, 4 | 0.993 / 0.997 | Both light the left half; A0's blob is longer, A2m's is more concentrated. Similar. |
| disc 1 | class1 `2022-02-23_13_15_19_383-2_1_2`, 1 | 0.971 / 0.991 | No distinct spot in either. A2m's crop is warm overall; the disc is not separable by eye. |
| disc 2 | class1 `2022-02-23_14_22_04_577-1_1_3`, 8 | 0.645 / 0.960 | A0 is dark at the disc. A2m has a distinct warm spot on the disc. **A2m better.** |
| disc 3 | class1 `2022-02-23_13_15_19_383-2_2_2`, 10 | 0.998 / 0.996 | A0 is warm at the disc (it sits below the bright hole). A2m is darker there; its hot spots are the hole and the bolt. **A0 better.** |
| false alarm class1 | `Casting_class1/test/good/2022-02-23_10_00_06_350-3_1_2` | max 0.049 / 0.043 | The hottest pixel in both maps is a specular screw hole (bottom right). |
| false alarm class2 | `Casting_class2/test/good/2022-02-23_09_55_04_226-3_1_1` | max 0.042 / 0.046 | The hottest pixel in both is the bright edge of a hole in the flat boss; A2m also lights the marker strokes. |
| false alarm class3 | `Casting_class3/test/good/2022-02-23_09_37_07_294-1_0_2` | max 0.061 / 0.053 | The hottest pixel is the bright strip along the top image border, in both maps. |

The six scratches are the most elongated scratch-like GT regions (phase B's six). The three
discs are 11 x 11 stamped discs from three different images, spread over the id-sorted list [A].
Overall the panels are mixed: A2m is visibly better on scratch 4 and disc 2, worse on scratch 5
and disc 3, and similar on the others. The pooled gain comes from many small regions, not from a
uniform visual change. The A2m maps show faint straight seams at tile borders (near native
x = 518 and y = 518, visible in the class2 and class3 false-alarm panels). That is where the
coverage count changes from 1 to 2 tiles under the mean stitching [M, visual].

## 5. Deviations and open points

- **Evaluation on Modal CPU.** The local machine had under 1 GiB of free RAM, held by other
  applications. `modal_jobs/eval_k2b.py` runs the same `k2b_phase_c` code on the same Volume files
  (8 cores, 16 GiB). Three attempts failed and are kept in the ledger: a sparse size group in a
  resample (now undefined, NaN), an empty `>=4` group (excluded from the CIs only), and a key
  mapping bug. A unit test now runs CIs -> selection -> CSV end to end on synthetic data.
- **Seeds 10 and 11** were trained with `P1_CAP_USD=4.26` so that the worst case of both, plus
  their inference and evaluation, stayed under the cap. Training was otherwise identical.
- **Latency cost.** A2m needs 9 tiles per image: 0.711 s against 0.125 s per image on L4, and
  2.74 against 1.07 GiB [M]. It is not part of the rule (a secondary metric).
- A1m's 1022 px SDPA path is implemented and parity-checked but untrained (infeasible under the cap).
- `configs/round0.yaml`, `configs/round0.sha256` and `split.json` are unchanged. The config hash
  of every run is the frozen `fe2b1e76...`. The k2b flags are not config keys, so they are
  recorded in the run parameters, the checkpoint and the MLflow params and tags. Plan section 14
  gets one new row; no existing row was edited.

## 6. Configuration for the single holdout run (not run here)

**A2m**: run `k2ba2m518-20261127T190623Z-l40s-base` (seed 9). Multi-class, native 518 px
crops, 9 overlapping tiles at stride 259 stitched by the mean, frozen S1 only, sigma 0, the three
frozen poolings. Reason: it is the arm that the pre-registered rule selected on dev, with
AU-PRO@0.05 +0.0855 [0.0372, 0.1395] over A0 and no material regression. Seed 9 is the seed the
rule evaluated. Picking the best of the three seeds after seeing them would be a post-hoc choice.
The holdout number must be read knowing that S1, sigma 0 and A2m were all chosen on dev.

PHASE COMPLETE: total $13.838 of the $15 cap (upper bound, 20 launches: smokes, A2m seed 9, two extra seeds, inference, K1 parity, CPU evaluation), 27,811 s of jobs (7.73 h, about 5.5 h elapsed), $1.162 left of the cap; A1m infeasible under the cap (projected $17.80 on H100, OOM at batch 16 on L40S), not run; pooled dev AU-PRO@0.05 A0 0.3422 [0.2858, 0.4080] vs A2m 0.4278 [0.3584, 0.5089], paired A2m - A0 +0.0855 [0.0372, 0.1395]; recall by size at pixel FPR 5% A0 vs A2m: <1 patch 430/611 vs 527/611 (paired +0.1588 [0.0876, 0.2285]), 1-2 10/10 vs 10/10 (0.0000 [0.0000, 0.0000]), 2-4 2/2 vs 2/2 (0.0000 [0.0000, 0.0000]), >=4 0/0 vs 0/0 (no CI); at FPR 1% <1 patch 229 vs 345 of 611 (+0.1899 [0.0892, 0.3010]); verdict KEEP A2m (target CI excludes 0, no material regression at any pooling); A2m per class (descriptive, seed 9): class1 AU-PRO@0.05 0.3759, AU-PRO@0.30 0.7617, I-AUROC top1% 0.7532, FNR@FPR5% top1% 0.9091, recall 122/150; class2 0.4891, 0.8279, 0.5982, 0.9310, 293/326; class3 0.3550, 0.7731, 0.6948, 1.0000, 124/147; seed spread AU-PRO@0.05 0.4303 +- 0.0257 (0.4059-0.4572, seeds 9/10/11); holdout configuration: A2m seed 9 (k2ba2m518-20261127T190623Z-l40s-base, native 518 tiles stride 259, S1 sigma 0), because it is the arm the pre-registered rule selected on dev, while S1, sigma 0 and the arm were all chosen on dev (post-hoc).
