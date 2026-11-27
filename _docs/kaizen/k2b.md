# Kaizen K2b: post-processing sweep and native-scale arms (pre-registration)

Status: **registered, not run.** Written and committed (branch `k2b`) before any K2b result
exists. Labels: [P] paper/repo, [M] our measurement, [H] hypothesis, [A] assumption.

## 0. Post-hoc statement

This round is **post-hoc on dev**. The K1 dev results (plan section 14, 2026-11-27) and the
round-0 dev results were already seen when the hypotheses below were written. The diagnostic
sweep (section 2) also tunes post-processing on dev. All K2b numbers are therefore optimistic
for dev. They are evidence for or against the hypotheses, not unbiased estimates. Only task 37
(holdout, opened once) gives an unbiased number. The holdout is never opened in K2b.

## 1. Hypotheses

Inputs from phase A (`reports/k2b/phase_a.md`) [M]: 625 native dev regions (623 on the 256
evaluation grid). Median width is 11.3 native px, which is 0.31 patch at 392, 0.51 at 644,
0.81 at 1022 and 0.81 at native 14 px patches. 428 of 625 regions are wider than half a patch
at 644, against 622 at 1022 or native scale. The upstream 5 x 5, sigma 4 blur on the 256 grid
has an effective std of 1.38 grid px, which is 0.25 patch at 644.

- **H1 (post-processing, diagnostic):** [H] the round-0 post-processing (mean of the two layer
  groups, fixed 5 x 5 sigma-4 blur on the 256 grid) is not the best for defects about half a
  patch wide. Another group fusion or blur width changes pooled AU-PRO@0.05 on K1 dev maps.
  The sweep is diagnostic: it is not a kaizen arm and does not decide the round.
- **H2 (arm A1, resolution):** [H] full-frame 1022 px raises pooled AU-PRO@0.05 against A0
  (644 px), because about 1.45 times more regions exceed half a patch (622 vs 428).
- **H3 (arm A2, native scale):** [H] training and inference on native-scale 518 px crops
  (1 patch = 14 native px, no resize, no position-embedding interpolation) raises pooled
  AU-PRO@0.05 against A0, with lower peak memory per forward pass than A1.

## 2. Diagnostic sweep (on the K1 checkpoint, dev only)

Checkpoint: K1 run `k1b644-20261126T141828Z-h100-base` (ViT-B/14 reg, 644 px, multi-class).
No retraining. Re-inference on the 95 dev images is needed to keep the two group maps apart
(the stored maps are already fused and blurred). That re-inference is GPU work for a later
phase, under its own cap.

Map path per image:

1. `cal_anomaly_maps` at the input size [P]: per group g, `1 - cosine(en_g, de_g)`, bilinear
   (`align_corners=True`) to the input size. S1 = group `[0,1,2,3]` and S2 = group `[4,5,6,7]`
   (encoder target layers 2-5 and 6-9).
2. **Fusion** in {`mean` = (S1+S2)/2 (round 0), `S1` only, `S2` only, `max` = max(S1, S2)}.
3. Bilinear (`align_corners=False`) to the 256 x 256 evaluation grid (unchanged).
4. **Gaussian sigma in PATCH units** in {0, 0.25, 0.5, 1.0}. On the grid,
   `sigma_grid = sigma_patch * 14 * 256 / R_eff`, where `R_eff` is the model-input size of the
   full native side: 644 for K1/A0 (5.565 grid px per patch), 1022 for A1 (3.507), 1024 for A2
   (3.5). The kernel is normalised, with size `2 * ceil(3 * sigma_grid) + 1`, separable, and
   reflect padding [A]. Sigma 0 means no blur. This replaces the truncated 5 x 5 kernel.
5. **Pooling** in {top 1%, top 0.1%, max} (frozen aggregation rules, k = floor(65536 x fraction)).

4 x 4 x 3 = 48 cells. All 48 are reported with all four co-primary metrics. Pooling changes
only the image-level metrics (I-AUROC, FNR@FPR5%), not AU-PRO.

**Freeze rule (applied once):** on the K1 sweep, the (fusion, sigma) pair with the best pooled
3-class AU-PRO@0.05 is chosen. A tie means equal values when rounded to 4 decimals. Ties go
to fewer degrees of freedom, `dof = [fusion != mean] + [sigma != 0]`. Any remaining tie goes to
the smaller sigma, then to the fusion order mean, max, S1, S2. The chosen pair is written to
this file's results section, committed, and then **frozen for every arm** (A0, A1, A2). It is
never re-chosen per arm and never re-chosen after any arm's result is seen. Pooling is not
chosen: every arm reports all three.

## 3. Arms

Common to all arms: **per-class models** (one model per Casting class, 3 models per arm),
backbone `dinov2reg_vit_base_14` (as K1, so the frozen post-processing transfers [A]), the
adapter's upstream recipe (StableAdamW, warm-up 100 then constant lr, loose loss p ramp to 0.9,
factor 0.1, grad clip 0.1, batch 16), 10000 steps, one shared seed logged per run, and the
frozen fusion and sigma from section 2. Training uses **good train images only**: no synthetic
anomaly, no defective image, no dev or holdout image in any fitting step. Every evaluated id
passes `core.contracts.assert_dev_only`. All three arms score the same 95 dev images through
the one evaluation module (`core.metrics`, `p1 compare`).

- **A0 (reference):** per-class, 644 px full frame (whole image resized, no crop), eager
  attention.
- **A1:** per-class, 1022 px full frame. The encoder attention can be switched to
  `torch.nn.functional.scaled_dot_product_attention` behind a flag (`attn_impl: eager | sdpa`,
  **default eager = off**). The flag replaces only the encoder attention's softmax(QK^T)V
  computation, through a wrapper in our adapter. Upstream code is not edited. Before any
  training run, a parity check on fixed inputs must show the same outputs as eager within a
  stated tolerance. If 1022 does not fit even with SDPA, A1 is recorded as infeasible with the
  reason (CLAUDE.md), and nothing is substituted.
- **A2:** per-class, **native-scale 518 x 518 crops** (no resize, 14 native px per patch).
  - Training crops: for classes whose DISthresh masks are usable for sampling (phase A,
    item 3: **class1 and class2**), 80% of crops are centred on a pixel drawn uniformly from the
    mask's pixels > 127 (clamped so that the crop lies inside the image), and 20% are uniform.
    **Class3 uses 100% uniform crops** (masks cover only 95 of 341 train images). DISthresh is
    used only for training-crop sampling. It is never used on dev and is never fitted to
    anything; no ROI is used (DISthresh exists only for train images).
  - Inference: overlapping tiles of 518 px with stride 259. Tile origins are {0, 259, 506} per
    axis (the last tile is moved inside the 1024 px image), so 9 tiles cover every pixel. The
    fused per-tile maps are stitched by the **mean over the covering tiles** into a native
    1024 map. Then step 3 onward of section 2 applies with `R_eff = 1024`.

**Denominator never shrinks:** every metric of every arm uses all 95 dev images, including all
54 defective images and all 623 regions on the 256 grid. A region outside a predicted foreground
or outside every tile is a **miss** (its pixels keep the lowest score), never an excluded sample.
A unit test asserts this for the tiling and for any foreground restriction before the first arm
is scored.

## 4. Selection rule (pre-registered)

- Target metric: **AU-PRO@0.05, pooled 3-class dev**.
- An arm X in {A1, A2} shows **evidence of improvement** iff the paired bootstrap (same images,
  `p1 compare`, its configured number of resamples) of X - A0 on AU-PRO@0.05 has a 95% CI
  that excludes 0 on the positive side, **and** there is no material regression in I-AUROC,
  AU-PRO@0.30 or FNR@FPR5%. Material regression means [A] that the paired 95% CI of X - A0
  excludes 0 in the harmful direction (lower I-AUROC or AU-PRO@0.30, higher FNR). The
  image-level guards are checked at each of the three poolings (same pooling for X and A0). A
  material regression at any pooling fails the arm.
- Multiple comparisons: two arms against A0, each at 95%, **no correction**. Family-wise false
  positive rate up to about 10% [A]. Stated, not corrected.
- If both arms pass, the one with the larger AU-PRO@0.05 point difference is preferred. If the
  paired CI of A1 - A2 includes 0, cost decides (latency, then VRAM), as in `selection.cost_tiebreak`.
- Per-class numbers are descriptive only. These criteria are not changed after any result is
  seen.

## 5. Leakage risks and guards

- The sweep tunes on dev, and K1 dev was already seen: optimistic bias (section 0).
- DISthresh is train-side only. It shapes training-crop positions and nothing else.
- No holdout open (logged count stays 0). The frozen round-0 config, `configs/round0.sha256`,
  `split.json` and existing plan section 14 rows are not edited. A2's 518 px is a kaizen
  change, not a round-0 resolution.
- GPU work (sweep re-inference, 9 trainings, 9 inference passes) happens in later phases, each
  under its own cap in the spend ledger. A phase that would exceed its cap stops, and the arm
  is reported as not run.

## 6. Draft plan section 14 entry (to be added by the owner; not added here)

> 2026-11-28 | **Registration K2b (kaizen 2, post-hoc on dev):** diagnostic sweep fusion x
> sigma(patch) x pooling on K1, (fusion, sigma) frozen once by best pooled AU-PRO@0.05; arms
> A0 per-class 644, A1 per-class 1022 (SDPA flag, default off), A2 per-class native 518 crops
> (80/20 DISthresh-centred/uniform for class1-2, uniform for class3; tiles stride 259, mean);
> target AU-PRO@0.05 paired vs A0, 95% CI excludes 0, no material regression in I-AUROC,
> AU-PRO@0.30, FNR@FPR5%; no multiplicity correction. File `_docs/kaizen/k2b.md`.

## Results

(empty until the sweep is run)

## Amendment 1 (2026-11-28, before any phase B result is read)

Written and committed before the phase B re-inference or any sweep number exists. Nothing else
in this file changes: the sweep (section 2), the freeze rule, the arms other than (a) below, the
selection rule (section 4) and the denominator rule stay as registered.

- **(a) No arm uses DISthresh.** A2 samples its training crops **uniformly for all three
  classes**. This replaces the 80% DISthresh-centred / 20% uniform rule of section 3. Reason
  (phase A, item 3): DISthresh is a soft saliency prior (bright faces, holes, marker strokes),
  not a part mask. It exists for train images only, and class3 has masks for just 95 of 341
  train images. No arm uses DISthresh for sampling, ROI or anything else.
- **(b) Reference row "K1 default post-processing".** This row uses the **exact upstream
  kernel**, `get_gaussian_kernel(kernel_size=5, sigma=4)` with zero padding
  (`padding=kernel_size // 2`) on the 256 grid after mean fusion, so that it reproduces K1's
  stored maps and scores. The 48 sweep cells keep the rule of section 2 (sigma in patch units,
  kernel size `2 * ceil(3 * sigma_grid) + 1`, reflect padding). The reference row is reported
  beside the sweep. It is not one of the 16 (fusion, sigma) candidates of the freeze rule.
- **(c) Region recall by region type.** Besides recall by size and by width bucket, region
  recall is reported for three disjoint types defined by the phase A geometry table (native
  masks, `project1.analysis.defect_geometry`):
  - stamped discs: 11 x 11 bounding box and area 97 px (255 regions);
  - scratch-like: elongation >= 4 and width < 11.13 px (117 regions);
  - all other regions.

  The types are assigned per native region and mapped to the 256-grid regions used by the
  metrics. A grid region takes the type of the native region(s) it overlaps. A merged region
  with mixed types is listed as "other" [A]. The native region lost at 256 has no grid region,
  and it is reported in the region count.

## Amendment 2 (2026-11-28, owner decision, before any phase C result)

Written and committed before any phase C GPU job or result exists. It overrides section 3, the
phase C spec (`_docs/kaizen/k2b_phase_c.md`) and Amendment 1 wherever they differ (per-class
training, A0, cap, seeds). Everything else stays as registered: the frozen post-processing
(`_docs/kaizen/k2b_frozen.md`: S1 only, sigma 0), the selection rule (section 4), the
denominator rule, and Amendment 1 (a)-(c). Reason: the owner has only $17 left on Modal, and A0
per class alone projects $19.93 (K1's measured 0.556 s/step on H100, three 10,000-step models).

- **(a)** Arms train **multi-class** on the three Casting classes, as K1 did. Per-class training
  is dropped.
- **(b)** **A0** is the existing K1 run `k1b644-20261126T141828Z-h100-base` with the frozen S1
  sigma 0 maps of phase B attempt 3. Nothing is retrained for A0.
- **(c)** **A2m:** native 518 px crops, uniform sampling, overlapping tiles stride 259 (mean over
  covering tiles), 10,000 steps, K1 recipe otherwise. **A1m:** full frame 1022 with
  `torch.nn.functional.scaled_dot_product_attention` in the encoder attention behind a flag
  (default off), K1 recipe otherwise. A1m is conditional on (e).
- **(d)** Per-class metrics are read from the multi-class models and are descriptive only.
- **(e)** GPU cap **$15 in total** for phase C; the rest of the $17 stays untouched and the cap is
  never exceeded. First, 100-step timing smokes of A2m and A1m on H100 and on L40S, printing the
  measured step time and the projected cost per GPU. Each arm trains on the GPU with the lower
  projected cost (GPU type is the only allowed deviation from K1's recipe, and it is recorded).
  A1m is launched, in parallel with A2m, only if projected A2m + A1m + $1.50 (inference and
  evaluation) fits the cap; otherwise A2m runs alone and A1m is recorded as infeasible under the
  cap, with the numbers.
- **(f)** Two extra seeds for the winner only if A2m passes the selection rule and they fit what
  remains of the cap. If no arm passes, nothing more is spent and no speculative arm is started.
