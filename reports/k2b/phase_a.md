# K2b phase A: preprocessing audit, defect geometry, DISthresh audit

Branch `k2b`. No GPU, no Modal, no spend. No holdout file was opened (holdout opens logged: 0).
Labels: [P] upstream code or paper, [M] our measurement, [H] hypothesis, [A] assumption.
Pre-registration: `_docs/kaizen/k2b.md`, commit `c1ee7e42483364bc43f4632acd16257154005924`
(2026-11-28T00:02:48+07:00), committed before any K2b result existed.

Reproduce (CPU, a few seconds each):

```bash
uv run python -m project1.kaizen2.defect_geometry          # item 2, dev masks only
# item 3 (DISthresh audit, train only): code removed 2026-11-28, in git history before that date
```

## 1. Preprocessing audit: pinned Dinomaly2 vs our adapter

Upstream = `third_party/Dinomaly2` at `d03187ac76e167e81d4711dc0c4ae3bb0c8f5c17` (`dinomaly_2D.py`,
`dataset.py`, `utils.py`, `models/uad.py`, `models/vit_encoder.py`, `dinov2/`). Ours =
`src/project1/model/dinomaly2_adapter.py`, `src/project1/core/data.py`,
`src/project1/pipeline/score_cell.py` (metric masks). Verdicts:

- **unexplained**: a difference with no recorded reason or decision.
- **deliberate**: a difference recorded with a decision (plan section 14, `DEVIATIONS`, or a
  module docstring).
- **same**: identical behaviour; our code calls the upstream function or repeats its line.

Unexplained rows come first.

| # | topic | upstream (verbatim, file:line) | ours (verbatim, file:line) | verdict |
|---|---|---|---|---|
| 1 | Image resize interpolation (train and test) | `transforms.Resize((size, size)),` `dataset.py:28` (torchvision default: bilinear, antialiased on PIL input) | `rgb = image.convert("RGB").resize((resolution, resolution), Image.Resampling.BICUBIC)` `core/data.py:106` | **unexplained**: listed in `DEVIATIONS` ("Input preprocessing") and in the model card, but no reason and no plan section 14 decision exist. The same rule is used at train and test, so there is no train/test mismatch. The effect on defects about half a patch wide is unknown [H]. |
| 2 | Crop | `transforms.CenterCrop(isize),` `dataset.py:30` after `Resize((448, 448))` (README `--image_size 448 --crop_size 392`): only the central 87.5% of each side is seen | No crop: the whole image is resized to the frozen resolution (`core/data.py:106`) | deliberate (`DEVIATIONS` "Input preprocessing"; frozen resolutions 392/644/1022 are the model input, and border defects stay in view, so the denominator stays whole) |
| 3 | GT mask resize and binarisation | `transforms.Resize((size, size)),` `transforms.CenterCrop(isize),` `transforms.ToTensor()` `dataset.py:34-36`, then `gt = F.interpolate(gt, size=resize_mask, mode='nearest')` `utils.py:161`, then `gt = gt.bool()` `utils.py:165` (any value > 0 after bilinear resizing is defect, which dilates thin regions) | `return np.asarray(m.convert("L")) > MASK_THRESHOLD` `core/data.py:120` (127, native), `small = np.asarray(img.resize((resolution, resolution), Image.Resampling.BILINEAR))` `:113`, `return (small >= MASK_KEEP).astype(np.uint8)` `:114` (0.5); metric masks `masks[i] = resize_mask(read_mask(samples[image_id].mask_path), MAP_GRID)` `pipeline/score_cell.py:151` | deliberate (plan section 14, 2026-11-25: masks from native to 256 with `resize_mask`; `core.data` docstring). The dev GT masks are strictly binary {0, 255} [M], so the 127 threshold changes nothing at native size. Upstream's `> 0` after resizing would make regions larger than ours. |
| 4 | Image-score pooling | `sp_score = torch.sort(anomaly_map, dim=1, descending=True)[0][:, :int(anomaly_map.shape[1] * max_ratio)]` `utils.py:177`, `max_ratio=0.01` `dinomaly_2D.py:216` | `top = torch.topk(amap.flatten(1), k_max, dim=1, sorted=True).values[0]` `dinomaly2_adapter.py:456`; `k = 1 if fraction is None else math.floor(n_pixels * fraction)` `pipeline/inference.py:71`; three rules `{"top_1pct": 0.01, "top_0.1pct": 0.001, "max": None}` | top 1%: same (k = 655 of 65536). top 0.1% and max: deliberate (frozen `aggregations`, plan 7.1). |
| 5 | Post-processing at 644 / 1022 | Upstream evaluates only at its crop size (392): `results = evaluation_batch(model, test_dataloader, device, max_ratio=0.01, resize_mask=256)` `dinomaly_2D.py:216` | The same 256 grid and 5 x 5 sigma-4 kernel at every resolution (`MAP_POSTPROCESSING`, `dinomaly2_adapter.py:47-53`) | deliberate (plan section 14, 2026-11-25). Consequence [M]: the truncated kernel has an effective std of 1.38 grid px, which is 0.15 / 0.25 / 0.39 patch at 392 / 644 / 1022. The blur in patch units grows with resolution. |
| 6 | Training length | `parser.add_argument('--total_iters', type=int, default=40000)` `dinomaly_2D.py:278` | `steps: 10000` (`configs/experiments/k1_644_vitb.yaml`); schedule built for `SCHEDULE_ITERS = 40000` `dinomaly2_adapter.py:40` | deliberate (owner decision D2, #20/#23; `DEVIATIONS` "Training length"). Because the rate is constant after warm-up (row 13), stopping at 10000 cuts no decay. |
| 7 | Seed | `setup_seed(1)` `dinomaly_2D.py:64` | `seed_everything(seed)` with the per-run seed (`seed: 9` for K1) | deliberate (`DEVIATIONS` "Seed and cuDNN flags"; CLAUDE.md) |
| 8 | CUDA launch mode | `os.environ['CUDA_LAUNCH_BLOCKING'] = "1"` `dinomaly_2D.py:251` | not set | deliberate (`DEVIATIONS`; timing only, no numerical effect) |
| 9 | Augmentation | `train_data = ImageFolder(root=train_path, transform=data_transform)` `dinomaly_2D.py:79` (the deterministic test transform; `get_strong_transforms` is imported at `:8` and never called) | none (`core/data.py` module docstring: "No augmentation") | same |
| 10 | Normalisation | `transforms.Normalize(mean=mean_train, std=std_train)])` `dataset.py:31-32`, `[0.485, 0.456, 0.406]` / `[0.229, 0.224, 0.225]` | `img = (batch["image"].to(device, non_blocking=True) - mean) / std` `dinomaly2_adapter.py:357` with `IMAGENET_MEAN = (0.485, 0.456, 0.406)`, `IMAGENET_STD = (0.229, 0.224, 0.225)` | same (on the GPU; values identical) |
| 11 | Layer groups and target layers | `fuse_layer_encoder = [[0, 1, 2, 3], [4, 5, 6, 7]]` `dinomaly_2D.py:113`; `target_layers = [2, 3, 4, 5, 6, 7, 8, 9]` `:137,140` | `groups = [[0, 1, 2, 3], [4, 5, 6, 7]]  # --lc 2 (default)` `dinomaly2_adapter.py:239`; `BACKBONE_SPECS` `[2, 3, 4, 5, 6, 7, 8, 9]` | same |
| 12 | Anomaly map (cosine, upsample, fusion) | `a_map = 1 - F.cosine_similarity(fs, ft)` / `a_map = F.interpolate(a_map, size=out_size, mode='bilinear', align_corners=True)` / `anomaly_map = torch.cat(a_map_list, dim=1).mean(dim=1, keepdim=True)` `utils.py:76-80`; then `anomaly_map = F.interpolate(anomaly_map, size=resize_mask, mode='bilinear', align_corners=False)` `utils.py:160` | `amap, _ = cal_anomaly_maps(en, de, resolution)` `dinomaly2_adapter.py:451` (the upstream function), then `F.interpolate(amap, size=grid, mode=post["resize_mode"], align_corners=post["align_corners"])` `:452-454` (bilinear, `False`, 256) | same |
| 13 | Gaussian kernel and sigma | `gaussian_kernel = get_gaussian_kernel(kernel_size=5, sigma=4).to(device)` `utils.py:148`; `anomaly_map = gaussian_kernel(anomaly_map)` `:163` (zero padding, `padding=kernel_size // 2` `:591`) | `GAUSSIAN_KERNEL, GAUSSIAN_SIGMA = 5, 4` `dinomaly2_adapter.py:44`; `amap = kernel(amap)` `:455` (the upstream `get_gaussian_kernel`) | same |
| 14 | Loss and hard mining | `p = min(p_final * it / 1000, p_final)` / `loss = global_cosine_hm_percent(en, de, p=p, factor=args.ll_factor)` `dinomaly_2D.py:193,195` (`ll_ratio` 0.9, `ll_factor` 0.1) | `p = min(LL_RATIO * it / LOSS_RAMP_ITERS, LL_RATIO)` / `loss = global_cosine_hm_percent(en, de, p=p, factor=LL_FACTOR)` `dinomaly2_adapter.py:359-360` | same (upstream function; hard mining keeps the top 10% of point distances, the rest get 0.1 x gradient, `utils.py:56,62`) |
| 15 | Optimiser and lr schedule | `StableAdamW([... 'lr': 2e-4}, ...], lr=2e-3, betas=(0.9, 0.999), weight_decay=1e-4, amsgrad=False, eps=1e-10)` / `WarmupCosineScheduler(optimizer, final_ratio=args.lr_decay_ratio, total_epochs=total_iters, warmup_epochs=100)` `dinomaly_2D.py:173-178`, `--lr_decay_ratio` default `1.` `:279` | same arguments `dinomaly2_adapter.py:319-335`, `final_ratio=1.0` `:334` | same (warm-up 100 steps, then constant). The paper text's cosine decay differs from the repo; recorded in plan section 14, 2026-11-25. |
| 16 | Gradient clipping | `nn.utils.clip_grad_norm(trainable.parameters(), max_norm=0.1)` `dinomaly_2D.py:201` | `nn.utils.clip_grad_norm_(built.trainable.parameters(), max_norm=GRAD_CLIP_NORM)` `dinomaly2_adapter.py:363` | same (deprecated alias of the same function) |
| 17 | Batching | `batch_size = 16` `dinomaly_2D.py:67`; `DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True)` `:89-90` over a `ConcatDataset` of classes | batch 16, shuffled, `drop_last`, 4 workers, multi-class over the three classes (`modal_jobs/train.py:597-600`) | same (`persistent_workers` only changes data wait) |
| 18 | Encoder attention implementation | `block_fn=partial(Block, attn_class=MemEffAttention),` `dinov2/models/vision_transformer.py:405,419`; `MemEffAttention.forward`: `if not XFORMERS_AVAILABLE: ... return super().forward(x)` `dinov2/layers/attention.py:74-77`, and eager `attn = q @ k.transpose(-2, -1)` / `attn = attn.softmax(dim=-1)` `:61-63` | the same encoder through `vit_encoder.load(backbone, WEIGHTS_DIR=weights_dir)`. xformers is in neither upstream `requirements.txt` nor our `dl` group / `uv.lock` [M] | same: **eager softmax attention** on both sides (the full N x N matrix per head; N = 46^2 + 5 = 2121 tokens at 644, 73^2 + 5 = 5334 at 1022). Decoder: `attn=partial(LinearAttention2, eps=1e-8)` on both (`dinomaly_2D.py:159`, `dinomaly2_adapter.py:260`). |
| 19 | Position embeddings | `img_size=518, ..., interpolate_antialias=False, interpolate_offset=0.1` `models/vit_encoder.py:64-68` | same loader | same (37 x 37 grid interpolated to 28 / 46 / 73 at 392 / 644 / 1022) |
| 20 | Metric code | upstream `compute_pro` and `evaluation_batch` metrics | `core.metrics` (one module, AU-PRO cross-checked against `adeval/au_pro.py`) | deliberate (CLAUDE.md: one evaluation module) |

**Count: 1 unexplained difference** (row 1: Pillow bicubic vs torchvision bilinear image resize).

## 2. Defect geometry, dev GT masks only

Source: the 54 defective dev images (`split.json` set `dev`), native 1024 x 1024 masks, binarised
`> 127`, 8-connected regions (`core.metrics.regions`). Code: `project1.kaizen2.defect_geometry`
(unit tests in `tests/unit/test_defect_geometry.py`, including the rule of one row per region,
none dropped). **625 native regions** [M]. The 256 evaluation grid has 623 (plan section 14,
2026-11-25: one 38 px region, a 1 px wide curve in class1, vanishes, and [H] two merge). Width =
median over the Zhang-Suen skeleton of 2 x EDT (a 1 px line has width 2). Length = skeleton
pixels. Elongation = length / width. One ViT patch is `14 x 1024 / R` native px: 36.57 at 392,
22.26 at 644, 14.03 at 1022, 14 at native scale.

**Stamped annotations:** 255 of the 625 regions (class1 68, class2 121, class3 66) are identical
11 x 11 discs of 97 px. Their skeleton is one pixel and their width is 11.3 px. They set the
median of every class.

### 2a. Width, counts by bucket (native px)

| class | regions | images | [0,4) | [4,8) | [8,16) | [16,32) | [32,64) | >= 64 |
|---|---|---|---|---|---|---|---|---|
| class1 | 151 | 11 | 1 | 2 | 114 | 28 | 6 | 0 |
| class2 | 326 | 29 | 0 | 1 | 222 | 95 | 8 | 0 |
| class3 | 148 | 14 | 0 | 0 | 121 | 17 | 10 | 0 |
| all | 625 | 54 | 1 | 3 | 457 | 140 | 24 | 0 |

### 2b. Width quantiles in native px and in patches

| class | q10 / q50 / q90 px | @392 | @644 | @1022 | native 14 px |
|---|---|---|---|---|---|
| class1 | 8.9 / 11.3 / 25.1 | 0.24 / 0.31 / 0.69 | 0.40 / 0.51 / 1.13 | 0.64 / 0.81 / 1.79 | 0.64 / 0.81 / 1.79 |
| class2 | 10.0 / 11.3 / 22.8 | 0.27 / 0.31 / 0.62 | 0.45 / 0.51 / 1.02 | 0.71 / 0.81 / 1.63 | 0.71 / 0.81 / 1.63 |
| class3 | 8.9 / 11.3 / 25.1 | 0.24 / 0.31 / 0.69 | 0.40 / 0.51 / 1.13 | 0.64 / 0.81 / 1.79 | 0.64 / 0.81 / 1.79 |
| all | 9.2 / 11.3 / 24.4 | 0.25 / 0.31 / 0.67 | 0.41 / 0.51 / 1.10 | 0.66 / 0.81 / 1.74 | 0.66 / 0.81 / 1.74 |

Bucket edges in patches: 8 px = 0.22 / 0.36 / 0.57 / 0.57 patch and 16 px = 0.44 / 0.72 / 1.14 /
1.14 patch at 392 / 644 / 1022 / native.

### 2c. Regions wider than half a patch; scratch-like regions

Half a patch = 18.29 / 11.13 / 7.01 / 7.00 native px at 392 / 644 / 1022 / native.
Scratch-like = elongation >= 4 and width < half a 644 patch (11.13 px), fixed before counting [A].

| class | regions | > 1/2 patch @392 | @644 | @1022 | native | scratch-like | median area px | median length px |
|---|---|---|---|---|---|---|---|---|
| class1 | 151 | 29 | 104 | 148 | 148 | 33 | 219 | 1 |
| class2 | 326 | 93 | 229 | 326 | 326 | 45 | 277.5 | 1 |
| class3 | 148 | 27 | 95 | 148 | 148 | 39 | 257 | 1 |
| all | 625 | 149 | 428 | 622 | 622 | 117 | 277 | 1 |

At 392 px only 149 of 625 regions (24%) are wider than half a patch. At 644 that rises to 428
(68%), and at 1022 or native 14 px patches to 622 (99.5%). The three regions that stay below
half a patch even at native scale are thin lines 2 to 7 px wide. The median region is 11.3 px
wide, about 0.31 patch at 392, 0.51 at 644 and 0.81 at 1022 or native scale. So 644 sits right
at the half-patch edge for the typical defect, and only 1022 or native-scale input puts nearly
every region above it. Thin, elongated (scratch-like) regions are a minority: 33 of 151 in
class1, 45 of 326 in class2 and 39 of 148 in class3 (117 of 625). Their skeletons reach a 90th
percentile length of 43 to 71 px. Most of the rest are compact blobs, 255 of them the stamped
11 px discs, which have a one-pixel skeleton and a median elongation near 0.09.

## 3. DISthresh audit (train side only)

Code: `project1.analysis.disthresh_audit` (removed 2026-11-28; git history). Only `train/good` and `DISthresh/good` were opened.

| class | train/good | DISthresh/good | train without mask | mask without train | size mismatch | values | median fg (> 127) | masks with fg < 1% (< 0.1%) | median soft-pixel share |
|---|---|---|---|---|---|---|---|---|---|
| class1 | 440 | 440 | 0 | 0 | 0 | soft, 256 levels, all 440 | 15.6% | 37 (15) | 54% |
| class2 | 1242 | 1242 | 0 | 0 | 0 | soft, 256 levels, all 1242 | 8.0% | 157 (24) | 55% |
| class3 | 341 | 95 | **246** | 0 | 0 | soft, 256 levels, all 95 | 7.1% | 16 (3) | 57% |

- **Plan section 4.3 resolved:** 440 / 1242 / 95 is the DISthresh count. The good TRAIN count is
  440 / 1242 / 341 [M]. Classes 1 and 2 are complete. Class 3 has masks for 95 of 341 train
  images, and the 246 without one are listed in
  `reports/discrepancies/class3_train_without_foreground.csv` (task 7, the same result). The
  cause is still unknown.
- **Mapping rule:** `train/good/<stem>.jpg` <-> `DISthresh/good/<stem>.png`, same stem. It
  holds for every mask, with no orphan mask in any class.
- **Values:** every mask is soft (8-bit, 0 to 255). The median mask has about 54 to 57% of its
  pixels strictly between 0 and 255, so a threshold is required (127, as for GT masks [A]).
  No mask is empty at `> 127`, but some keep only a few pixels: the smallest foreground is
  3 px in class1 and 4 px in class2.
- **Upstream use:** no Dinomaly2 code reads `DISthresh` (grep of the submodule) [M]. This
  settles the "not verified" point of task 7.
- **Overlays (15 checked by eye, 5 per class, random seed 0, kept in the scratchpad and not
  committed):** every frame is a close-up that is entirely part surface. The masks are
  salient-region segmentations, not part/background masks. They mark bright machined faces,
  holes, and in one class2 frame a handwritten marker stroke. In some frames the coverage is
  ragged. They are therefore a weak prior on where texture is, not an object ROI. They do not
  exist for test, dev or holdout images, so no ROI can be applied at evaluation.

Verdict for crop sampling (A2 in `k2b.md`):

- class1: **may be used** for training-crop sampling (complete 440/440, size-matched,
  thresholded at > 127), as a saliency prior only, never as an ROI.
- class2: **may be used** for training-crop sampling (complete 1242/1242), on the same terms as
  class1. Some masks mark non-surface marks such as handwriting.
- class3: **may not be used**: masks exist for 95 of 341 train images only, so A2 samples class3
  crops 100% uniformly.

PHASE COMPLETE: 1 unexplained difference (image resize: Pillow bicubic in ours vs torchvision bilinear upstream, no recorded reason); dev GT regions (625 native, 623 on the 256 grid) have median width 11.3 px (q10 9.2, q90 24.4), which is 0.31 / 0.51 / 0.81 / 0.81 patch at 392 / 644 / 1022 / native, with 149 / 428 / 622 / 622 regions wider than half a patch and 117 scratch-like (33 / 45 / 39); DISthresh: class1 usable, class2 usable, class3 not usable (95/341); k2b.md commit c1ee7e42483364bc43f4632acd16257154005924
